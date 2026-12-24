"""准备训练样本或编码单次推理请求时构造用户窗口。"""
import bisect
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from operator import itemgetter
from typing import Optional

from common.validation import integer
from common.ranking import ACTIONS
from hstu.data.events import ItemIndex
from hstu.data.schema import Event
from hstu.inputs import ACTION_IDS
from mtgr.schema import (
    FeatureSchema, NumericFeatures, Product, TokenGroup, WindowReference, WindowSample, WindowToken,
)


class WindowBuilder:
    """准备阶段与在线请求共用的窗口编码规则。"""
    def __init__(
        self,
        references: Sequence[WindowReference],
        sequences: Mapping[int, Sequence[Event]],
        index: ItemIndex,
        items: Sequence[Product],
        max_history: int = 20,
    ) -> None:
        """按用户和窗口起点合并请求，建立按时间截取事件所需的索引。

        :param references: 带窗口起点、用户统计和候选特征的曝光引用。
        :param sequences: 按用户 ID 索引的完整事件序列，须按时间排列。
        :param index: 将外部商品 ID 映射到模型内部索引的商品表。
        :param items: 含商品 ID、类别和价格的静态属性表。
        :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
        """
        integer(max_history, '静态历史长度', 1)
        self.sequences, self.index = sequences, index
        self.items = {row['item_id']: row for row in items}
        self.max_history = max_history
        grouped = defaultdict(list)
        for row in references:
            grouped[row['user_id'], row['window_start']].append(row)
        # 固定窗口和请求的顺序。同秒请求按 ID 排列，仅用于复现，不代表因果顺序。
        self.windows = []
        for window_key in sorted(grouped):
            requests = grouped[window_key]
            self.windows.append(sorted(requests, key=itemgetter('timestamp', 'request_id')))

        self.times = {}
        for user_id, events in sequences.items():
            self.times[user_id] = [event['timestamp'] for event in events]

    def build(self) -> list[WindowSample]:
        return [self._window(requests) for requests in self.windows]

    def _window(self, requests: Sequence[WindowReference]) -> WindowSample:
        first = requests[0]
        user_id = first['user_id']
        events = self.sequences[user_id]
        times = self.times[user_id]
        start = first['window_start']

        # 窗口起点同秒的行为归入实时段。最后一次曝光同秒及之后的行为对所有候选都不可见。
        # 较早曝光可读取哪些实时行为，由 attention_mask 按各自的时间再筛选。
        static_end = bisect.bisect_left(times, start)
        static_start = max(0, static_end - self.max_history)
        realtime_end = bisect.bisect_left(times, requests[-1]['timestamp'])
        tokens = []

        for slot, value in enumerate(first['profile'], start=1):
            # 用户标量复用数值向量的首列，其含义由 slot 区分；其余列补零。
            numeric = [value] + [0.] * (FeatureSchema.NUMERIC_DIM - 1)
            tokens.append(self._make_token(TokenGroup.PROFILE, start, slot=slot, numeric=numeric))

        for event in events[static_start:static_end]:
            tokens.append(self._event_token(TokenGroup.STATIC, event))
        for event in events[static_end:realtime_end]:
            tokens.append(self._event_token(TokenGroup.REALTIME, event))

        # 请求内的商品、特征和监督信号按候选位置一一对应。
        for request in requests:
            for candidate_index, item in enumerate(request['candidates']):
                candidate = self._make_token(
                    TokenGroup.TARGET, request['timestamp'], item,
                    numeric=request['features'][candidate_index],
                    request_id=request['request_id'],
                    label=request['labels'][candidate_index],
                    mask=request['mask'][candidate_index],
                )
                tokens.append(candidate)
        return dict(user_id=user_id, window_start=start, tokens=tokens)

    def _event_token(self, group: TokenGroup, event: Event) -> WindowToken:
        """将历史事件转换为带商品属性和行为索引的窗口 Token。

        :param group: 当前 Token 所属的语义组。
        :param event: 包含商品、行为及发生时间的历史事件。
        """
        return self._make_token(group, event['timestamp'], event['item_id'], ACTION_IDS[event['action']])

    def _make_token(
        self,
        group: TokenGroup,
        timestamp: int,
        item: int = 0,
        action: int = 0,
        slot: int = 0,
        numeric: Optional[list[float]] = None,
        request_id: int = -1,
        label: Optional[Sequence[float]] = None,
        mask: Optional[list[bool]] = None,
    ) -> WindowToken:
        """合并语义组、商品属性与监督信息，生成单个窗口 Token。

        :param group: 当前 Token 所属的语义组。
        :param timestamp: 当前请求或事件发生的时间，单位为秒。
        :param item: 可选，商品的外部 ID。
        :param action: 历史事件的行为索引，非事件位置默认为零。
        :param slot: 可选，用户属性在特征协议中的位置编号。
        :param numeric: 可选，当前 Token 按特征协议排列的数值向量。
        :param request_id: 可选，候选所属请求的外部编号。
        :param label: 可选，当前候选按 ACTIONS 排列的监督标签。
        :param mask: 当前候选各任务的成熟标记，省略时全部不可见。
        :return: 同时保留外部商品 ID 与内部索引的记录，无监督位置的掩码全为假。
        """
        # 用户属性没有商品。其他组保留外部 ID 用于还原结果，模型只接收索引编码。
        item_index = category = 0
        if group != TokenGroup.PROFILE:
            attribute = self.items[item]
            item_index = self.index.encode(item)
            category = attribute['category'] + 1  # 预留 0 给缺失类别
            if numeric is None:
                # 历史行为只携带商品价格，候选的请求特征由调用方传入。
                numeric = list(NumericFeatures(price=math.log1p(attribute['price'])))

        assert numeric is not None
        return dict(
            groups=group,
            timestamps=timestamp,
            item_ids=item_index,
            actions=action,
            slots=slot,
            categories=category,
            numerics=numeric,
            request_ids=request_id,
            external_items=item,
            labels=label if label is not None else [0.] * len(ACTIONS),
            mask=mask if mask is not None else [False] * len(ACTIONS),
        )
