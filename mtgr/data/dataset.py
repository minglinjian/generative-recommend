"""每个样本为一个用户窗口；共享静态历史与实时事件，保留候选的请求身份。"""
import bisect
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from operator import itemgetter
from typing import Optional, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from common.schema import FilePath, Manifest, SplitFiles
from common.validation import integer
from hstu.data.events import ACTIONS, ItemIndex
from hstu.data.schema import Event
from hstu.data.sequences import load_examples
from hstu.inputs import ACTION_IDS
from mtgr.schema import (
    FeatureSchema,
    NumericFeatures,
    Product,
    TokenGroup,
    WindowInputs,
    WindowReference,
    WindowTensors,
    WindowToken,
)

MODEL_INPUTS = tuple(WindowInputs.__annotations__)


class WindowDataset(Dataset):
    """只保存引用；取样时截取静态历史，实时事件保留窗口内完整因果前缀。

    max_history 只限制窗口之前的静态历史。max_tokens 是显式内存保护，超限报错，
    不静默丢弃早期目标需要的实时事件。每个切分单独组窗。
    """
    def __init__(
        self,
        references: Sequence[WindowReference],
        sequences: Mapping[int, Sequence[Event]],
        index: ItemIndex,
        items: Sequence[Product],
        max_history: int = 20,
        max_tokens: int = 512,
    ) -> None:
        """按用户和窗口起点合并请求，建立按时间截取事件所需的索引。

        :param references: 带窗口起点、用户统计和候选特征的曝光引用。
        :param sequences: 按用户 ID 索引的完整事件序列，须按时间排列。
        :param index: 将外部商品 ID 映射到模型内部索引的商品表。
        :param items: 含商品 ID、类别和价格的静态属性表。
        :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
        :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
        """
        integer(max_history, '静态历史长度', 1)
        integer(max_tokens, '最大 Token 数', len(FeatureSchema.PROFILE_FIELDS) + 1)
        self.sequences, self.index = sequences, index
        self.items = {row['item_id']: row for row in items}
        self.max_history, self.max_tokens = max_history, max_tokens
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

    def __len__(self) -> int:
        """返回用户窗口数。一个窗口可包含多次请求。"""
        return len(self.windows)

    def __getitem__(self, position: int) -> WindowTensors:
        """输出未标准化张量；标签只放在候选 Token，非候选监督掩码恒为假。

        :param position: 样本在数据集中的位置。
        """
        requests = self.windows[position]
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
        if len(tokens) > self.max_tokens:
            raise ValueError('用户窗口超过 max_tokens，请减小准备窗口或增大模型 Token 上限')
        return _tensorize_window(tokens)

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


def _tensorize_window(tokens: Sequence[WindowToken]) -> WindowTensors:
    """将逐个 Token 的记录转为按字段存储的张量，首维为窗口长度。

    :param tokens: 同一窗口内按语义组构造的 Token 记录。
    """
    records: Sequence[Mapping[str, object]] = tokens
    tensors = {}
    for field in tokens[0]:
        if field == 'mask':
            dtype = torch.bool
        elif field in ('numerics', 'labels'):
            dtype = torch.float32
        else:
            dtype = torch.long
        values = [token[field] for token in records]
        tensors[field] = torch.tensor(values, dtype=dtype)
    return cast(WindowTensors, tensors)


def collate_windows(rows: Sequence[WindowTensors]) -> WindowTensors:
    """按字段右侧补零，得到 [批量, 批内最大窗口长度, ...]，保留特征和任务维度。

    补齐位置的 groups 为 0，训练时只选择 TARGET，再按 mask 筛选成熟标签。

    :param rows: 未补齐的用户窗口，字段与窗口张量协议一致。
    """
    records = cast(Sequence[Mapping[str, Tensor]], rows)
    batch = {}
    for field in rows[0]:
        sequences = [row[field] for row in records]
        batch[field] = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=0,
        )
    return cast(WindowTensors, batch)


def load_data(
    directory: FilePath,
    max_history: int = 20,
    max_tokens: int = 512,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> tuple[dict[str, WindowDataset], ItemIndex, Manifest]:
    """按准备好的用户窗口组织各切分的请求和历史。

    :param directory: 保存样本清单及关联文件的目录。
    :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
    :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 窗口数据集映射、商品索引和含特征版本的清单。
    """
    examples, index, manifest = load_examples(
        directory, 'mtgr', max_history, split_files=split_files, sequences_file=sequences_file)
    meta = manifest['metadata']
    if meta.get('feature_version') != FeatureSchema.VERSION:
        raise ValueError('不支持的 MTGR 特征版本')
    items = meta['items']
    datasets = {}
    for split, source in examples.items():
        references = cast(Sequence[WindowReference], source.references)
        histories = cast(Mapping[int, Sequence[Event]], source.sequences)
        datasets[split] = WindowDataset(references, histories, index, items, max_history, max_tokens)
    return datasets, index, manifest
