"""曝光与反馈日志：显式观察窗口、滚动历史和稳定 Item 索引。"""
import bisect
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Optional, cast

from common.json_io import fingerprint, read_lines, write_lines
from common.samples import Split
from common.schema import FilePath, ItemId
from common.validation import integer
from hstu.data.schema import (
    EventHistories,
    EventMetadata,
    EventPayload,
    Exposure,
    RankingExample,
    RankingReference,
)

# 标签、损失、预测概率与排序权重都沿用此列顺序，不能各自重新排序。
ACTIONS = ('click', 'favorite', 'purchase')
# 同秒同请求同商品的确定性顺序：曝光在反馈前；不推断秒内真实先后。
ACTION_IDS = {action: i for i, action in enumerate(('exposure', *ACTIONS), start=1)}
DEFAULT_WINDOWS = dict(click=3600, favorite=86400, purchase=604800)


class ItemIndex:
    """外部 Item ID 可不连续；0 专用于 padding/无 Item 起始 token。"""
    def __init__(self, item_ids: Sequence[ItemId]) -> None:
        """将非空、唯一的外部 Item ID 排序，建立外部 ID → 1…N 的映射。

        外部 ID 可以是 0 或不连续；内部索引 0 留给 padding/起始 token。

        :param item_ids: 商品库中的外部 ID，顺序与对应商品数据一致。
        """
        self.item_ids = sorted(item_ids)
        self.mapping = {item: index + 1 for index, item in enumerate(self.item_ids)}

    @cached_property
    def fingerprint(self) -> str:
        """首次使用时计算并缓存商品索引指纹。"""
        return fingerprint(self.item_ids)

    def encode(self, item: int) -> int:
        """返回一个外部 Item ID 对应的 embedding 索引。

        :param item: 商品的外部 ID。
        :raises KeyError: 商品不在索引中。
        """
        return self.mapping[item]


def validate_candidates(candidates: list[ItemId]) -> None:
    """同一请求内，每个候选只能对应一组反馈。

    :param candidates: 同一请求中按曝光顺序排列的候选商品 ID。
    """
    if not candidates:
        raise ValueError('候选列表不能为空')
    if len(set(candidates)) != len(candidates):
        raise ValueError('同一请求的候选不得重复')


class EventLog:
    """加载后保持原始记录，只在构造样本时按截止时刻解释标签。"""
    @classmethod
    def load(
        cls,
        directory: Optional[FilePath] = None,
        *,
        items: Optional[FilePath] = None,
        requests: Optional[FilePath] = None,
        feedback: Optional[FilePath] = None,
        meta_file: Optional[FilePath] = None,
    ) -> 'EventLog':
        """按路径读取商品、请求、反馈和清单，校验并返回 EventLog。

        这里只读取数据、建立索引，不训练模型，也不写文件。

        :param directory: 可选，原始日志所在目录，未指定目录时须传齐四个文件路径。
        :param items: 可选，商品文件路径。
        :param requests: 可选，记录候选商品和曝光时间的请求日志路径。
        :param feedback: 可选，记录曝光后行为及时间的反馈日志路径。
        :param meta_file: 可选，记录观察窗口与切分边界的清单路径。
        """
        files = dict(items=items, requests=requests, feedback=feedback, meta=meta_file)
        if directory is not None:
            files = {name: path or Path(directory) / f'{name}.txt' for name, path in files.items()}
        if any(path is None for path in files.values()):
            raise ValueError('未指定数据目录时须提供全部曝光日志文件')
        payload = {name: read_lines(path) for name, path in files.items() if path is not None}
        return cls(cast(EventPayload, payload))

    def __init__(self, payload: EventPayload) -> None:
        """接收四份 TXT 解析后的 payload，验证曝光与反馈关联并建立查询索引。

        index 管理 Item 映射；outcomes 按 (请求, Item, 目标) 查反馈时间；
        histories 保存用户全部事件，history_times 用于按请求或目标点击时刻二分截断。
        此处保留全量事件；排序由 references、召回由 click_references 固定严格历史截止位置。

        :param payload: 商品、曝光请求、反馈和时间清单组成的原始日志。
        """
        item_ids = [row['item_id'] for row in payload['items']]
        if not item_ids or any(type(item) is not int for item in item_ids) or len(set(item_ids)) != len(item_ids):
            raise ValueError('商品表须包含唯一的整数 ID')
        self.index = ItemIndex(item_ids)
        self.meta = self._read_metadata(payload['meta'])
        self.requests, self.feedback = payload['requests'], payload['feedback']
        request_map, histories = self._index_exposures()
        self.outcomes = self._attach_feedback(request_map, histories)
        # 时间数组与事件数组保持同序，后续二分查找无需扫描用户的全部历史。
        self.histories, self.history_times = {}, {}
        for user, events in histories.items():
            events.sort(key=lambda row: (row['timestamp'], row['request_id'], row['item_id'], ACTION_IDS[row['action']]))
            self.histories[user] = events
            self.history_times[user] = [event['timestamp'] for event in events]
        self.fingerprint = fingerprint(payload)

    @staticmethod
    def _read_metadata(rows: Sequence[EventMetadata]) -> EventMetadata:
        """校验唯一一行元数据的版本、观察窗口及时间边界，返回该行。

        :param rows: 元数据文件中的全部记录，必须恰好有一条。
        """
        if len(rows) != 1:
            raise ValueError('meta.txt 必须恰好一行')
        meta = rows[0]
        if type(meta.get('version')) is not int or meta['version'] != 1:
            raise ValueError('不支持的曝光协议版本')
        windows = meta.get('windows')
        if not isinstance(windows, dict) or set(windows) != set(ACTIONS):
            raise ValueError('观察窗口必须包含 click、favorite、purchase')
        for action in ACTIONS:
            integer(windows[action], f'{action} 窗口', 1)
        boundaries = [integer(meta.get(key), key, 1)
                      for key in ('train_end', 'validation_end', 'observed_until')]
        if not boundaries[0] < boundaries[1] < boundaries[2]:
            raise ValueError('时间切分边界必须严格递增')
        return meta

    def _index_exposures(self) -> tuple[dict[int, Exposure], EventHistories]:
        """按请求建立索引，并把每个实际曝光的候选加入用户历史。
        :return: 请求编号到曝光记录的映射，以及按用户分组的曝光事件。
        """
        observed_until = self.meta['observed_until']
        if not self.requests:
            raise ValueError('曝光请求不能为空')
        # 每个候选都已曝光：请求展开出的曝光事件也属于可观察历史。
        request_map = {}
        histories: EventHistories = defaultdict(list)
        for row in self.requests:
            rid = row['request_id']
            user = row['user_id']
            timestamp = row['timestamp']
            if rid in request_map or timestamp >= observed_until:
                raise ValueError('请求 ID 重复或曝光超出观察范围')
            validate_candidates(row['candidates'])
            request_map[rid] = row
            for item in row['candidates']:
                histories[user].append(dict(item_id=item, action='exposure', timestamp=timestamp, request_id=rid))
        return request_map, histories

    def _attach_feedback(
        self,
        request_map: Mapping[int, Exposure],
        histories: EventHistories,
    ) -> dict[tuple[int, ItemId, str], int]:
        """校验反馈与原曝光的关联，将反馈追加到对应用户的历史。

        :param request_map: 从请求编号到原始曝光记录的索引。
        :param histories: 按用户分组的曝光事件表，反馈事件会原地追加。
        :return: 以请求、商品和行为为联合键的反馈时间索引。
        """
        observed_until = self.meta['observed_until']
        # 反馈同时服务两种查询：按曝光找标签、按用户找历史行为。
        outcomes = {}
        for row in self.feedback:
            rid = row['request_id']
            item = row['item_id']
            timestamp = row['timestamp']
            action = row['action']
            if action not in ACTIONS or rid not in request_map:
                raise ValueError('反馈行为或请求 ID 无效')
            request = request_map[rid]
            if item not in request['candidates'] or not request['timestamp'] <= timestamp <= observed_until:
                raise ValueError('反馈不属于曝光候选或时间超出曝光/观察范围')
            key = (rid, item, action)
            if key in outcomes:
                raise ValueError('同一曝光的同类反馈不得重复')
            outcomes[key] = timestamp
            histories[request['user_id']].append(dict(item_id=item, action=action, timestamp=timestamp, request_id=rid))
        return outcomes

    def references(self, split: str) -> list[RankingReference]:
        """固定请求归属、严格历史截止位置及成熟标签，不复制历史事件。

        返回请求字典列表，history_end 是严格早于请求时间的事件数量；
        labels/mask 为 [候选数, 目标数]，列顺序遵循 ACTIONS。
        未成熟标签统一置零并 mask=False，不能作为负例参与训练。

        :param split: 要读取的固定切分名称。
        """
        bounds = {
            Split.TRAIN: (0, self.meta['train_end']),
            Split.VALIDATION: (self.meta['train_end'], self.meta['validation_end']),
            Split.TEST: (self.meta['validation_end'], self.meta['observed_until']),
        }
        if split not in bounds:
            raise ValueError('切分必须为 train、validation 或 test')
        begin, cutoff = bounds[split]
        result: list[RankingReference] = []
        for request in sorted(self.requests, key=lambda row: (row['timestamp'], row['request_id'])):
            timestamp = request['timestamp']
            if not begin <= timestamp < cutoff:
                continue
            user = request['user_id']
            # bisect_left 排除所有同秒事件，保证只看到排序前已发生的历史。
            end = bisect.bisect_left(self.history_times[user], timestamp)
            labels, masks = [], []
            for item in request['candidates']:
                target, mask = [], []
                for action in ACTIONS:
                    deadline = timestamp + self.meta['windows'][action]
                    mature = deadline <= cutoff
                    observed = self.outcomes.get((request['request_id'], item, action))
                    # 未成熟的正例也隐藏，避免只保留快速发生正反馈的样本。
                    target.append(int(mature and observed is not None and observed <= deadline))
                    mask.append(mature)
                labels.append(target)
                masks.append(mask)
            result.append(RankingReference(**request, history_end=end, labels=labels, mask=masks))
        return result

    def examples(self, split: str, max_history: int) -> list[RankingExample]:
        """按指定长度展开请求样本，供手算测试及调试；准备落盘使用 references。

        :param split: 要读取的固定切分名称。
        :param max_history: 最多保留的最近历史事件数，不含当前候选。
        """
        from common.sequences import build_sample
        return [cast(RankingExample, build_sample(row, self.histories, max_history))
                for row in self.references(split)]
