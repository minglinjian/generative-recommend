"""曝光、反馈及按时间截断的排序与召回样本。"""
from typing import TypedDict

from torch import Tensor

from common.schema import HistoryReference, ItemId


class Event(TypedDict):
    item_id: ItemId
    timestamp: int
    action: str


class LoggedEvent(Event):
    request_id: int


class Exposure(TypedDict):
    request_id: int
    user_id: int
    timestamp: int
    candidates: list[ItemId]


class RankingRequest(TypedDict):
    timestamp: int
    candidates: list[ItemId]
    history: list[Event]


class RankingReference(Exposure):
    history_end: int
    labels: list[list[int]]  # [候选数, 任务数]，列顺序遵循 ACTIONS
    mask: list[list[bool]]  # 仅成熟标签可见


class RankingExample(RankingReference):
    history: list[Event]


class ClickReference(HistoryReference):
    position: int
    timestamp: int
    request_id: int
    target: ItemId


class ClickExample(ClickReference):
    history: list[Event]


class SimulationMetadata(TypedDict, total=False):
    generator: dict[str, int]


class EventMetadata(SimulationMetadata):
    version: int
    windows: dict[str, int]
    train_end: int
    validation_end: int
    observed_until: int


class Item(TypedDict):
    item_id: ItemId


class EventPayload(TypedDict):
    meta: list[EventMetadata]
    items: list[Item]
    requests: list[Exposure]
    feedback: list[LoggedEvent]


class EncodedEvents(TypedDict):
    """单条输入为 int64 [长度]，组批后右补齐到 [批量, 最大长度]。"""

    item_ids: Tensor
    actions: Tensor
    timestamps: Tensor


class CandidateRow(EncodedEvents):
    labels: Tensor
    mask: Tensor
    request_id: int
    item_id: ItemId


class RetrievalRow(EncodedEvents):
    target: int  # 从 0 开始的分类索引
    user_id: int


class EventBatch(EncodedEvents):
    """模型按声明顺序读取以下字段和继承的三条事件序列。"""
    lengths: Tensor  # [批量]


class RankingBatch(EventBatch):
    labels: Tensor  # float32 [批量, 任务数]
    mask: Tensor  # bool [批量, 任务数]
    request_ids: list[int]
    item_ids_external: list[ItemId]


class RetrievalBatch(EventBatch):
    targets: Tensor  # int64 [批量]


class RankedItem(TypedDict):
    item_id: ItemId
    probabilities: dict[str, float]
    score: float


EventHistories = dict[int, list[LoggedEvent]]
