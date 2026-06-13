"""跨任务共享的数据边界。各算法自行定义具体样本和模型字段。"""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict, Union, cast

from torch import Tensor

FilePath = Union[str, Path]
SplitFiles = Mapping[str, FilePath]
ItemId = int
UserHistories = dict[int, list[ItemId]]

# 通用读写层不知道具体任务的字段，业务入口再按各自协议解释。
JsonRow = dict[str, Any]
Checkpoint = dict[str, Any]


def model_inputs(batch: Mapping[str, object], fields: Sequence[str]) -> dict[str, Tensor]:
    """按模型声明选取张量。批次中的标签、外部 ID 等辅助字段不参与前向计算。

    :param batch: 待处理的批次，包含模型输入及辅助字段。
    :param fields: 按模型输入协议选取的张量字段名。
    """
    return {key: cast(Tensor, batch[key]) for key in fields}


class Manifest(TypedDict):
    version: int
    task: str
    metadata: Mapping[str, Any]
    counts: dict[str, int]
    fingerprints: dict[str, str]


class ItemRow(TypedDict):
    item_id: ItemId
    embedding: list[float]


class ItemTensors(TypedDict):
    item_ids: Tensor  # int64 [商品数]
    embeddings: Tensor  # float32 [商品数, 向量维度]


class SimulatedItems(ItemTensors):
    seed: int
    mode: str


class HistoryReference(TypedDict):
    user_id: int
    history_end: int  # 完整序列中的右边界，不含该位置


class SIDStatistics(TypedDict):
    num_items: int
    unique_sids: int
    collision_rate: float
    colliding_item_rate: float
    max_collision_group: int
    prefix_unique_counts: list[int]
    codebook_usage: list[float]
    codebook_counts: list[list[int]]
