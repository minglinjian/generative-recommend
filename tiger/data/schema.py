"""下一商品预测的样本与推理结果。"""
from typing import TypedDict

from torch import Tensor

from common.schema import HistoryReference, ItemId


TASK = 'sid_next_item'


class TargetReference(HistoryReference):
    position: int
    target: ItemId


class TargetExample(TypedDict):
    source: list[int]
    inputs: list[int]
    labels: list[int]
    target: ItemId  # 生成排名的真实商品



class Prediction(TypedDict):
    item_id: ItemId
    sid: list[int]
    score: float


HistoryTarget = tuple[list[ItemId], ItemId]
# 历史、右移解码输入、监督目标。组批后各自增加批量维。
SequenceTensors = tuple[Tensor, Tensor, Tensor]
