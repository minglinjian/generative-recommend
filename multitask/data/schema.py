"""多任务样本和推理结果。列顺序由清单 task_types 决定。"""
from typing import Optional, TypedDict


class TaskSample(TypedDict):
    sample_id: int
    features: list[float]
    targets: list[float]


class TaskPrediction(TypedDict):
    sample_id: Optional[int]
    predictions: list[float]
