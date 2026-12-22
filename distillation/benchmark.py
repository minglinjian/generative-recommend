"""在相同单请求输入下对比教师与学生的前向耗时。"""
import time
from typing import Optional

import torch

from common.schema import model_inputs
from din.model import DINRanker
from mtgr.data.dataset import MODEL_INPUTS, WindowDataset
from mtgr.model import MTGRRanker
from mtgr.schema import TokenGroup


def measure_forward_ms(
    dataset: WindowDataset,
    student: DINRanker,
    teacher: Optional[MTGRRanker],
) -> dict[str, float]:
    """固定同一请求，预热后统计单次前向的平均毫秒数，排除数据加载和指标计算。

    :param dataset: 提供计时请求及历史的窗口数据集，使用首个窗口的首条请求。
    :param student: 待计时的 DIN 学生模型。
    :param teacher: 待计时的教师模型，未提供时只测学生。
    """
    row = dataset[0]
    # 保留首个请求和它可见的前缀，与单请求推理使用相同的时间边界。
    target = row['groups'] == TokenGroup.TARGET
    first = row['request_ids'][target][0]
    timestamp = row['timestamps'][target][0]
    visible = ((row['groups'] == TokenGroup.PROFILE)
               | (~target & (row['timestamps'] < timestamp))
               | (target & (row['request_ids'] == first)))
    inference_inputs = {name: values[visible].unsqueeze(0)
                        for name, values in model_inputs(row, MODEL_INPUTS).items()}
    warmup_runs = 3
    measured_runs = 20
    timings = {}
    for name, ranker in [('student', student), ('teacher', teacher)]:
        if ranker is None:
            continue
        ranker.eval()
        with torch.inference_mode():
            for _ in range(warmup_runs):
                ranker(**inference_inputs)
            timer = time.perf_counter()
            for _ in range(measured_runs):
                ranker(**inference_inputs)
            timings[name] = (time.perf_counter() - timer) * 1000 / measured_runs
    return timings
