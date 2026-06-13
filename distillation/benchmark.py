"""在相同单请求输入下对比教师与学生的前向耗时。"""
import time
from typing import Optional, cast

import torch

from common.schema import Checkpoint, model_inputs
from din.model import DINRanker
from mtgr.data.dataset import MODEL_INPUTS, WindowDataset, collate_windows
from mtgr.export import request_dataset
from mtgr.model import MTGRRanker
from mtgr.schema import WindowRequest


def measure_forward_ms(
    dataset: WindowDataset,
    state: Checkpoint,
    student: DINRanker,
    teacher: Optional[MTGRRanker],
) -> dict[str, float]:
    """固定同一请求，预热后统计单次前向的平均毫秒数，排除数据加载和指标计算。

    :param dataset: 提供计时请求及历史的窗口数据集，使用首个窗口的首条请求。
    :param state: 与当前模型匹配的权重文件内容及配套配置。
    :param student: 待计时的 DIN 学生模型。
    :param teacher: 待计时的教师模型，未提供时只测学生。
    """
    window = dataset.windows[0]
    request = cast(WindowRequest, dict(window[0]))
    events = dataset.sequences[request['user_id']]
    request['history'] = list(events[:window[0]['history_end']])
    request_batch = collate_windows([request_dataset(request, state)[0]])
    inference_inputs = model_inputs(request_batch, MODEL_INPUTS)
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
