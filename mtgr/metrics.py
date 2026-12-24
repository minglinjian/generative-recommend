"""按窗口提取曝光，计算成熟标签与基线指标。"""
from collections.abc import Sequence
from typing import Any, TypedDict

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common.runtime import evaluation_mode
from common.schema import JsonRow, model_inputs
from common.validation import integer
from common.ranking import ACTIONS
from common.ranking.metrics import multitask_metrics
from mtgr.schema import TokenGroup

from .data.dataset import MODEL_INPUTS, WindowDataset, collate_windows


class Evaluation(TypedDict):
    loss: float
    valid_counts: list[int]
    model: JsonRow
    baseline: JsonRow


def evaluate_model(
    model: torch.nn.Module,
    dataset: WindowDataset,
    baseline: Sequence[float],
    batch_size: int = 8,
) -> Evaluation:
    """按曝光统计 AUC/LogLoss，按原 request_id 统计 NDCG；窗口只用于计算复用。

    :param model: 在同一窗口协议下预测候选分数的 MTGR 或 DIN 模型。
    :param dataset: 按用户和时间窗口组织的评估样本。
    :param baseline: 只用训练集成熟标签估计的基线概率。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 有效任务平均损失、标签计数以及模型与基线的排序指标。
    """
    integer(batch_size, '评估批量', 1)
    collected: dict[str, list[Any]] = {key: [] for key in ('probabilities', 'labels', 'mask', 'request_ids', 'item_ids')}
    sums, counts = torch.zeros(len(ACTIONS), dtype=torch.float64), torch.zeros(len(ACTIONS), dtype=torch.float64)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_windows)
    with evaluation_mode(model), torch.inference_mode():
        for batch in loader:
            selected = batch['groups'] == TokenGroup.TARGET
            logits = model(**model_inputs(batch, MODEL_INPUTS))[selected]
            labels, mask = batch['labels'][selected], batch['mask'][selected]
            sums += (F.binary_cross_entropy_with_logits(logits, labels, reduction='none') * mask).double().sum(0)
            counts += mask.sum(0)
            values = dict(probabilities=logits.sigmoid(), labels=labels, mask=mask,
                          request_ids=batch['request_ids'][selected], item_ids=batch['external_items'][selected])
            for key, value in values.items():
                collected[key].extend(value.tolist())
    active = counts > 0
    if not active.any():
        raise ValueError('评估集没有成熟标签')
    metrics = multitask_metrics(**collected)
    collected['probabilities'] = [baseline] * len(collected['labels'])
    return Evaluation(loss=float((sums[active] / counts[active]).mean()),
                      valid_counts=counts.long().tolist(), model=metrics,
                      baseline=multitask_metrics(**collected))
