"""每个任务独立计算批均值，保留原始损失尺度。"""
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


def task_losses(predictions: Tensor, targets: Tensor, task_types: Sequence[str]) -> Tensor:
    """将 [B, T] 预测和标签转换为 [T] 损失，任务列顺序与 task_types 一致。

    分类列传入原始 logits，BCE 内部稳定地处理 sigmoid；回归列直接用 MSE。
    仅对批次维求均值，不跨任务聚合，供策略保留各任务独立的计算图。

    :param predictions: 任务头输出 [批量,任务数]，分类列尚未应用 sigmoid。
    :param targets: 与预测同形且按相同任务顺序排列的监督值。
    :param task_types: 依标签列顺序排列的任务类型，区分二分类与回归。
    """
    return torch.stack([
        F.binary_cross_entropy_with_logits(predictions[:, i], targets[:, i])
        if kind == 'binary' else F.mse_loss(predictions[:, i], targets[:, i])
        for i, kind in enumerate(task_types)
    ])
