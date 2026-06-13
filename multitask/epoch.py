"""提取共享梯度、调用优化策略并按样本数汇总诊断指标。"""
from collections.abc import Sequence
from typing import Optional, Sized, TypedDict, cast

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from multitask.model import MultiTaskModel

from .losses import task_losses
from .methods.base import EqualWeighting, shared_gradients


def gradient_diagnostics(gradients: Tensor) -> tuple[Tensor, float]:
    """计算共享参数上的任务梯度大小与方向冲突程度。

    :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
    :return: 各任务的梯度范数向量，以及余弦相似度为负的任务对占比。
    """
    norms = gradients.norm(dim=1)
    # 只取不同任务的无序对；诊断的是优化前冲突，不是投影后的冲突。
    pairs = torch.triu_indices(len(gradients), len(gradients), offset=1)
    cosine = (gradients @ gradients.T) / (norms[:, None] * norms[None, :]).clamp_min(1e-12)
    return norms, float((cosine[pairs[0], pairs[1]] < 0).float().mean())


class EpochMetrics(TypedDict):
    training_losses: list[float]
    shared_gradient_norms: list[float]
    weights: Optional[list[float]]
    conflict_fraction: float
    updates: int
    mgda_max_duality_gap: Optional[float]


def train_epoch(
    model: MultiTaskModel,
    loader: DataLoader,
    optimizer: Optimizer,
    strategy: EqualWeighting,
    types: Sequence[str],
    method: str,
) -> EpochMetrics:
    """按指定策略合并共享梯度，更新模型并在轮末记录策略状态。

    :param model: 本轮要更新参数的模型。
    :param loader: 按批提供特征矩阵和各任务的目标列。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :param strategy: 负责合并任务梯度并更新内部状态的优化策略。
    :param types: 与目标列一一对应的任务类型。
    :param method: 训练时采用的多任务优化策略名。
    :return: 逐任务损失、梯度范数、权重、冲突比例、更新次数和适用的求解误差。
    """
    parameters = list(model.shared.parameters())
    model.train()
    loss_sum = torch.zeros(len(types))
    norm_sum = torch.zeros(len(types))
    weight_sum = torch.zeros(len(types))
    conflict_sum, updates, gap_max = 0., 0, 0.
    for features, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        losses = task_losses(model(features), targets, types)
        # 提取原始梯度用于策略与诊断，此时参数 .grad 仍为空。
        gradients = shared_gradients(losses, parameters)
        if not torch.isfinite(losses).all() or not torch.isfinite(gradients).all():
            raise ValueError('损失或共享梯度非有限，请降低学习率或数据尺度')
        norms, conflict_fraction = gradient_diagnostics(gradients)
        conflict_sum += conflict_fraction * len(features)
        # 策略负责填充 .grad，随后统一检查并执行一次模型更新。
        weights = strategy.backward(losses, parameters, gradients)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('策略产生非有限梯度，请降低学习率')
        optimizer.step()
        # 按样本数累计，避免最后一个小批次在轮均值中占比过大。
        loss_sum += losses.detach() * len(features)
        norm_sum += norms * len(features)
        if weights is not None:
            weight_sum += weights.detach() * len(features)
        gap_max = max(gap_max, getattr(strategy, 'gap', 0.))
        updates += 1
    size = len(cast(Sized, loader.dataset))
    training_losses = loss_sum / size
    # DWA 在此记录完整轮次损失，供下一轮计算权重。
    strategy.end_epoch(training_losses)
    return dict(
        training_losses=training_losses.tolist(),
        shared_gradient_norms=(norm_sum / size).tolist(),
        weights=None if method == 'pcgrad' else (weight_sum / size).tolist(),
        conflict_fraction=conflict_sum / size,
        updates=updates,
        mgda_max_duality_gap=gap_max if method == 'mgda' else None,
    )
