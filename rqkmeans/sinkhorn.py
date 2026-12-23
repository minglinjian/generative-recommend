"""在 log 域求解均匀边际的熵正则分配，不承诺硬分配等人数。"""

import math
from typing import TypedDict

import torch
from torch import Tensor


class SolverStats(TypedDict):
    iterations: int
    marginal_error: float
    converged: bool


@torch.no_grad()
def sinkhorn(
    cost: Tensor,
    epsilon: float = 0.1,
    max_iterations: int = 1000,
    tolerance: float = 1e-6,
) -> tuple[Tensor, Tensor, SolverStats]:
    """输入为 [样本数, 中心数] 距离矩阵，返回软分配、中心偏置和收敛统计。

    每行概率和为 1，每列期望分到 n/k 个样本。推理时沿用中心偏置，
    单条样本也能使用训练阶段得到的分配规则。

    :param cost: 每个样本到各中心的非负代价 [N,K]。
    :param epsilon: 可选，熵正则温度，须为有限正数。
    :param max_iterations: 可选，求解器的最大迭代次数。
    :param tolerance: 可选，判定迭代收敛的误差上限。
    :raises RuntimeError: 达到迭代上限后边际误差仍超过容差。
    """
    if cost.ndim != 2 or min(cost.shape) == 0 or not cost.is_floating_point():
        raise ValueError('距离必须为非空二维浮点矩阵')
    if not torch.isfinite(cost).all() or (cost < 0).any():
        raise ValueError('距离必须为非负有限数')
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('温度必须为正的有限数')
    if max_iterations <= 0 or not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError('迭代上限必须为正，容差必须位于 0 与 1 之间')
    # 双精度和 logsumexp 避免直接 exp(-distance/epsilon) 下溢。
    scores = -cost.double() / epsilon
    if not torch.isfinite(scores).all():
        raise ValueError('距离与温度比例超出数值范围')
    n, k = scores.shape
    bias = torch.zeros(k, dtype=scores.dtype, device=scores.device)
    # 每行分配总量为 1，均衡时每列应分到 n/k。对数域中把乘法缩放写成加偏置。
    target = math.log(n / k)
    for iteration in range(1, max_iterations + 1):
        # 先按行归一化，再修正列总量。列修正会改变行和，检查误差前需再次归一化。
        log_u = -torch.logsumexp(scores + bias, dim=1)
        bias = target - torch.logsumexp(scores + log_u[:, None], dim=0)
        # 去除无意义的公共偏移，便于持久化与稳定推理。
        bias -= bias.mean()
        log_p = scores + bias
        log_p -= torch.logsumexp(log_p, dim=1, keepdim=True)
        p = log_p.exp()
        error = float((p.sum(0) / (n / k) - 1).abs().max())
        if error <= tolerance:
            return p, bias, dict(iterations=iteration, marginal_error=error, converged=True)
    raise RuntimeError(f'Sinkhorn 未收敛：迭代 {max_iterations} 次，边际相对误差 {error:.6g}；请增大温度或迭代上限')
