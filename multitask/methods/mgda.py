"""共享参数空间中的最小范数凸组合，使用 Frank-Wolfe 精确线搜索。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter

from .base import EqualWeighting, assign_gradient


def minimum_norm_weights(
    gradients: Tensor,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> tuple[Tensor, float]:
    """求解 min 0.5 * wᵀQw，约束 w 非负且和为 1，Q = G Gᵀ。

    G 为 [T, P] 共享梯度；返回 [T] 权重及缩放后问题的对偶间隙。
    间隙用于衡量求解误差，到达迭代上限时不保证已满足容差。

    :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
    :param max_iterations: 可选，求解器的最大迭代次数。
    :param tolerance: 可选，缩放后问题的对偶间隙停止阈值。
    """
    # 双精度与整体缩放改善数值条件，不改变任务间相对尺度。
    values = gradients.double()
    magnitude = values.abs().max()
    if magnitude > 0:
        values = values / magnitude
    # 只需维护 [T, T] 的任务内积矩阵，迭代过程无需反复操作模型参数。
    gram = values @ values.T
    weights = torch.full((len(values),), 1 / len(values), dtype=torch.float64)
    gap = 0.
    for _ in range(max_iterations):
        product = gram @ weights
        # 在线性近似下选择最优单纯形顶点，即梯度分量最小的任务。
        vertex = torch.zeros_like(weights)
        vertex[product.argmin()] = 1
        direction = vertex - weights
        gap = float(-direction.dot(product))
        if gap <= tolerance:
            break
        # 沿当前权重到顶点的线段精确最小化二次目标，步长限定在 [0,1]。
        # 分母是沿搜索方向的曲率，把步长限制在 [0,1] 可保持新权重仍是凸组合。
        denominator = direction @ gram @ direction
        step = (-direction.dot(product) / denominator).clamp(0, 1)
        weights += step * direction
    product = gram @ weights
    gap = float(weights.dot(product) - product.min())
    return weights.to(gradients.dtype), gap


class MGDA(EqualWeighting):
    def backward(
        self,
        losses: Tensor,
        parameters: Sequence[Parameter],
        gradients: Tensor,
    ) -> Optional[Tensor]:
        """求解共享梯度的最小范数组合，反向传播并返回组合权重。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        weights, self.gap = minimum_norm_weights(gradients)
        # 任务头独立优化自身目标；凸组合只作用于共享参数。
        losses.sum().backward()
        assign_gradient(parameters, weights @ gradients)
        return weights

    def state_dict(self) -> dict[str, object]:
        """返回最近一次权重求解的对偶间隙，尚未求解时该值为空。"""
        return dict(duality_gap=getattr(self, 'gap', None))
