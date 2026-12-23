"""权重仅由梯度平衡目标更新，不接收模型损失的直接梯度。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter

from .base import EqualWeighting


class GradNorm(EqualWeighting):
    def __init__(
        self,
        task_types: Sequence[str],
        learning_rate: float = .01,
        alpha: float = 1.5,
        **kwargs: float,
    ) -> None:
        """初始化可训练任务权重及其独立优化器。

        :param task_types: 按预测头顺序排列的任务类型，用于确定任务数。
        :param learning_rate: 可选，优化器每步更新参数的学习率。
        :param alpha: 可选，GradNorm 中相对训练速度的指数。
        :param kwargs: 策略工厂透传的其他关键字选项，当前策略不使用。
        """
        super().__init__(task_types)
        self.weights = torch.nn.Parameter(torch.ones(self.count))
        self.optimizer = torch.optim.Adam([self.weights], lr=learning_rate)
        self.initial_losses: Optional[Tensor] = None
        self.alpha = alpha

    def backward(
        self,
        losses: Tensor,
        parameters: Sequence[Parameter],
        gradients: Tensor,
    ) -> Optional[Tensor]:
        """分别更新任务权重与模型梯度，二者使用独立的反向传播路径。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        # 首批损失作为固定基准，后续比较的是各任务相对自身起点的下降速度。
        if self.initial_losses is None:
            self.initial_losses = losses.detach().clone().clamp_min(1e-12)
        # 保存更新前的权重供本批模型使用；detach 阻止模型损失直接优化权重。
        applied = self.weights.detach().clone()
        # 原始梯度已 detach，因此范数目标只对 weights 求导，不更新共享模型。
        norms = self.weights * gradients.norm(dim=1)
        # 相对初始损失的比值越大，任务下降越慢，目标梯度范数随相对训练速度调整。
        rates = losses.detach() / self.initial_losses
        # 相对损失比高于均值表示学得较慢，应获得更大的目标梯度范数。
        # 目标整体 detach，避免优化器通过改变目标本身来降低平衡损失。
        target = (norms.mean() * (rates / rates.mean().clamp_min(1e-12)).pow(self.alpha)).detach()
        self.optimizer.zero_grad(set_to_none=True)
        (norms - target).abs().sum().backward()
        self.optimizer.step()
        # 投影回正权重并固定总和，避免所有权重同时缩小这一退化解。
        with torch.no_grad():
            self.weights.clamp_(min=1e-6)
            self.weights.mul_(self.count / self.weights.sum())
        (applied * losses).sum().backward()
        return applied

    def state_dict(self) -> dict[str, object]:
        """返回当前任务权重、初始损失及权重优化器状态。"""
        return dict(weights=self.weights.detach().clone(), initial_losses=self.initial_losses,
                    alpha=self.alpha, optimizer=self.optimizer.state_dict())
