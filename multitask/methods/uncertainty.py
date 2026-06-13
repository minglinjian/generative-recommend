"""同方差不确定性：回归高斯似然与分类温度近似。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter

from .base import EqualWeighting


class UncertaintyWeighting(EqualWeighting):
    def __init__(self, task_types: Sequence[str], learning_rate: float = .01, **kwargs: float) -> None:
        """为各任务初始化可学习的对数方差及独立优化器。

        :param task_types: 按预测头顺序排列的任务类型，用于确定任务数。
        :param learning_rate: 可选，优化器每步更新参数的学习率。
        :param kwargs: 策略工厂透传的其他关键字选项，当前策略不使用。
        """
        super().__init__(task_types)
        # 学习 log(σ²) 无需约束参数为正，exp(-s) 始终给出正的损失系数。
        self.log_variance = torch.nn.Parameter(torch.zeros(self.count))
        # MSE 的高斯似然带 1/2 系数；分类使用温度似然近似的 BCE 系数。
        self.factors = torch.tensor([1. if kind == 'binary' else .5 for kind in task_types])
        self.optimizer = torch.optim.Adam([self.log_variance], lr=learning_rate)

    def backward(
        self,
        losses: Tensor,
        parameters: Sequence[Parameter],
        gradients: Tensor,
    ) -> Optional[Tensor]:
        """按任务不确定性加权并反向传播，更新对数方差，返回本批权重。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        self.optimizer.zero_grad(set_to_none=True)
        weights = self.factors * torch.exp(-self.log_variance)
        # 0.5s 惩罚无限增大方差，防止只把任务权重压到零来降低目标。
        objective = (weights * losses + .5 * self.log_variance).sum()
        # 同一次反传计算模型与不确定性参数梯度；此处仅推进后者的优化器。
        objective.backward()
        self.optimizer.step()
        return weights.detach()

    def state_dict(self) -> dict[str, object]:
        """返回各任务的对数方差及其优化器状态。"""
        return dict(log_variance=self.log_variance.detach().clone(), optimizer=self.optimizer.state_dict())
