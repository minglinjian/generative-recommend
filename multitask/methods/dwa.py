"""以此前两个完整 epoch 的损失比计算权重，前两轮等权。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter

from .base import EqualWeighting


class DynamicWeightAverage(EqualWeighting):
    def __init__(self, task_types: Sequence[str], temperature: float = 2., **kwargs: float) -> None:
        """初始化动态任务加权策略，前两轮采用等权。

        :param task_types: 按预测头顺序排列的任务类型，用于确定任务数。
        :param temperature: 可选，控制任务权重的集中程度，温度越高越接近等权。
        :param kwargs: 策略工厂透传的其他关键字选项，当前策略不使用。
        """
        super().__init__(task_types)
        self.temperature = temperature
        self.history: list[Tensor] = []

    def backward(
        self,
        losses: Tensor,
        parameters: Sequence[Parameter],
        gradients: Tensor,
    ) -> Optional[Tensor]:
        """根据最近两轮的损失比计算权重，写入加权梯度并返回本批权重。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        weights = torch.ones_like(losses)
        # 当前轮不参与权重计算，因此整轮各批次使用同一组权重。
        if len(self.history) >= 2:
            # 比值越大表示下降越慢；温度越高，权重越接近等权。
            ratio = self.history[-1] / self.history[-2].clamp_min(1e-12)
            # softmax 乘任务数，使权重总和与等权基线一致。
            weights = self.count * torch.softmax(ratio / self.temperature, dim=0)
        (weights * losses).sum().backward()
        return weights

    def end_epoch(self, losses: Tensor) -> None:
        """记录本轮平均损失的副本，只保留最近两轮。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        """
        self.history = (self.history + [losses.detach().clone()])[-2:]

    def state_dict(self) -> dict[str, object]:
        """返回最近两轮损失和计算任务权重所用的温度。"""
        return dict(history=self.history, temperature=self.temperature)
