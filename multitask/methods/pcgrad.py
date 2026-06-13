"""共享梯度逐任务随机投影；独立任务头保留各自原始梯度。"""
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import Parameter

from .base import EqualWeighting, assign_gradient


def project_conflicts(gradients: Tensor, generator: torch.Generator) -> Tensor:
    """输入输出均为 [T, P]；保留原始梯度，逐步修改每个任务的副本。

    :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
    :param generator: 控制任务投影顺序的随机数生成器。
    """
    projected = gradients.clone()
    for i in range(len(gradients)):
        # 投影顺序影响结果，使用独立随机数流避免改变训练批次顺序。
        for j in torch.randperm(len(gradients), generator=generator).tolist():
            if i == j:
                continue
            # 参照任务 j 的原始方向，不使用它已经被投影过的副本。
            dot = projected[i].dot(gradients[j])
            norm_squared = gradients[j].square().sum()
            # 减去沿冲突方向的分量；零梯度无方向，不能作为投影参照。
            if dot < 0 and norm_squared > 0:
                projected[i] -= dot / norm_squared * gradients[j]
    return projected


class PCGrad(EqualWeighting):
    def __init__(self, task_types: Sequence[str], seed: int = 42, **kwargs: float) -> None:
        """为冲突梯度的随机投影顺序建立独立的随机数生成器。

        :param task_types: 按预测头顺序排列的任务类型，用于确定任务数。
        :param seed: 可选，控制随机初始化或抽样顺序的种子。
        :param kwargs: 策略工厂透传的其他关键字选项，当前策略不使用。
        """
        super().__init__(task_types)
        self.generator = torch.Generator().manual_seed(seed)

    def backward(self, losses: Tensor, parameters: Sequence[Parameter], gradients: Tensor) -> None:
        """将投影后的梯度和写回共享层，保留各任务头的普通梯度。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        # 先产生所有参数的普通梯度，再仅覆盖共享层，保留独立头的梯度。
        losses.sum().backward()
        projected = project_conflicts(gradients, self.generator)
        assign_gradient(parameters, projected.sum(dim=0))
        # 投影通常不能解释为非负任务权重，不返回伪权重。
        return None

    def state_dict(self) -> dict[str, object]:
        """返回随机数生成器状态，用于复现后续投影顺序。"""
        return dict(generator_state=self.generator.get_state())
