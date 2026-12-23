"""策略协议：写入模型梯度；模型优化器由训练入口推进。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter


def shared_gradients(losses: Tensor, parameters: Sequence[Parameter]) -> Tensor:
    """将 T 个任务对共享参数的梯度展平为 [T, P]，P 为共享参数总数。

    autograd.grad 不写入参数的 .grad；保留计算图供策略随后反向传播。
    detach 后的梯度仅用于方向计算或范数统计，不构建二阶梯度图。
    调用方须保证每个任务都依赖 parameters，且提取与回写使用相同顺序。

    :param losses: 按任务顺序排列的损失向量 [任务数]。
    :param parameters: 按梯度展平顺序排列的共享模型参数。
    """
    # 每行对应一个任务，按相同的参数顺序展开梯度，使任务间的点积比较相同坐标。
    return torch.stack([torch.cat([g.detach().reshape(-1) for g in
                        torch.autograd.grad(loss, parameters, retain_graph=True)]) for loss in losses])


def assign_gradient(parameters: Sequence[Parameter], gradient: Tensor) -> None:
    """按参数顺序将 [P] 向量覆盖到共享参数的 .grad，不修改任务头。

    :param parameters: 按梯度展平顺序排列的共享模型参数。
    :param gradient: 按共享参数顺序拼接的一维梯度 [P]。
    """
    offset = 0
    for parameter in parameters:
        size = parameter.numel()
        parameter.grad = gradient[offset:offset + size].reshape_as(parameter).clone()
        offset += size


class EqualWeighting:
    """等权基线，同时提供无额外状态策略的默认生命周期接口。"""
    def __init__(self, task_types: Sequence[str], **kwargs: float) -> None:
        """记录参与等权优化的任务数。

        :param task_types: 按预测头顺序排列的任务类型，用于确定任务数。
        :param kwargs: 策略工厂透传的其他关键字选项，当前策略不使用。
        """
        self.count = len(task_types)

    def backward(
        self,
        losses: Tensor,
        parameters: Sequence[Parameter],
        gradients: Tensor,
    ) -> Optional[Tensor]:
        """接收 [T] 损失与 [T, P] 共享梯度，写入模型梯度并返回实际权重。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        :param parameters: 按梯度展平顺序排列的共享模型参数。
        :param gradients: 各任务对共享参数的展平梯度 [任务数,共享参数量]。
        """
        weights = torch.ones_like(losses)
        (weights * losses).sum().backward()
        return weights

    def end_epoch(self, losses: Tensor) -> None:
        """接收按样本数平均的整轮损失；只有依赖轮次历史的策略需要处理。

        :param losses: 按任务顺序排列的损失向量 [任务数]。
        """
        pass

    def state_dict(self) -> dict[str, object]:
        """返回空字典，等权策略没有额外的可保存状态。"""
        return {}
