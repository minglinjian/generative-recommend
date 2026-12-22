"""按偏置选择专家，按原始概率计算输出。"""
import torch
from torch import Tensor

from onerec.modules.moe import SparseMoE


class BalancedMoE(SparseMoE):
    bias: Tensor

    def __init__(self, width: int, hidden: int, experts: int, top_k: int, dropout: float) -> None:
        super().__init__(width, hidden, experts, top_k, dropout)
        self.register_buffer('bias', torch.zeros(experts))

    def select(self, probabilities: Tensor) -> tuple[Tensor, Tensor]:
        # 偏置只改变专家入选顺序，输出权重仍来自原始路由概率。
        indices = (probabilities + self.bias).topk(self.top_k, dim=-1).indices
        return probabilities.gather(1, indices), indices
