"""仅计算被选中的专家。固定长度的列表解码输入不含补齐位。"""
import torch
from torch import Tensor, nn


class SparseMoE(nn.Module):
    def __init__(self, width: int, hidden: int, experts: int, top_k: int, dropout: float) -> None:
        """建立路由器和独立专家，每个位置只计算选中的专家。

        :param width: 专家层的输入和输出维度。
        :param hidden: 专家前馈网络的中间层宽度。
        :param experts: 可供路由选择的专家总数。
        :param top_k: 每个位置选中的专家数，须介于 1 与专家总数之间。
        :param dropout: 训练时随机丢弃激活值的概率。
        """
        super().__init__()
        if not 1 <= top_k <= experts:
            raise ValueError('每个位置激活的专家数须在 1 和专家总数之间')
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, width)) for _ in range(experts)])
        self.top_k = top_k

    def forward(self, x: Tensor) -> Tensor:
        """对 [批量, 目标长度, 隐藏维度] 的每个位置独立路由，输出形状不变。

        :param x: 解码器隐藏状态 [批量,目标长度,隐藏维度]。
        """
        flat = x.flatten(0, 1)
        probabilities = self.router(flat).softmax(-1)
        # 使用完整 softmax 的门值，Top-1 时主损失也能向路由器传递梯度。
        gates, indices = self.select(probabilities)
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == index)
            if rows.numel():
                values = expert(flat[rows]) * gates[rows, slots, None]
                output.index_add_(0, rows, values)
        count = len(self.experts)
        self.usage = torch.bincount(indices.flatten(), minlength=count) / indices.numel()
        # 均匀路由时该辅助项为 1，惩罚门值集中在已过载的专家上。
        self.balance = count * (self.usage * probabilities.mean(0)).sum()
        return output.view_as(x)

    def select(self, probabilities: Tensor) -> tuple[Tensor, Tensor]:
        return probabilities.topk(self.top_k, dim=-1)
