"""共享表示与独立任务头。"""
import torch
from torch import Tensor, nn


class MultiTaskModel(nn.Module):
    """共享层接收 [B, input_dim]；各头输出一列，拼接得到 [B, T]。"""
    def __init__(self, input_dim: int, task_count: int, hidden_dim: int = 16) -> None:
        """创建共享特征网络和与目标列一一对应的独立预测头。

        :param input_dim: 每条样本的输入特征维度。
        :param task_count: 独立预测头的数量，与标签列数一致。
        :param hidden_dim: 可选，隐藏层宽度。
        """
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                                    nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(task_count)])

    def forward(self, features: Tensor) -> Tensor:
        """浮点特征 [批量, 输入维度] 经共享层与任务头得到 [批量, 任务数]。

        :param features: 每行一个样本的浮点特征 [B,输入维度]。
        """
        representation = self.shared(features)
        # 各任务头读取同一份表示，按任务顺序拼接，使输出列与标签列一一对应。
        return torch.cat([head(representation) for head in self.heads], dim=1)
