"""MTGR 独立骨干：分组 LN → SiLU 注意力 → U 门控 → 分组 LN → 投影残差。

依据论文第 4.2 节；与现有 HSTU 的归一化位置不同，不强制共用层实现。
不加入原 HSTU 的位置/时间偏置；时间用于动态掩码。
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mtgr.schema import TokenGroup


class GroupLayerNorm(nn.Module):
    """每个语义组独立 gamma/beta，每个 Token 在最后一维归一化。"""
    def __init__(self, d_model: int) -> None:
        """为每个语义组创建独立的归一化参数。

        :param d_model: 每个位置的隐藏向量维度。
        """
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(d_model, eps=1e-6) for _ in TokenGroup])

    def forward(self, x: Tensor, groups: Tensor) -> Tensor:
        """对浮点隐藏状态 [B,L,D] 按组编号 [B,L] 处理，输出形状不变。

        :param x: 各位置的隐藏表示 [批量,长度,隐藏维度]。
        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        """
        output = torch.zeros_like(x)
        for group, norm in zip(TokenGroup, self.norms):
            selected = groups == group
            output[selected] = norm(x[selected])
        return output


class MTGRBlock(nn.Module):
    """输入/输出 [B,L,D]；使用配置的固定缩放，聚合规模不改变已有目标分数。"""
    def __init__(self, d_model: int, nhead: int, dropout: float, attention_scale: float) -> None:
        """创建带分组归一化、门控注意力和残差连接的窗口编码层。

        :param d_model: 每个位置的隐藏向量维度。
        :param nhead: 多头注意力的头数，须整除隐藏维度。
        :param dropout: 训练时随机丢弃激活值的概率。
        :param attention_scale: 注意力聚合的固定除数，训练与推理须一致。
        """
        super().__init__()
        self.nhead = nhead
        self.attention_scale = attention_scale
        self.input_norm = GroupLayerNorm(d_model)
        self.output_norm = GroupLayerNorm(d_model)
        # 四路投影对应 U、V、Q、K，是层的固定计算结构，不是业务特征维度。
        self.uvqk = nn.Linear(d_model, 4 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, groups: Tensor, allowed: Tensor) -> Tensor:
        """对浮点隐藏状态 [B,L,D] 按组编号 [B,L] 处理，输出形状不变。

        :param x: 各位置的隐藏表示 [批量,长度,隐藏维度]。
        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        :param allowed: 位置可见性矩阵 [B,L,L]，True 表示允许关注。
        """
        batch, length, dimension = x.shape
        # 论文将四个映射描述为 MLP；此处使用线性层 + SiLU，且不使用 softmax。
        u, v, q, k = F.silu(self.uvqk(self.input_norm(x, groups))).chunk(4, dim=-1)

        def heads(value: Tensor) -> Tensor:
            """把隐藏维拆成多个注意力头，返回 [批量,头数,长度,每头维度] 的视图。

            :param value: 尚未拆分注意力头的投影张量 [B,L,D]。
            """
            return value.reshape(batch, length, self.nhead, dimension // self.nhead).transpose(1, 2)

        # 论文按总长度缩放；固定分母避免未来/无关候选的数量影响当前结果。
        # 此配置随模型保存，不能因推理 batch 或请求候选数量变化而改变。
        scores = heads(q) @ heads(k).transpose(-1, -2)
        # 所有注意力头共享同一份可见性规则，增加单例头维后按头广播。
        weights = F.silu(scores) * allowed.unsqueeze(1) / self.attention_scale
        values = (weights @ heads(v)).transpose(1, 2).reshape(batch, length, dimension)
        update = self.output(self.output_norm(u * values, groups))
        return (x + self.dropout(update)) * groups.ne(0).unsqueeze(-1)
