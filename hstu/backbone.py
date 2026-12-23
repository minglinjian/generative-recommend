"""排序与召回共享的 dense HSTU 编码层。"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from common.validation import integer


class HSTUBlock(nn.Module):
    """单层因果序列编码器：时间/位置偏置、SiLU 注意力、U 门控及残差。"""
    def __init__(self, d_model: int, nhead: int, max_length: int, dropout: float = 0.1) -> None:
        """创建一层参数；d_model 为特征维度，nhead 为头数，max_length 为固定最大序列长度。

        本实现每头 Q/K/V 维度均为 d_model/nhead；dropout 用在输出投影前。
        max_length 同时决定位置偏置容量与注意力分母，不随批次 padding 长度改变。

        :param d_model: 每个位置的隐藏向量维度。
        :param nhead: 多头注意力的头数，须整除隐藏维度。
        :param max_length: 模型支持的最大序列长度。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        """
        super().__init__()
        for value in (d_model, nhead, max_length):
            integer(value, 'HSTU 维度', 1)
        if d_model % nhead or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('模型维度须能被头数整除，dropout 须在 [0,1)')
        self.d_model, self.nhead = d_model, nhead
        self.max_length, self.dropout = max_length, dropout
        self.uvqk = nn.Linear(d_model, d_model * 4, bias=False)
        self.output = nn.Linear(d_model, d_model)
        self.position_bias = nn.Parameter(torch.empty(2 * max_length - 1))
        self.time_bias = nn.Parameter(torch.empty(64))
        nn.init.normal_(self.uvqk.weight, std=.02)
        nn.init.normal_(self.position_bias, std=.02)
        nn.init.normal_(self.time_bias, std=.02)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: Tensor, timestamps: Tensor, valid: Tensor) -> Tensor:
        """把事件表示 x[B,L,D] 编码为同形输出；无效位置输出清零。

        timestamps[B,L] 是事件的 Unix 秒，valid[B,L] 标记有效 token。
        每个位置仅能聚合自身及之前的有效位置；这里输出所有位置，不负责候选打分。

        :param x: 各位置的隐藏表示 [批量,长度,隐藏维度]。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param valid: 标识有效序列位置的布尔矩阵 [B,L]。
        """
        batch, length, _ = x.shape
        normed = F.layer_norm(x, (self.d_model,), eps=1e-6)
        # Q/K 决定读取哪些位置，V 提供被聚合的信息，U 控制聚合结果的输出强度。
        u, v, q, k = F.silu(self.uvqk(normed)).chunk(4, dim=-1)
        def heads(value: Tensor) -> Tensor:
            """把隐藏维拆成多个注意力头，返回 [批量,头数,长度,每头维度] 的视图。

            :param value: 尚未拆分注意力头的投影张量 [B,L,D]。
            """
            return value.reshape(batch, length, self.nhead, self.d_model // self.nhead).transpose(1, 2)
        scores = heads(q) @ heads(k).transpose(-1, -2)
        positions = torch.arange(length, device=x.device)
        distance = positions[:, None] - positions[None, :]
        position = self.position_bias[distance + self.max_length - 1]
        # query 的时间已知；绝不借用 next-item 的未来发生时间。
        delta = (timestamps[:, :, None] - timestamps[:, None, :]).clamp_min(0)
        # 对数分桶让近期的小时间差更容易区分，超出表长的时间差共用最后一档。
        buckets = torch.log2(delta.to(torch.float64) + 1).long().clamp_max(len(self.time_bias) - 1)
        bias = position.unsqueeze(0) + self.time_bias[buckets]
        # HSTU 的权重不归一化为概率；固定分母避免同一样本因批次长度不同而变分。
        weights = F.silu(scores + bias.unsqueeze(1)) / self.max_length
        # 同时遮住未来、无效 query 和无效 key；候选 token 只能读取历史及自身。
        # 行对应查询，列对应历史。两端都有效且键不晚于查询时才允许聚合。
        allowed = (distance >= 0).unsqueeze(0) & valid[:, :, None] & valid[:, None, :]
        weights = weights * allowed.unsqueeze(1)
        # 每头先沿历史轴加权求和，再拼回 [批次,序列长度,隐藏维度]，由 u 按通道调节更新量。
        aggregated = (weights @ heads(v)).transpose(1, 2).reshape(batch, length, self.d_model)
        gated = u * F.layer_norm(aggregated, (self.d_model,), eps=1e-6)
        output = x + self.output(F.dropout(gated, self.dropout, self.training))
        return output * valid.unsqueeze(-1)


