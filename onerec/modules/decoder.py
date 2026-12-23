"""将画像和长短期行为一次映射为各解码层共用的键值。"""
from torch import Tensor, nn
from torch.nn import functional as F


class ContextProcessor(nn.Module):
    def __init__(self, width: int, kv_width: int) -> None:
        super().__init__()
        self.projection = nn.Linear(width, kv_width, bias=False)
        self.scale = nn.Parameter(self.projection.weight.new_ones(kv_width))

    def forward(self, tokens: Tensor) -> Tensor:
        # 显式计算 RMSNorm，兼容未提供 nn.RMSNorm 的 PyTorch 版本。
        kv = self.projection(tokens)
        # 沿最后一维按均方根归一化，每个位置独立计算，最后按通道学习缩放系数。
        return kv * (kv.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * self.scale


class LazyBlock(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.attention = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.self_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.ffn: nn.Module = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(),
                                            nn.Dropout(dropout), nn.Linear(hidden, width))

    def forward(self, x: Tensor, kv: Tensor, valid: Tensor, causal: Tensor) -> Tensor:
        batch, length, width = x.shape
        # 将查询头按 KV 头分组，利用广播共享历史，兼容 PyTorch 2.2。
        groups = kv.size(1)
        q = self.query(self.cross_norm(x)).view(batch, length, groups, self.heads // groups, -1)
        # 两个注意力接口的布尔语义相反：这里 valid 为真表示可读，下方 causal 为真表示屏蔽。
        context = F.scaled_dot_product_attention(q.permute(0, 2, 3, 1, 4), kv, kv, attn_mask=valid)
        x = x + self.dropout(self.out(context.permute(0, 3, 1, 2, 4).reshape_as(x)))
        h = self.self_norm(x)
        x = x + self.dropout(self.attention(h, h, h, attn_mask=causal, need_weights=False)[0])
        return x + self.dropout(self.ffn(self.ffn_norm(x)))
