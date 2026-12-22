"""历史只投影一次，各层共享同一份 K 和 V。"""
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from onerec import V2
from onerec.data.schema import Source
from onerec.modules.base import OneRecBase

from .context import ContextProcessor
from .moe import BalancedMoE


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
        context = F.scaled_dot_product_attention(q.permute(0, 2, 3, 1, 4), kv, kv, attn_mask=valid)
        x = x + self.dropout(self.out(context.permute(0, 3, 1, 2, 4).reshape_as(x)))
        h = self.self_norm(x)
        x = x + self.dropout(self.attention(h, h, h, attn_mask=causal, need_weights=False)[0])
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class OneRecV2(OneRecBase):
    architecture = V2

    def __init__(self, *, kv_heads: int = 1, bias_step: float = 0.001, **kwargs: Any) -> None:
        if not math.isfinite(bias_step) or bias_step < 0:
            raise ValueError('路由偏置步长须非负且有限')
        self.kv_heads = kv_heads
        super().__init__(**kwargs)
        self.config['kv_heads'] = kv_heads
        self.config['bias_step'] = bias_step

    def _build_blocks(self, d_model: int, nhead: int, num_layers: int,
                      dim_feedforward: int, dropout: float) -> None:
        if self.kv_heads < 1 or nhead % self.kv_heads:
            raise ValueError('KV 头数须为正且整除查询头数')
        self.history = ContextProcessor(d_model, self.kv_heads * (d_model // nhead))
        self.blocks = nn.ModuleList(LazyBlock(d_model, nhead, dim_feedforward, dropout)
                                    for _ in range(num_layers))
        self.norm = nn.LayerNorm(d_model)

    def _configure_experts(self, d_model: int, dim_feedforward: int, experts: int,
                           top_k: int, dropout: float) -> None:
        for block in self.blocks:
            block.ffn = BalancedMoE(d_model, dim_feedforward, experts, top_k, dropout)

    def encode(self, source: Source) -> tuple[Tensor, Tensor]:
        tokens, padding = self.context(source)
        return self.history(tokens), padding

    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        x = self._embed(decoder_input, self.target_positions)
        length = x.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        kv = memory.view(*memory.shape[:2], self.kv_heads, 1, -1).transpose(1, 2).transpose(2, 3)
        valid = ~source_padding[:, None, None, None, :]
        for block in self.blocks:
            x = block(x, kv, valid, causal)
        return self.output(self.norm(x))

    def routing(self) -> tuple[Tensor, list[list[float]]]:
        usage = [b.ffn.usage.tolist() for b in self.blocks if isinstance(b.ffn, BalancedMoE)]
        return self.output.weight.new_zeros(()), usage

    @torch.no_grad()
    def balance_experts(self) -> None:
        """每次参数更新后只调整一次，采样和验证时保持策略固定。"""
        for block in self.blocks:
            if isinstance(block.ffn, BalancedMoE):
                layer = block.ffn
                layer.bias.add_((layer.usage.mean() - layer.usage).sign(), alpha=self.config['bias_step'])
