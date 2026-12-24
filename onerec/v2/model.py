"""历史只投影一次，各层共享同一份 K 和 V。"""
import math
from typing import Any

import torch
from torch import Tensor, nn

from generation.transformer import causal_mask, embed_tokens
from onerec import V2
from onerec.data.schema import FeatureBatch
from onerec.modules.base import OneRecBase
from onerec.modules.decoder import ContextProcessor, LazyBlock
from onerec.modules.moe import BalancedMoE


class OneRecV2(OneRecBase):
    architecture = V2

    def __init__(self, *, kv_heads: int = 1, bias_step: float = 0.001, **kwargs: Any) -> None:
        if not math.isfinite(bias_step) or bias_step < 0:
            raise ValueError('路由偏置步长须非负且有限')
        super().__init__(**kwargs)
        nhead = self.config['nhead']
        if type(kv_heads) is not int or kv_heads < 1 or nhead % kv_heads:
            raise ValueError('KV 头数须为正且整除查询头数')
        self.kv_heads = kv_heads
        self.config['kv_heads'] = kv_heads
        self.config['bias_step'] = bias_step

        d_model = self.config['d_model']
        dim_feedforward = self.config['dim_feedforward']
        dropout = self.config['dropout']
        self.history = ContextProcessor(d_model, kv_heads * (d_model // nhead))
        self.blocks = nn.ModuleList(LazyBlock(d_model, nhead, dim_feedforward, dropout)
                                    for _ in range(self.config['num_layers']))
        self.norm = nn.LayerNorm(d_model)
        if self.config['experts']:
            for block in self.blocks:
                block.ffn = BalancedMoE(d_model, dim_feedforward, self.config['experts'],
                                        self.config['top_k'], dropout)

    def encode(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        tokens, padding = self.context(source)
        return self.history(tokens), padding

    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        x = embed_tokens(decoder_input, self.embedding, self.target_positions, self.dropout)
        causal = causal_mask(decoder_input)
        # 将上下文拆为 [批次,键值头,1,序列长度,头维度]，单例轴让同组查询头共享上下文。
        kv = memory.view(*memory.shape[:2], self.kv_heads, 1, -1).transpose(1, 2).transpose(2, 3)
        valid = ~source_padding[:, None, None, None, :]
        for block in self.blocks:
            x = block(x, kv, valid, causal)
        return self.output(self.norm(x))

    def routing(self) -> tuple[Tensor, list[list[float]]]:
        usage = [b.ffn.usage.tolist() for b in self.blocks if isinstance(b.ffn, BalancedMoE)]
        return self.output.weight.new_zeros(()), usage

    def balance_experts(self) -> None:
        """每次参数更新后只调整一次，采样和验证时保持策略固定。"""
        for block in self.blocks:
            if isinstance(block.ffn, BalancedMoE):
                block.ffn.update_bias(self.config['bias_step'])
