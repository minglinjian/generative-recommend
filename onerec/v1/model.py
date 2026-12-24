"""用编码器整合历史，在解码层中使用可选的稀疏专家。"""
from typing import Optional

import torch
from torch import Tensor, nn

from generation.transformer import decode_tokens, embed_tokens
from onerec import V1
from onerec.data.schema import FeatureBatch, FeatureConfig
from onerec.modules.base import OneRecBase
from onerec.modules.moe import SparseMoE


class OneRecV1(OneRecBase):
    architecture = V1

    def __init__(
        self,
        vocab_size: int,
        sid_length: int,
        session_size: int,
        windows: FeatureConfig,
        max_history: int = 20,
        d_model: int = 32,
        nhead: int = 2,
        num_layers: int = 1,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
        experts: int = 0,
        top_k: int = 1,
        user_ids: Optional[list[int]] = None,
    ) -> None:
        super().__init__(vocab_size, sid_length, session_size, windows, max_history, d_model,
                         nhead, num_layers, dim_feedforward, dropout, experts, top_k, user_ids)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        # 禁用 nested tensor，使训练/推理及不同 padding 布局使用同一计算路径。
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        if experts:
            self._configure_experts(d_model, dim_feedforward, experts, top_k, dropout)

    def encode(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        tokens, padding = self.context(source)
        return self.encoder(tokens, src_key_padding_mask=padding), padding

    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        x = embed_tokens(decoder_input, self.embedding, self.target_positions, self.dropout)
        hidden = decode_tokens(self.decoder, x, decoder_input, memory, source_padding)
        return self.output(hidden)

    def _configure_experts(self, d_model: int, dim_feedforward: int, experts: int,
                           top_k: int, dropout: float) -> None:
        for layer in self.decoder.layers:
            # 用完整专家块代替原 FFN，保留解码层的残差、输出 dropout 和归一化。
            layer.linear1 = SparseMoE(d_model, dim_feedforward, experts, top_k, dropout)
            layer.activation = nn.Identity()
            layer.dropout = nn.Identity()
            layer.linear2 = nn.Identity()

    def routing(self) -> tuple[Tensor, list[list[float]]]:
        """汇总最近一次前向传播的专家路由统计。
        :return: 各层均衡损失的均值和逐层专家使用率，稠密模型返回零标量和空列表。
        """
        layers = [layer.linear1 for layer in self.decoder.layers if isinstance(layer.linear1, SparseMoE)]
        if not layers:
            return self.output.weight.new_zeros(()), []
        return torch.stack([m.balance for m in layers]).mean(), [m.usage.tolist() for m in layers]
