"""用编码器整合历史，在解码层中使用可选的稀疏专家。"""
import torch
from torch import Tensor, nn

from onerec import V1
from onerec.data.schema import FeatureBatch
from onerec.modules.base import OneRecBase
from onerec.modules.moe import SparseMoE


class OneRecV1(OneRecBase):
    architecture = V1

    def encode(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        tokens, padding = self.context(source)
        return self.encoder(tokens, src_key_padding_mask=padding), padding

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
