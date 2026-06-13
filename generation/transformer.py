"""小型 Encoder–Decoder：显式目标右移由数据层完成，模型负责掩码与损失。"""
import math
from typing import Optional, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import Embedding

from semantic_ids.vocabulary import Vocabulary


class TransformerConfig(TypedDict):
    vocab_size: int
    sid_length: int
    max_history: int
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float


class SIDTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sid_length: int,
        max_history: int = 20,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        *,
        target_length: Optional[int] = None,
    ) -> None:
        """构建共享词嵌入、独立位置表和因果解码器。

        :param vocab_size: 包括特殊标记和所有 SID 位置区间的词表大小。
        :param sid_length: 单件商品的 SID 位置数，包含目录消歧位。
        :param max_history: 可选，每个请求最多保留的最近历史商品数。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
        :param num_layers: 可选，堆叠的网络层数。
        :param dim_feedforward: 可选，Transformer 前馈网络的中间层宽度。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        :param target_length: 解码位置表容量，省略时容纳一个 SID 和结束标记。
        """
        super().__init__()
        dimensions = (vocab_size, sid_length, max_history, d_model, nhead,
                      num_layers, dim_feedforward)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError('模型维度与层数必须为正整数')
        if vocab_size <= Vocabulary.sid_offset or d_model % nhead or not 0 <= dropout < 1:
            raise ValueError('词表须包含 SID，维度须整除头数，dropout 必须位于 [0,1)')
        self.config: TransformerConfig = dict(
            vocab_size=vocab_size,
            sid_length=sid_length,
            max_history=max_history,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.pad)
        self.source_positions = nn.Embedding(max_history * sid_length, d_model)
        self.target_positions = nn.Embedding(sid_length + 1 if target_length is None else target_length, d_model)
        self.dropout = nn.Dropout(dropout)
        self._build_blocks(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.output = nn.Linear(d_model, vocab_size)

    def _build_blocks(self, d_model: int, nhead: int, num_layers: int,
                      dim_feedforward: int, dropout: float) -> None:
        """允许仅解码器模型复用位置表、词嵌入和输出层。"""
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        # 禁用 nested tensor，使训练/推理及不同 padding 布局使用同一计算路径。
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)

    def _embed(self, tokens: Tensor, positions: Embedding) -> Tensor:
        """将词嵌入缩放后与位置嵌入相加，并按训练模式应用 dropout。

        :param tokens: 需要叠加位置表示的 token 矩阵 [B,L]。
        :param positions: 与当前输入序列对应的位置嵌入表。
        :return: 形状为 [批量,长度,隐藏维度] 的浮点表示。
        """
        position_ids = torch.arange(tokens.shape[1], device=tokens.device)
        return self.dropout(self.embedding(tokens) * math.sqrt(self.config['d_model'])
                            + positions(position_ids))

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """将历史 [B,S] 编码为 [B,S,D] 和布尔掩码 [B,S]，True 表示补齐。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        """
        embedded = self._embed(source, self.source_positions)
        padding = source.eq(Vocabulary.pad)
        return self.encoder(embedded, src_key_padding_mask=padding), padding

    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        """用右移输入 [B,T] 查询历史 [B,S,D]，得到词表分数 [B,T,V]。

        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        :param memory: 编码器输出的历史表示 [B,S,D]。
        :param source_padding: 编码器使用的历史补齐掩码 [B,S]。
        """
        embedded = self._embed(decoder_input, self.target_positions)
        length = decoder_input.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=decoder_input.device).triu(1)
        hidden = self.decoder(embedded, memory, tgt_mask=causal,
                              tgt_key_padding_mask=decoder_input.eq(Vocabulary.pad),
                              memory_key_padding_mask=source_padding)
        return self.output(hidden)

    def forward(self, source: Tensor, decoder_input: Tensor) -> Tensor:
        """历史 [B,S] 与右移目标 [B,T] 均为 int64，输出词表分数 [B,T,V]。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        """
        memory, padding = self.encode(source)
        return self.decode(decoder_input, memory, padding)
