"""SID 模型共用的参数校验、位置嵌入和解码掩码。"""
import math
from typing import TypedDict

import torch
from torch import Tensor, nn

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


def transformer_config(vocab_size: int, sid_length: int, max_history: int, d_model: int,
                       nhead: int, num_layers: int, dim_feedforward: int, dropout: float) -> TransformerConfig:
    dimensions = (vocab_size, sid_length, max_history, d_model, nhead,
                  num_layers, dim_feedforward)
    if any(type(value) is not int or value <= 0 for value in dimensions):
        raise ValueError('模型维度与层数必须为正整数')
    if vocab_size <= Vocabulary.sid_offset or d_model % nhead or not 0 <= dropout < 1:
        raise ValueError('词表须包含 SID，维度须整除头数，dropout 必须位于 [0,1)')
    return dict(
        vocab_size=vocab_size,
        sid_length=sid_length,
        max_history=max_history,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )


def embed_tokens(tokens: Tensor, embedding: nn.Embedding, positions: nn.Embedding, dropout: nn.Dropout) -> Tensor:
    """按隐藏维度缩放共享词嵌入，再叠加当前序列的位置嵌入。"""
    position_ids = torch.arange(tokens.size(1), device=tokens.device)
    return dropout(embedding(tokens) * math.sqrt(embedding.embedding_dim) + positions(position_ids))


def causal_mask(tokens: Tensor) -> Tensor:
    """屏蔽未来位置，保留当前位置已知的右移输入。"""
    length = tokens.size(1)
    return torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)


def decode_tokens(decoder: nn.TransformerDecoder, hidden: Tensor, tokens: Tensor,
                  memory: Tensor, source_padding: Tensor) -> Tensor:
    """标准解码器同时屏蔽未来位置、目标补齐和历史补齐。"""
    return decoder(hidden, memory, tgt_mask=causal_mask(tokens),
                   tgt_key_padding_mask=tokens.eq(Vocabulary.pad),
                   memory_key_padding_mask=source_padding)
