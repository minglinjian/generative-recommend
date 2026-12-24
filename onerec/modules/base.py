"""固定长度的会话生成模型。"""
from abc import ABC, abstractmethod
from typing import Optional

from torch import Tensor, nn
from typing_extensions import NotRequired

from generation.transformer import TransformerConfig, transformer_config
from semantic_ids.vocabulary import Vocabulary

from onerec.data.schema import FeatureBatch, FeatureConfig
from onerec.features.context import UserEncoder


class OneRecConfig(TransformerConfig):
    session_size: int
    experts: int
    top_k: int
    windows: FeatureConfig
    user_ids: Optional[list[int]]
    kv_heads: NotRequired[int]
    bias_step: NotRequired[float]


class OneRecBase(nn.Module, ABC):
    architecture: str
    config: OneRecConfig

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
        """按每件商品的 SID 和边界标记计算解码长度，可将解码器前馈层换成专家网络。

        :param vocab_size: 包括特殊标记和所有 SID 位置区间的词表大小。
        :param sid_length: 单件商品的 SID 位置数，包含目录消歧位。
        :param session_size: 每次曝光或生成的商品数。
        :param windows: 短期和长期行为窗口及跳过阈值。
        :param max_history: 可选，每个请求最多保留的最近历史商品数。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
        :param num_layers: 可选，堆叠的网络层数。
        :param dim_feedforward: 可选，Transformer 前馈网络的中间层宽度。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        :param experts: 可选，每层专家数，设为零时使用普通前馈网络。
        :param top_k: 可选，每个解码位置激活的专家数，仅在启用专家网络时使用。
        """
        if session_size < 1 or experts < 0:
            raise ValueError('会话长度必须为正，专家数不能为负')
        super().__init__()
        config = transformer_config(vocab_size, sid_length, max_history, d_model, nhead,
                                    num_layers, dim_feedforward, dropout)
        self.config = OneRecConfig(**config, session_size=session_size, experts=experts,
                                   top_k=top_k, user_ids=user_ids, windows=windows)
        # 相邻商品之间插入边界标记，最后一件商品后无需分隔。
        target_length = session_size * (sid_length + 1) - 1
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.pad)
        self.target_positions = nn.Embedding(target_length, d_model)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(d_model, vocab_size)
        self.user_encoder = UserEncoder(d_model, sid_length, windows, user_ids)

    def context(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        tokens, padding = self.user_encoder(source, self.embedding)
        return self.dropout(tokens), padding

    @abstractmethod
    def encode(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        """返回可在多步生成中复用的历史表示和补齐掩码。"""

    @abstractmethod
    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        """根据历史表示和右移的会话前缀预测词表分数。"""

    def forward(self, source: FeatureBatch, decoder_input: Tensor) -> Tensor:
        """根据历史和右移目标 [B,T]，输出词表分数 [B,T,V]。

        :param source: 任务定义的历史输入。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        """
        memory, padding = self.encode(source)
        return self.decode(decoder_input, memory, padding)

    def balance_experts(self) -> None:
        """优化后按需调整路由，默认无需额外更新。"""

    @abstractmethod
    def routing(self) -> tuple[Tensor, list[list[float]]]:
        """返回均衡损失和各层使用率。"""

    def log_probability(self, source: FeatureBatch, inputs: Tensor, targets: Tensor) -> Tensor:
        """按有效位置累加 [B,T] 目标的对数概率，返回每条列表的分数 [B]。

        :param source: 用户特征批次。
        :param inputs: 已按商品边界插入起始标记的解码输入 [B,T]。
        :param targets: 与解码输入对齐的监督 token [B,T]，补齐位置不计损失。
        """
        logits = self(source, inputs)
        # 从 [批次,位置,词表] 中逐位置取出真实码字的对数概率，再按样本求和。
        scores = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return scores.masked_fill(targets.eq(Vocabulary.pad), 0).sum(1)
