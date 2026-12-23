"""固定长度的会话生成模型。"""
from abc import abstractmethod
from typing import Optional

from torch import Tensor
from typing_extensions import NotRequired

from generation.transformer import SIDTransformer, TransformerConfig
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


class OneRecBase(SIDTransformer[FeatureBatch]):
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
        super().__init__(vocab_size, sid_length, max_history, d_model, nhead, num_layers,
                         dim_feedforward, dropout, target_length=session_size * (sid_length + 1) - 1)
        self.config['session_size'] = session_size
        self.config['experts'] = experts
        self.config['top_k'] = top_k
        self.config['user_ids'] = user_ids
        self.config['windows'] = windows
        self.user_encoder = UserEncoder(d_model, sid_length, windows, user_ids)
        if experts:
            self._configure_experts(d_model, dim_feedforward, experts, top_k, dropout)

    def context(self, source: FeatureBatch) -> tuple[Tensor, Tensor]:
        tokens, padding = self.user_encoder(source, self.embedding)
        return self.dropout(tokens), padding

    @abstractmethod
    def _configure_experts(self, d_model: int, dim_feedforward: int, experts: int,
                           top_k: int, dropout: float) -> None:
        """为各版本的解码层安装专家网络。"""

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
