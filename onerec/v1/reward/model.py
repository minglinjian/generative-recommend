"""用历史和整组曝光的有序 SID 预测归一化会话奖励。"""
from typing import Optional, TypedDict

from torch import Tensor, nn

from semantic_ids.vocabulary import Vocabulary
from onerec.features.context import FeatureBatch, Source, UserEncoder
from onerec.features.schema import FeatureConfig, HISTORY


class RewardConfig(TypedDict):
    vocab_size: int
    sid_length: int
    session_size: int
    max_history: int
    d_model: int
    windows: Optional[FeatureConfig]
    feature_mode: str
    user_ids: Optional[list[int]]


class RewardModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sid_length: int,
        session_size: int,
        max_history: int = 20,
        d_model: int = 32,
        windows: Optional[FeatureConfig] = None,
        feature_mode: str = HISTORY,
        user_ids: Optional[list[int]] = None,
    ) -> None:
        """创建以历史表示初始化、按曝光顺序读取商品的会话奖励模型。

        :param vocab_size: 包括特殊标记和所有 SID 位置区间的词表大小。
        :param sid_length: 单件商品的 SID 位置数，包含目录消歧位。
        :param session_size: 每次曝光或生成的商品数。
        :param max_history: 可选，每个请求最多保留的最近历史商品数。
        :param d_model: 可选，每个位置的隐藏向量维度。
        """
        super().__init__()
        self.config = RewardConfig(vocab_size=vocab_size, sid_length=sid_length, session_size=session_size,
                           max_history=max_history, d_model=d_model, windows=windows,
                           feature_mode=feature_mode, user_ids=user_ids)
        if windows is not None:
            self.user_encoder = UserEncoder(d_model, sid_length, windows, feature_mode, user_ids)
            self.positions = nn.Embedding(max_history * sid_length, d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.pad)
        self.item = nn.Linear(sid_length * d_model, d_model)
        self.sequence = nn.GRU(d_model, d_model, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())

    def forward(self, source: Source, codes: Tensor) -> Tensor:
        """输入用户上下文与候选编码 [B,列表长度,SID 长度]，返回奖励 [B]。

        :param source: 三路用户特征或仅商品历史的 token 矩阵。
        :param codes: 按曝光顺序排列的商品 token [批量,列表长度,SID 长度]。
        """
        # 历史池化排除补齐位。用历史初始化 GRU，以便奖励感知列表顺序。
        if isinstance(source, FeatureBatch):
            tokens, padding = self.user_encoder(source, self.embedding, self.positions)
        else:
            tokens, padding = self.embedding(source), source.eq(Vocabulary.pad)
        history = tokens.masked_fill(padding.unsqueeze(-1), 0).sum(1) / (~padding).sum(1, keepdim=True)
        videos = self.item(self.embedding(codes).flatten(2))
        _, last = self.sequence(videos, history.unsqueeze(0))
        return self.head(last[0]).squeeze(-1)
