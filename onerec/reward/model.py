"""用历史和整组曝光的有序 SID 预测归一化会话奖励。"""
from typing import Optional, TypedDict

from torch import Tensor, nn

from semantic_ids.vocabulary import Vocabulary
from onerec.data.schema import FeatureBatch, FeatureConfig
from onerec.features.context import UserEncoder


class RewardConfig(TypedDict):
    vocab_size: int
    sid_length: int
    session_size: int
    max_history: int
    d_model: int
    windows: FeatureConfig
    user_ids: Optional[list[int]]


class RewardModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sid_length: int,
        session_size: int,
        windows: FeatureConfig,
        max_history: int = 20,
        d_model: int = 32,
        user_ids: Optional[list[int]] = None,
    ) -> None:
        """创建以历史表示初始化、按曝光顺序读取商品的会话奖励模型。

        :param vocab_size: 包括特殊标记和所有 SID 位置区间的词表大小。
        :param sid_length: 单件商品的 SID 位置数，包含目录消歧位。
        :param session_size: 每次曝光或生成的商品数。
        :param windows: 短期和长期行为窗口及跳过阈值。
        :param max_history: 可选，每个请求最多保留的最近历史商品数。
        :param d_model: 可选，每个位置的隐藏向量维度。
        """
        super().__init__()
        self.config = RewardConfig(vocab_size=vocab_size, sid_length=sid_length, session_size=session_size,
                                   max_history=max_history, d_model=d_model, windows=windows, user_ids=user_ids)
        self.user_encoder = UserEncoder(d_model, sid_length, windows, user_ids)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.pad)
        self.item = nn.Linear(sid_length * d_model, d_model)
        self.sequence = nn.GRU(d_model, d_model, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())

    def forward(self, source: FeatureBatch, codes: Tensor) -> Tensor:
        """输入用户上下文与候选编码 [B,列表长度,SID 长度]，返回奖励 [B]。

        :param source: 用户特征批次。
        :param codes: 按曝光顺序排列的商品 token [批量,列表长度,SID 长度]。
        """
        # 历史池化排除补齐位。用历史初始化 GRU，以便奖励感知列表顺序。
        tokens, padding = self.user_encoder(source, self.embedding)
        # 先把补齐行清零，再按每个用户的有效位置数取均值，避免批内最长历史影响其他用户。
        history = tokens.masked_fill(padding.unsqueeze(-1), 0).sum(1) / (~padding).sum(1, keepdim=True)
        videos = self.item(self.embedding(codes).flatten(2))
        outputs, _ = self.sequence(videos, history.unsqueeze(0))
        item_rewards = self.head(outputs).squeeze(-1)
        return item_rewards.mean(dim=1)
