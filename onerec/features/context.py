"""把请求转换成三路张量，并合并各分支的输出和补齐掩码。"""
from typing import Optional

import torch
from torch import Tensor, nn

from onerec.data.schema import FeatureBatch, FeatureConfig
from semantic_ids.vocabulary import Vocabulary

from .behavior import BehaviorEncoder
from .profile import ProfileEncoder


class UserEncoder(nn.Module):
    def __init__(self, width: int, sid_length: int, windows: FeatureConfig,
                 user_ids: Optional[list[int]]) -> None:
        super().__init__()
        self.profile = ProfileEncoder(width, user_ids)
        self.short = BehaviorEncoder(width, sid_length, windows['short_limit'])
        self.long = BehaviorEncoder(width, sid_length, windows['long_limit'], weighted=True)

    def forward(self, source: FeatureBatch, embedding: nn.Embedding) -> tuple[Tensor, Tensor]:
        profiles = self.profile(source.profile, source.users)
        parts = [profiles, self.short(source.short, embedding)]
        # 掩码与上下文逐位置对齐，True 表示补齐。画像始终保留，行为用首个 SID 码字判断。
        masks = [torch.zeros(profiles.shape[:2], dtype=torch.bool, device=profiles.device),
                 source.short[:, :, 0].eq(Vocabulary.pad)]
        # 新用户可能整批都没有长期行为。
        if source.long.size(1):
            parts.append(self.long(source.long, embedding))
            masks.append(source.long[:, :, 0].eq(Vocabulary.pad))
        # 沿序列轴拼接，向量 [B,L,D] 与掩码 [B,L] 使用相同的画像、短期、长期顺序。
        return torch.cat(parts, 1), torch.cat(masks, 1)
