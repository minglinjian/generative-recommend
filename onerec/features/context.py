"""把请求转换成三路张量，并合并各分支的输出和补齐掩码。"""
from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from semantic_ids.vocabulary import Vocabulary

from .behavior import BehaviorEncoder
from .profile import ProfileEncoder
from .schema import BEHAVIOR_SIZES, FULL, HISTORY, PROFILE_FIELDS, FeatureConfig


@dataclass
class FeatureBatch:
    history: Tensor
    users: list[Optional[int]]
    profile: Tensor
    short: Tensor
    long: Tensor


Source = Union[Tensor, FeatureBatch]


def history_only(history: Tensor, sid_length: int, limit: int) -> FeatureBatch:
    """兼容只提供 ID 的推理请求。未知反馈用保留位，不能把缺失值当成跳过。"""
    codes = history.view(history.size(0), -1, sid_length)
    lengths = codes[:, :, 0].ne(Vocabulary.pad).sum(1)
    recent = [row[max(0, n - limit):n] for row, n in zip(codes, lengths.tolist())]
    short = pad_sequence(recent, batch_first=True)
    empty = short.new_zeros(*short.shape[:2], len(BEHAVIOR_SIZES))
    short = torch.cat((short, empty), -1)
    profile = history.new_zeros(history.size(0), len(PROFILE_FIELDS))
    return FeatureBatch(history, [None] * history.size(0), profile, short, short[:, :0])


class UserEncoder(nn.Module):
    def __init__(self, width: int, sid_length: int, windows: FeatureConfig,
                 mode: str, user_ids: Optional[list[int]]) -> None:
        super().__init__()
        self.mode = mode
        if mode != HISTORY:
            self.profile = ProfileEncoder(width, user_ids)
        if mode == FULL:
            self.short = BehaviorEncoder(width, sid_length, windows['short_limit'])
            self.long = BehaviorEncoder(width, sid_length, windows['long_limit'], weighted=True)

    def forward(self, source: FeatureBatch, embedding: nn.Embedding,
                positions: nn.Embedding) -> tuple[Tensor, Tensor]:
        parts, masks = [], []
        if self.mode != HISTORY:
            profiles = self.profile(source.profile, source.users)
            parts.append(profiles)
            masks.append(torch.zeros(profiles.shape[:2], dtype=torch.bool, device=profiles.device))
        if self.mode == FULL:
            for branch, events in ((self.short, source.short), (self.long, source.long)):
                if events.size(1):
                    parts.append(branch(events, embedding))
                    masks.append(events[:, :, 0].eq(Vocabulary.pad))
        else:
            tokens = source.history
            parts.append(embedding(tokens) * embedding.embedding_dim ** 0.5
                         + positions(torch.arange(tokens.size(1), device=tokens.device)))
            masks.append(tokens.eq(Vocabulary.pad))
        return torch.cat(parts, 1), torch.cat(masks, 1)
