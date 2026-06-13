"""把请求转换成三路张量，并合并各分支的输出和补齐掩码。"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from onerec.data.schema import Event, UserContext
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary

from .behavior import BehaviorEncoder
from .profile import ProfileEncoder
from .schema import BEHAVIOR_SIZES, FULL, HISTORY, PROFILE_GROUPS, FeatureConfig, behavior_fields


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
    profile = history.new_zeros(history.size(0), sum(map(len, PROFILE_GROUPS)))
    return FeatureBatch(history, [None] * history.size(0), profile, short, short[:, :0])


def collate(catalog: Catalog, history: Tensor, contexts: Sequence[UserContext]) -> FeatureBatch:
    """每个行为位置保存整件商品的 SID 和各行为字段。整批无长期行为时长度为零。"""
    width = len(catalog.sizes) + len(BEHAVIOR_SIZES)

    def encode(events: list[Event], context: UserContext) -> Tensor:
        rows = []
        for event in events:
            sid = catalog.item_to_sid[event['item_id']]
            rows.append([*catalog.vocabulary.encode(sid), *behavior_fields(event, context)])
        return torch.tensor(rows, dtype=torch.long).reshape(-1, width)

    fields = [key for group in PROFILE_GROUPS for key in group]
    profile = torch.tensor([[c['profile'][k] for k in fields] for c in contexts])
    short = pad_sequence([encode(c['short'], c) for c in contexts], batch_first=True)
    long = pad_sequence([encode(c['long'], c) for c in contexts], batch_first=True)
    return FeatureBatch(history, [c['user_id'] for c in contexts], profile, short, long)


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
