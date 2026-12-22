"""画像按基础属性、地区设备、注册与活跃度分别生成一个上下文位置。"""
from typing import Optional

import torch
from torch import Tensor, nn

from onerec.data.schema import PROFILE_GROUPS, PROFILE_SIZES


class ProfileEncoder(nn.Module):
    def __init__(self, width: int, user_ids: Optional[list[int]]) -> None:
        super().__init__()
        self.fields = nn.ModuleDict({k: nn.Embedding(n + 1, width, padding_idx=0)
                                     for k, n in PROFILE_SIZES.items()})
        self.groups = nn.ModuleList(nn.Sequential(nn.Linear(len(group) * width, width),
                                                  nn.GELU(), nn.LayerNorm(width))
                                    for group in PROFILE_GROUPS)
        self.index = {u: i + 1 for i, u in enumerate(user_ids or [])}
        if self.index:
            self.identity = nn.Embedding(len(self.index) + 1, width, padding_idx=0)

    def forward(self, profile: Tensor, users: list[Optional[int]]) -> Tensor:
        columns = iter(profile.unbind(1))
        tokens = []
        for group, project in zip(PROFILE_GROUPS, self.groups):
            values = [self.fields[key](next(columns)) for key in group]
            tokens.append(project(torch.cat(values, -1)))
        if self.index:
            ids = profile.new_tensor([self.index.get(u, 0) if u is not None else 0 for u in users])
            tokens[0] = tokens[0] + self.identity(ids)
        return torch.stack(tokens, 1)
