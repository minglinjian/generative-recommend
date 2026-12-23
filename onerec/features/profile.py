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
        # 原始用户编号可能不连续，表内从 1 开始编号，给未见用户保留零向量。
        self.index = {u: i + 1 for i, u in enumerate(user_ids or [])}
        if self.index:
            self.identity = nn.Embedding(len(self.index) + 1, width, padding_idx=0)

    def forward(self, profile: Tensor, users: list[int]) -> Tensor:
        # 逐列消费 [B,6]，列顺序由 PROFILE_FIELDS 按下面的分组顺序展开。
        columns = iter(profile.unbind(1))
        tokens = []
        for group, project in zip(PROFILE_GROUPS, self.groups):
            values = [self.fields[key](next(columns)) for key in group]
            # 组内沿最后一维拼接，两列 [B,D] 经各组独立的投影压回 [B,D]。
            tokens.append(project(torch.cat(values, -1)))
        if self.index:
            ids = profile.new_tensor([self.index.get(u, 0) for u in users])
            # 身份向量只叠加到基础属性上，已知用户和新用户占用相同数量的位置。
            tokens[0] = tokens[0] + self.identity(ids)
        # 沿新轴保留三个画像位置，输出 [B,3,D]，供注意力分别访问。
        return torch.stack(tokens, 1)
