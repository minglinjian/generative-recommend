"""短期和长期各有独立投影与位置表，底层 SID 表与目标端共享。"""
import torch
from torch import Tensor, nn

from onerec.data.schema import BEHAVIOR_SIZES


class BehaviorEncoder(nn.Module):
    def __init__(self, width: int, sid_length: int, limit: int, *, weighted: bool = False) -> None:
        super().__init__()
        self.sid_length = sid_length
        self.item = nn.Linear(sid_length * width, width)
        self.fields = nn.ModuleList(nn.Embedding(n + 1, width, padding_idx=0)
                                    for n in BEHAVIOR_SIZES.values())
        self.project = nn.Sequential(nn.Linear((1 + len(self.fields)) * width, width),
                                     nn.GELU(), nn.LayerNorm(width))
        # 长期行为由反馈和时距共同决定保留强度，门值不读取当前目标。
        self.gate = nn.Linear(len(self.fields) * width, 1) if weighted else None
        self.positions = nn.Embedding(limit, width)
        self.kind = nn.Parameter(torch.randn(width) * width ** -0.5)

    def forward(self, events: Tensor, embedding: nn.Embedding) -> Tensor:
        item = self.item(embedding(events[:, :, :self.sid_length]).flatten(2))
        values = [table(column) for table, column in zip(
            self.fields, events[:, :, self.sid_length:].unbind(2))]
        positions = torch.arange(events.size(1), device=events.device)
        behavior = self.project(torch.cat([item, *values], -1))
        if self.gate is not None:
            behavior = behavior * self.gate(torch.cat(values, -1)).sigmoid()
        return behavior + self.positions(positions) + self.kind
