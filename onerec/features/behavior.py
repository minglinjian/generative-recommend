"""短期和长期各有独立投影与位置表，底层 SID 表与目标端共享。"""
import torch
from torch import Tensor, nn

from onerec.data.schema import BEHAVIOR_SIZES


class BehaviorEncoder(nn.Module):
    # 每条曝光生成一个上下文向量。短期和长期各用一个实例，序列间的交互留给后续网络。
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
        # 位置表区分窗口内的顺序，kind 由同一窗口的所有位置共享，用于区分长短期来源。
        self.positions = nn.Embedding(limit, width)
        self.kind = nn.Parameter(torch.randn(width) * width ** -0.5)

    def forward(self, events: Tensor, embedding: nn.Embedding) -> Tensor:
        # B 为批大小，L 为行为数，S 为每件商品的码字数，D 为隐藏维度。
        # 复用目标端的码表，只合并同一件商品的码字：[B,L,S,D] → [B,L,S×D] → [B,L,D]。
        item = self.item(embedding(events[:, :, :self.sid_length]).flatten(2))
        # 剩余列按 BEHAVIOR_SIZES 的顺序逐列查表，分别得到 [B,L,D]。
        values = [table(column) for table, column in zip(
            self.fields, events[:, :, self.sid_length:].unbind(2))]
        positions = torch.arange(events.size(1), device=events.device)
        # 沿特征维拼接商品与六种反馈，保留行为轴：[B,L,7D] → [B,L,D]。
        behavior = self.project(torch.cat([item, *values], -1))
        if self.gate is not None:
            # 每条行为独立计算权重，[B,L,1] 广播到 D 个通道，窗口内的权重无需加起来等于 1。
            behavior = behavior * self.gate(torch.cat(values, -1)).sigmoid()
        # 门控只缩放内容。加上位置和类型后补齐行也可能非零，由 UserEncoder 提供掩码。
        return behavior + self.positions(positions) + self.kind
