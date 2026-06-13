"""可读 dense HSTU：SiLU 注意力、时间/位置偏置与 UVQK 门控。

算法依据 Meta ICML 2024 HSTU；候选序列和三目标头为本项目排序适配。
不依赖官方 FBGEMM/jagged 算子，不宣称复现工业实现的吞吐。
"""
from typing import TypedDict

import torch
from torch import Tensor, nn

from common.validation import integer
from hstu.backbone import HSTUBlock
from hstu.data.events import ACTIONS
from hstu.data.schema import EventBatch
from hstu.inputs import ACTION_VOCAB_SIZE, PAD

MODEL_INPUTS = tuple(EventBatch.__annotations__)


class RankerConfig(TypedDict):
    num_items: int
    max_history: int
    d_model: int
    nhead: int
    num_layers: int
    dropout: float


class HSTURanker(nn.Module):
    """Item/行为 embedding + 多层 HSTU + 三目标预测头，按候选独立编码。"""

    def __init__(
        self,
        num_items: int,
        max_history: int = 20,
        d_model: int = 32,
        nhead: int = 2,
        num_layers: int = 2,
        dropout: float = .1,
    ) -> None:
        """创建排序模型，num_items 不含 padding，max_history 按事件数计。

        config 保存重载所需参数；Item 与行为 embedding 相加，最后输出三个 logits。
        不学习 user_id embedding，用户差异由输入历史体现。

        :param num_items: 商品库中的真实商品数，不含补齐行。
        :param max_history: 可选，最多保留的最近历史事件数，不含当前候选。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
        :param num_layers: 可选，堆叠的网络层数。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        """
        super().__init__()
        integer(num_layers, '模型层数', 1)
        self.config: RankerConfig = dict(
            num_items=num_items,
            max_history=max_history,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.items = nn.Embedding(num_items + 1, d_model, padding_idx=PAD)
        self.actions = nn.Embedding(ACTION_VOCAB_SIZE, d_model, padding_idx=PAD)
        self.layers = nn.ModuleList([HSTUBlock(d_model, nhead, max_history + 1, dropout)
                                     for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(ACTIONS))

    def forward(self, item_ids: Tensor, actions: Tensor, timestamps: Tensor, lengths: Tensor) -> Tensor:
        """输入候选级批次，返回 [B,3] logits，依次对应点击、收藏、购买。

        item_ids/actions/timestamps 均为 [B,L] int64，lengths 为 [B] int64。
        每行最后一个有效 token 必须是候选，其余右侧位置为零 padding。
        取候选位置的隐藏状态预测；训练交给 BCE，推理再 sigmoid，避免重复转换概率。

        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param lengths: 每条序列补齐前的有效长度 [B]。
        """
        batch, width = item_ids.shape
        positions = torch.arange(width, device=item_ids.device)
        valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
        rows = torch.arange(batch, device=item_ids.device)
        x = self.items(item_ids) + self.actions(actions)
        for layer in self.layers:
            x = layer(x, timestamps, valid)
        # 候选在每行真实长度的末位，不能直接取 x[:, -1]（可能是 padding）。
        return self.head(self.norm(x[rows, lengths - 1]))
