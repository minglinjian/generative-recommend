"""共享 HSTU 层的下一次点击模型。"""
import math
from typing import TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from common.validation import integer
from hstu.backbone import HSTUBlock
from hstu.data.schema import EventBatch
from hstu.inputs import ACTION_VOCAB_SIZE, PAD

INPUTS = tuple(EventBatch.__annotations__)


class RetrievalOptions(TypedDict, total=False):
    d_model: int
    nhead: int
    num_layers: int
    dropout: float
    temperature: float


class RetrievalConfig(RetrievalOptions):
    num_items: int
    max_history: int


class HSTURetriever(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_history: int = 20,
        d_model: int = 32,
        nhead: int = 2,
        num_layers: int = 2,
        dropout: float = .1,
        temperature: float = .1,
    ) -> None:
        """创建共享商品嵌入的历史编码器与全库分类头。

        :param num_items: 商品库中的真实商品数，不含补齐行。
        :param max_history: 可选，最多保留的最近历史事件数，不含当前候选。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
        :param num_layers: 可选，堆叠的网络层数。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        :param temperature: 可选，概率分布的温度系数，须为有限正数。
        """
        super().__init__()
        integer(num_layers, '模型层数', 1)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('温度须为有限正数')
        self.config: RetrievalConfig = dict(
            num_items=num_items,
            max_history=max_history,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            temperature=temperature,
        )
        self.items = nn.Embedding(num_items+1, d_model, padding_idx=PAD)
        self.actions = nn.Embedding(ACTION_VOCAB_SIZE, d_model, padding_idx=PAD)
        self.layers = nn.ModuleList([HSTUBlock(d_model, nhead, max_history, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def encode_users(self, item_ids: Tensor, actions: Tensor, timestamps: Tensor, lengths: Tensor) -> Tensor:
        """返回末位有效历史的单位向量 [批量, 隐藏维度]，空历史由数据层提供 START。

        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param lengths: 每条序列补齐前的有效长度 [B]。
        """
        positions = torch.arange(item_ids.shape[1], device=item_ids.device)
        valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
        x = self.items(item_ids) + self.actions(actions)
        for layer in self.layers:
            x = layer(x, timestamps, valid)
        return F.normalize(self.norm(x[torch.arange(len(x), device=x.device), lengths-1]), dim=-1)

    def encode_items(self) -> Tensor:
        """按原商品顺序分批标准化并量化连续向量。
        :return: 每行一件商品的整数码字矩阵 [商品数,码本层数]。
        """
        return F.normalize(self.items.weight[1:], dim=-1)

    def forward(
        self, *, item_ids: Tensor, actions: Tensor, timestamps: Tensor, lengths: Tensor,
    ) -> Tensor:
        """三条 int64 历史序列 [B,L] 和有效长度 [B] 经归一化点积得到 [B,商品数] 分数。

        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param lengths: 每条序列补齐前的有效长度 [B]。
        """
        users = self.encode_users(item_ids, actions, timestamps, lengths)
        # 用户和商品已按行归一化，矩阵乘法一次得到 [用户数,商品数] 的余弦相似度，再按温度缩放。
        return users @ self.encode_items().T / self.config['temperature']
