"""候选条件兴趣聚合；复用时点特征协议，不依赖 Teacher 权重。"""
from typing import TypedDict

import torch
from torch import Tensor, nn

from hstu.data.events import ACTIONS
from mtgr.schema import FeatureState, TokenGroup
from mtgr.tokenizer import FeatureTokenizer


class DINConfig(TypedDict):
    num_items: int
    feature_state: FeatureState
    max_history: int
    max_tokens: int
    d_model: int
    dropout: float


class DINRanker(nn.Module):
    """窗口仅为输入容器，每个候选独立读取严格早于曝光的行为。"""

    def __init__(
        self,
        num_items: int,
        feature_state: FeatureState,
        max_history: int = 20,
        max_tokens: int = 512,
        d_model: int = 16,
        dropout: float = .1,
    ) -> None:
        """创建按候选聚合历史兴趣的 DIN 排序器。

        :param num_items: 商品库中的真实商品数，不含补齐行。
        :param feature_state: 仅从训练窗口拟合的分组标准化统计与类别词表。
        :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
        :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        """
        super().__init__()
        if d_model <= 0 or not 0 <= dropout < 1:
            raise ValueError('表示维度须为正，dropout 须在 [0,1)')
        self.config: DINConfig = dict(
            num_items=num_items,
            feature_state=feature_state,
            max_history=max_history,
            max_tokens=max_tokens,
            d_model=d_model,
            dropout=dropout,
        )
        self.tokenizer = FeatureTokenizer(num_items, d_model, feature_state)
        # 激活网络拼接 query、key、差、积；融合网络拼接候选、兴趣、用户属性。
        self.activation = nn.Sequential(nn.Linear(4*d_model, d_model), nn.Sigmoid(), nn.Linear(d_model, 1))
        self.fusion = nn.Sequential(nn.Linear(3*d_model, d_model), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(d_model, len(ACTIONS))

    def representations(
        self,
        groups: Tensor,
        timestamps: Tensor,
        item_ids: Tensor,
        actions: Tensor,
        slots: Tensor,
        categories: Tensor,
        numerics: Tensor,
    ) -> Tensor:
        """每个候选独立聚合历史兴趣，输出保留窗口位置，便于和教师模型对齐。

        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param slots: 用户属性槽位 [B,L]，非属性位置为零。
        :param categories: 预留零值的商品类别编码 [B,L]。
        :param numerics: 按 NumericFeatures 顺序排列的浮点特征 [B,L,F]。
        """
        x = self.tokenizer(groups, item_ids, actions, slots, categories, numerics)
        output = torch.zeros_like(x)
        for b in range(len(groups)):
            targets = groups[b].eq(TokenGroup.TARGET)
            history = groups[b].eq(TokenGroup.STATIC) | groups[b].eq(TokenGroup.REALTIME)
            # 每个候选与每条历史配对，激活网络输出 [候选数, 历史长度]。
            candidates = x[b, targets]
            behaviors = x[b, history]
            query = candidates[:, None, :].expand(-1, len(behaviors), -1)
            keys = behaviors[None, :, :].expand(len(candidates), -1, -1)
            # 对每个候选逐条比较历史：差向量保留方向，逐元素乘积刻画对应通道的共同激活。
            interactions = torch.cat((query, keys, query - keys, query * keys), dim=-1)
            weights = self.activation(interactions).squeeze(-1)
            # 窗口内的请求共享历史，但各自只能读取严格早于曝光的行为。
            allowed = timestamps[b, history][None, :] < timestamps[b, targets][:, None]
            # DIN 局部激活权重不做 softmax；空历史自然得到零兴趣向量。
            interest = (weights * allowed.to(weights.dtype)) @ behaviors
            profile = x[b, groups[b].eq(TokenGroup.PROFILE)].sum(0).expand(len(candidates), -1)
            output[b, targets] = self.fusion(torch.cat((candidates, interest, profile), -1))
        return output

    def forward(
        self,
        groups: Tensor,
        timestamps: Tensor,
        item_ids: Tensor,
        actions: Tensor,
        slots: Tensor,
        categories: Tensor,
        numerics: Tensor,
    ) -> Tensor:
        """离散字段为 int64 [B,L]，数值特征为 float32 [B,L,F]。返回 [B,L,任务数]，仅候选位置有效。

        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param slots: 用户属性槽位 [B,L]，非属性位置为零。
        :param categories: 预留零值的商品类别编码 [B,L]。
        :param numerics: 按 NumericFeatures 顺序排列的浮点特征 [B,L,F]。
        """
        hidden = self.representations(groups, timestamps, item_ids, actions, slots, categories, numerics)
        return self.head(hidden) * groups.eq(TokenGroup.TARGET).unsqueeze(-1)
