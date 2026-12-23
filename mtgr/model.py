"""MTGR 三目标精排：共享用户窗口，只从候选 Token 读取预测。"""
from typing import TypedDict

from torch import Tensor, nn

from hstu.data.events import ACTIONS
from mtgr.schema import FeatureState, TokenGroup

from .backbone import MTGRBlock
from .masking import attention_mask
from .tokenizer import FeatureTokenizer


class MTGRConfig(TypedDict):
    num_items: int
    feature_state: FeatureState
    max_history: int
    max_tokens: int
    d_model: int
    nhead: int
    num_layers: int
    dropout: float


class MTGRRanker(nn.Module):
    """forward 返回 [B,L,3] logits，调用方仅对 TokenGroup.TARGET 位置监督和输出。"""

    def __init__(
        self,
        num_items: int,
        feature_state: FeatureState,
        max_history: int = 20,
        max_tokens: int = 512,
        d_model: int = 32,
        nhead: int = 2,
        num_layers: int = 2,
        dropout: float = .1,
    ) -> None:
        """构建共享窗口编码器和仅在候选位置读取的多任务预测头。

        :param num_items: 商品库中的真实商品数，不含补齐行。
        :param feature_state: 仅从训练窗口拟合的分组标准化统计与类别词表。
        :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
        :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
        :param d_model: 可选，每个位置的隐藏向量维度。
        :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
        :param num_layers: 可选，堆叠的网络层数。
        :param dropout: 可选，训练时随机丢弃激活值的概率。
        """
        super().__init__()
        if nhead <= 0 or d_model <= 0 or d_model % nhead:
            raise ValueError('模型维度和头数须为正，且模型维度须能被头数整除')
        if num_layers <= 0 or not 0 <= dropout < 1:
            raise ValueError('至少需要一层注意力，dropout 须在 [0,1)')
        self.config: MTGRConfig = dict(
            num_items=num_items,
            feature_state=feature_state,
            max_history=max_history,
            max_tokens=max_tokens,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.tokenizer = FeatureTokenizer(num_items, d_model, feature_state)
        self.layers = nn.ModuleList([MTGRBlock(d_model, nhead, dropout, max_tokens) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, len(ACTIONS)))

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
        """掩码由模型构造；标签永不进入 Tokenizer，避免意外反馈泄漏。

        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param slots: 用户属性槽位 [B,L]，非属性位置为零。
        :param categories: 预留零值的商品类别编码 [B,L]。
        :param numerics: 按 NumericFeatures 顺序排列的浮点特征 [B,L,F]。
        """
        allowed = attention_mask(groups, timestamps)
        x = self.tokenizer(groups, item_ids, actions, slots, categories, numerics)
        for layer in self.layers:
            x = layer(x, groups, allowed)
        return x * groups.eq(TokenGroup.TARGET).unsqueeze(-1)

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
        x = self.representations(groups, timestamps, item_ids, actions, slots, categories, numerics)
        # 预测头含偏置，零向量也可能产生非零分数，因此输出端再清除非目标位置。
        return self.head(x) * groups.eq(TokenGroup.TARGET).unsqueeze(-1)
