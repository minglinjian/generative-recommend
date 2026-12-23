"""用户标量、行为和候选通过各自映射进入统一语义维度。"""
import torch
from torch import Tensor, nn

from mtgr.schema import FeatureSchema, FeatureState, TokenGroup


class FeatureTokenizer(nn.Module):
    """独立组投影保留异构字段；类别词表只由训练集拟合，0 表示未知。"""
    means: Tensor
    scales: Tensor
    category_values: Tensor

    def __init__(self, num_items: int, d_model: int, feature_state: FeatureState) -> None:
        """注册训练集统计量和类别表，并为各语义组建立独立投影层。

        :param num_items: 商品库中的真实商品数，不含补齐行。
        :param d_model: 每个位置的隐藏向量维度。
        :param feature_state: 仅从训练窗口拟合的分组标准化统计与类别词表。
        """
        super().__init__()
        self.register_buffer('means', torch.tensor(feature_state['means'], dtype=torch.float32))
        self.register_buffer('scales', torch.tensor(feature_state['scales'], dtype=torch.float32))
        self.register_buffer('category_values', torch.tensor(feature_state['categories'], dtype=torch.long))
        self.items = nn.Embedding(num_items + 1, d_model, padding_idx=FeatureSchema.PAD)
        self.categories = nn.Embedding(len(feature_state['categories']) + 1, d_model, padding_idx=FeatureSchema.PAD)
        self.actions = nn.Embedding(FeatureSchema.ACTION_VOCAB_SIZE, d_model, padding_idx=FeatureSchema.PAD)
        self.slots = nn.Embedding(FeatureSchema.SLOT_VOCAB_SIZE, d_model, padding_idx=FeatureSchema.PAD)
        # 输入宽度由实际拼接的四种 Embedding 和数值协议推导。
        embedding_width = sum(layer.embedding_dim for layer in
                              (self.items, self.categories, self.actions, self.slots))
        input_width = embedding_width + FeatureSchema.NUMERIC_DIM
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(input_width, d_model), nn.SiLU())
            for _ in TokenGroup
        ])

    def forward(
        self,
        groups: Tensor,
        item_ids: Tensor,
        actions: Tensor,
        slots: Tensor,
        categories: Tensor,
        numerics: Tensor,
    ) -> Tensor:
        """将各组特征投影到 [批量, 窗口长度, 隐藏维度]，补齐位置保持零向量。

        :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
        :param item_ids: 模型内部的商品索引 [B,L]，零表示无商品或补齐。
        :param actions: 行为索引 [B,L]，零表示补齐。
        :param slots: 用户属性槽位 [B,L]，非属性位置为零。
        :param categories: 预留零值的商品类别编码 [B,L]。
        :param numerics: 按 NumericFeatures 顺序排列的浮点特征 [B,L,F]。
        """
        # 输入类别是偏移后的原始值，训练词表中的行号才是 Embedding 索引。
        encoded = torch.zeros_like(categories)
        for i, category in enumerate(self.category_values, start=1):
            encoded = torch.where(categories == category, i, encoded)
        # 同一列在用户属性和商品特征中含义不同，按 Token 组取对应的训练统计量。
        numeric = (numerics - self.means[groups]) / self.scales[groups]
        # 沿通道轴合并同一位置的各类特征，保留序列轴以便和可见性掩码逐行对齐。
        inputs = torch.cat([self.items(item_ids), self.categories(encoded),
                            self.actions(actions), self.slots(slots), numeric], dim=-1)
        output = inputs.new_zeros(*groups.shape, self.items.embedding_dim)
        for group, projection in zip(TokenGroup, self.projections):
            selected = groups == group
            output[selected] = projection(inputs[selected])
        return output
