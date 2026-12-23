"""单商品 SID 生成与逐码位交叉熵损失。"""
from torch import Tensor, nn
from torch.nn import functional as F

from generation.transformer import SIDTransformer
from semantic_ids.vocabulary import Vocabulary


class GenerativeRecommender(SIDTransformer[Tensor]):
    def _build_blocks(self, d_model: int, nhead: int, num_layers: int,
                      dim_feedforward: int, dropout: float) -> None:
        # 每件历史商品展开为多个码字，位置表的容量按码字总数计算。
        length = self.config['max_history'] * self.config['sid_length']
        self.source_positions = nn.Embedding(length, d_model)
        super()._build_blocks(d_model, nhead, num_layers, dim_feedforward, dropout)

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """将历史 [B,S] 编码为 [B,S,D] 和布尔掩码 [B,S]，True 表示补齐。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        """
        embedded = self._embed(source, self.source_positions)
        padding = source.eq(Vocabulary.pad)
        return self.encoder(embedded, src_key_padding_mask=padding), padding

    def loss(self, source: Tensor, decoder_input: Tensor, targets: Tensor) -> Tensor:
        """计算解码目标的平均交叉熵，忽略补齐位置，保留结束标记的监督。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        :param targets: 与解码输入对齐的监督 token [B,T]，补齐位置不计损失。
        """
        logits = self(source, decoder_input)
        # 合并批次和时间轴，保留词表轴，让每个有效码位各贡献一次交叉熵。
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=Vocabulary.pad)
