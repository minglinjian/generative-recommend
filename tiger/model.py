"""单商品 SID 生成与逐码位交叉熵损失。"""
from torch import Tensor
from torch.nn import functional as F

from generation.transformer import SIDTransformer
from semantic_ids.vocabulary import Vocabulary


class GenerativeRecommender(SIDTransformer):
    def loss(self, source: Tensor, decoder_input: Tensor, targets: Tensor) -> Tensor:
        """计算解码目标的平均交叉熵，忽略补齐位置，保留结束标记的监督。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        :param targets: 与解码输入对齐的监督 token [B,T]，补齐位置不计损失。
        """
        logits = self(source, decoder_input)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=Vocabulary.pad)
