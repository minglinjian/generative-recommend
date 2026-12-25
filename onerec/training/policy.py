"""在不重复商品的合法前缀上采样，并按相同条件重算策略概率。"""
from dataclasses import dataclass

import torch
from torch import Tensor

from onerec.data.dataset import collate_user_features
from onerec.modules.generation import Generator
from onerec.data.schema import FeatureBatch, UserContext
from semantic_ids.vocabulary import Vocabulary

from onerec.modules.base import OneRecBase


@dataclass
class Exposure:
    source: FeatureBatch
    inputs: Tensor
    allowed: Tensor
    old: Tensor
    items: list[list[int]]

    def probabilities(self, model: OneRecBase) -> Tensor:
        """重放同一前缀，跳过固定的 BOS 边界，返回每个视频各码位的概率。"""
        stride = self.old.size(-1) + 1
        logits = model(self.source, self.inputs[:, :-1])
        steps = torch.arange(logits.size(1))
        steps = steps[steps % stride != stride - 1]
        # 重算动作概率时复用采样时的合法集合，让新旧策略在相同候选范围内归一化。
        scores = logits[:, steps].masked_fill(~self.allowed, -torch.inf)
        targets = self.inputs[:, steps + 1]
        return scores.softmax(-1).gather(-1, targets.unsqueeze(-1)).reshape_as(self.old)


@torch.no_grad()
def sample(generator: Generator, contexts: list[UserContext]) -> Exposure:
    """为每个用户抽取推荐视频，记录生成视频编码时每一步选中该数字的概率。

    每次更新模型时，都用当前模型重新计算这些概率，与抽取时保存的概率比较。
    """
    model = generator.model.eval()
    source = collate_user_features(generator.catalog, contexts)
    memory, padding = model.encode(source)
    boundary = torch.full((len(contexts), 1), Vocabulary.bos)
    tokens = boundary[:, :0]
    masks, old = [], []
    for _ in range(generator.size):
        tokens = torch.cat((tokens, boundary), 1)
        for _ in range(generator.width):
            logits = model.decode(tokens, memory, padding)[:, -1]
            allowed = torch.zeros_like(logits, dtype=torch.bool)
            for i, prefix in enumerate(tokens.tolist()):
                allowed[i, generator.allowed(set(), tuple(prefix))] = True
            probabilities = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
            action = torch.multinomial(probabilities, 1)
            masks.append(allowed)
            # 只保存实际抽中码字的概率，后续按商品和码位与新策略逐项比较。
            old.append(probabilities.gather(1, action))
            tokens = torch.cat((tokens, action), 1)
    items = [generator.items(tuple(row)) for row in tokens.tolist()]
    return Exposure(source, tokens, torch.stack(masks, 1),
                    torch.cat(old, 1).view(-1, generator.size, generator.width), items)
