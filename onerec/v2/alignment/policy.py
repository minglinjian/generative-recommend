"""在不重复商品的合法前缀上采样，并按相同条件重算策略概率。"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from onerec.data.dataset import collate_user_features
from onerec.generation import Generator
from onerec.data.schema import UserContext
from onerec.features.context import Source
from semantic_ids.vocabulary import Vocabulary

from ..model import OneRecV2


@dataclass
class Exposure:
    source: Source
    inputs: Tensor
    allowed: Tensor
    old: Tensor
    items: list[list[int]]

    def probabilities(self, model: OneRecV2) -> Tensor:
        """重放同一前缀，跳过固定的 BOS 边界，返回每个视频各码位的概率。"""
        stride = self.old.size(-1) + 1
        logits = model(self.source, self.inputs[:, :-1])
        steps = torch.arange(logits.size(1))
        steps = steps[steps % stride != stride - 1]
        scores = logits[:, steps].masked_fill(~self.allowed, -torch.inf)
        targets = self.inputs[:, steps + 1]
        return scores.softmax(-1).gather(-1, targets.unsqueeze(-1)).reshape_as(self.old)


@torch.no_grad()
def sample(generator: Generator, histories: list[list[int]],
           contexts: Optional[list[UserContext]] = None) -> Exposure:
    """固定曝光时的码位概率，后续多次更新期间不再改变。"""
    model = generator.model.eval()
    source = collate_user_features(generator.catalog, histories, model.config['max_history'], contexts)
    memory, padding = model.encode(source)
    boundary = torch.full((len(histories), 1), Vocabulary.bos)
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
            old.append(probabilities.gather(1, action))
            tokens = torch.cat((tokens, action), 1)
    items = [generator.items(tuple(row)) for row in tokens.tolist()]
    return Exposure(source, tokens, torch.stack(masks, 1),
                    torch.cat(old, 1).view(-1, generator.size, generator.width), items)


def gbpo(current: Tensor, old: Tensor, advantages: Tensor) -> Tensor:
    """技术报告式 11–12。分母停止梯度，视频优势广播到其全部 SID 码位。"""
    advantage = advantages.unsqueeze(-1)
    bound = torch.where(advantage >= 0, current.detach(), 1 - current.detach())
    denominator = torch.maximum(old.detach(), bound)
    return -(current / denominator * advantage).mean()
