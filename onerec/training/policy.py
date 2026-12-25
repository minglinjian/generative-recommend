"""按历史曝光重放合法前缀，计算当前策略的逐码位概率。"""
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from onerec.data.dataset import encode_lists
from onerec.modules.generation import Generator
from onerec.data.schema import FeatureBatch, LoggedExposure
from semantic_ids.vocabulary import Vocabulary

from onerec.modules.base import OneRecBase


@dataclass
class Exposure:
    source: FeatureBatch
    inputs: Tensor
    allowed: Tensor
    old: Tensor

    def probabilities(self, model: OneRecBase) -> Tensor:
        """重放同一前缀，跳过固定的 BOS 边界，返回每个视频各码位的概率。"""
        stride = self.old.size(-1) + 1
        logits = model(self.source, self.inputs[:, :-1])
        steps = torch.arange(logits.size(1))
        steps = steps[steps % stride != stride - 1]
        # 重算动作概率时复用历史策略的合法集合，让新旧策略在相同候选范围内归一化。
        scores = logits[:, steps].masked_fill(~self.allowed, -torch.inf)
        targets = self.inputs[:, steps + 1]
        return scores.softmax(-1).gather(-1, targets.unsqueeze(-1)).reshape_as(self.old)


def replay(generator: Generator, rows: Sequence[LoggedExposure]) -> Exposure:
    """按日志中的视频顺序重建合法前缀，历史概率只从曝光记录读取。"""
    source, codes = encode_lists(generator.catalog, rows)
    boundary = torch.full_like(codes[:, :, :1], Vocabulary.bos)
    tokens = torch.cat((boundary, codes), dim=2).flatten(1)
    allowed = torch.zeros(len(rows), generator.size * generator.width,
                          generator.catalog.vocabulary.size, dtype=torch.bool)
    for i, sequence in enumerate(tokens.tolist()):
        for step in range(generator.size * generator.width):
            # 每件商品前都有一个固定 BOS，不参与概率比计算。
            end = step + step // generator.width + 1
            allowed[i, step, generator.allowed(set(), tuple(sequence[:end]))] = True
    old = torch.tensor([row['old'] for row in rows], dtype=torch.float32)
    return Exposure(source, tokens, allowed, old)
