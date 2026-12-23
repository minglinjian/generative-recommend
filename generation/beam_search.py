"""按用户批量解码，先计算完整词表概率，再按任务提供的合法分支剪枝。"""
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from generation.transformer import SIDTransformer
from semantic_ids.vocabulary import TokenSequence

Beam = tuple[TokenSequence, float]  # 前缀与累计对数概率


def _beam_sort_key(candidate: Beam) -> tuple[float, TokenSequence]:
    """优先保留累计对数概率高的路径，同分按 Token 序列升序。

    :param candidate: 由 token 前缀和累计对数概率组成的候选路径。
    """
    tokens, score = candidate
    return -score, tokens


def expand_beams(
    model: SIDTransformer,
    beams: list[list[Beam]],
    memory: Tensor,
    padding: Tensor,
    beam_width: int,
    allowed: Callable[[int, TokenSequence], Sequence[int]],
) -> list[list[Beam]]:
    """在目录允许的分支中为每个用户保留得分最高的路径。

    :param model: 负责根据历史表示和当前前缀预测下一步的解码模型。
    :param beams: 按用户分组的候选前缀及其累计对数概率。
    :param memory: 编码器输出的历史表示 [B,S,D]。
    :param padding: 历史补齐掩码 [B,S]，True 表示忽略该位置。
    :param beam_width: 每个请求在每步解码后最多保留的候选路径数。
    :param allowed: 根据用户下标和已生成前缀返回合法下一步 token 的回调。
    :return: 按原用户顺序分组的下一步候选，每组按累计对数概率降序排列。
    """
    device = memory.device
    # 将所有用户的前缀合成一次解码。owners 记录每行对应的历史，
    # 既用于复用编码结果，也用于扩展后按用户分别截断。
    owners, prefixes, scores = [], [], []
    for owner, candidates in enumerate(beams):
        for prefix, score in candidates:
            owners.append(owner)
            prefixes.append(prefix)
            scores.append(score)
    if not prefixes:
        return beams
    decoder_input = torch.tensor(prefixes, dtype=torch.long, device=device)
    owner_index = torch.tensor(owners, device=device)
    logits = model.decode(decoder_input, memory.index_select(0, owner_index),
                          padding.index_select(0, owner_index))[:, -1]
    if not torch.isfinite(logits).all():
        raise RuntimeError('生成 logits 出现非有限数')
    # 先在完整词表上计算概率，再过滤目录外的分支，保持不同前缀的分数可比。
    # 先在词表维度归一化，再用对数概率累加路径分数，避免连续相乘使数值过小。
    logprobs = logits.log_softmax(-1).cpu()
    expanded: list[list[Beam]] = [[] for _ in beams]
    for row, (owner, prefix, score) in enumerate(zip(owners, prefixes, scores)):
        for token in allowed(owner, prefix):
            expanded[owner].append(((*prefix, token), score + float(logprobs[row, token])))
    beams = []
    for candidates in expanded:
        candidates.sort(key=_beam_sort_key)
        beams.append(candidates[:beam_width])
    return beams
