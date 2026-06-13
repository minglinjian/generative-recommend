"""任意层数的离散 SID 统计；软边际误差由求解器单独报告。"""
import math

import torch
from torch import Tensor

from common.schema import SIDStatistics


class ClusterStatistics(SIDStatistics):
    normalized_entropy: list[float]


def sid_statistics(codes: Tensor, size: int) -> ClusterStatistics:
    """按完整编码和各层前缀统计碰撞与利用情况。

    :param codes: 每行一件商品、每列一层码本的整数编码。
    :param size: 各层码本的码字数量。
    :return: 冲突率、各层命中数、利用率、归一化熵及不同前缀数。
    """
    if codes.ndim != 2 or min(codes.shape) == 0 or codes.dtype != torch.int64:
        raise ValueError('SID 必须为非空二维 int64 张量')
    if size <= 0 or (codes < 0).any() or (codes >= size).any():
        raise ValueError('SID 超出码本范围')
    _, counts = torch.unique(codes, dim=0, return_counts=True)
    hits = [torch.bincount(column, minlength=size) for column in codes.T]
    entropies = []
    for hit in hits:
        p = hit[hit > 0].double() / len(codes)
        # 单码字命中时明确输出正零；容量为 1 的码本保持满利用率约定。
        entropy = float(-(p * p.log()).sum()) / math.log(size) if size > 1 else 1.
        entropies.append(max(0., entropy))
    return dict(num_items=len(codes), unique_sids=len(counts),
                collision_rate=1 - len(counts) / len(codes),
                colliding_item_rate=int(counts[counts > 1].sum()) / len(codes),
                max_collision_group=int(counts.max()),
                codebook_counts=[h.tolist() for h in hits],
                codebook_usage=[float((h > 0).sum()) / size for h in hits],
                normalized_entropy=entropies,
                prefix_unique_counts=[len(torch.unique(codes[:, :i], dim=0))
                                      for i in range(1, codes.shape[1] + 1)])
