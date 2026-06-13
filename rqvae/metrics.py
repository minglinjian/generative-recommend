"""对同一模型生成的完整 Item 库 SID 进行统计。"""

import torch
from torch import Tensor

from common.schema import SIDStatistics


def sid_statistics(sids: Tensor, codebook_size: int = 64) -> SIDStatistics:
    """统计完整 SID 的碰撞、不同前缀数和每层码字使用情况，返回可序列化的报告。

    :param sids: 每件商品在各层码本中选中的整数索引 [N,L]。
    :param codebook_size: 可选，每层码本可用的码字数。
    """
    if sids.ndim != 2 or sids.shape[0] == 0 or sids.shape[1] == 0:
        raise ValueError("SID 必须为非空的 [N, L]（L 为码本层数） 张量")
    if sids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("SID 必须是整数索引")
    if codebook_size <= 0 or (sids < 0).any() or (sids >= codebook_size).any():
        raise ValueError("SID 索引必须位于码本范围内")
    sids = sids.cpu().long()
    n = len(sids)
    unique, counts = torch.unique(sids, dim=0, return_counts=True)
    hits = [torch.bincount(sids[:, i], minlength=codebook_size) for i in range(sids.shape[1])]
    return {
        'num_items': n,
        'unique_sids': len(unique),
        'collision_rate': (n - len(unique)) / n,
        'colliding_item_rate': int(counts[counts > 1].sum()) / n,
        'max_collision_group': int(counts.max()),
        'prefix_unique_counts': [len(torch.unique(sids[:, :i], dim=0)) for i in range(1, sids.shape[1] + 1)],
        'codebook_usage': [int((h > 0).sum()) / codebook_size for h in hits],
        'codebook_counts': [h.tolist() for h in hits],
    }
