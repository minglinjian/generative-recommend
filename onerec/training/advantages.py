"""将逐视频奖励转为批内优势。"""
from collections.abc import Sequence

import torch
from torch import Tensor

from onerec.data.schema import LoggedExposure
from onerec.reward.percentile import percentile


def advantages(scores: Tensor, dislikes: Tensor) -> Tensor:
    """严格超过批内上四分位才给正向信号，明确负反馈优先。"""
    positive = scores > torch.quantile(scores, 0.75)
    # 负反馈优先，得分超过上四分位数的其余样本记为正，其余记为零。
    return torch.where(dislikes, -1., positive.float())


def score_exposures(rows: Sequence[LoggedExposure]) -> tuple[Tensor, Tensor]:
    """只用本次请求前的成熟历史计算分位数，整屏共用同一份历史。"""
    scores = torch.tensor([[percentile(row['events'], v['duration'], v['watch'])
                            for v in row['videos']] for row in rows])
    dislikes = torch.tensor([row['dislikes'] for row in rows])
    return scores, advantages(scores, dislikes)
