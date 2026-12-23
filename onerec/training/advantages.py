"""将逐视频奖励转为批内优势。"""
import torch
from torch import Tensor


def advantages(scores: Tensor, dislikes: Tensor) -> Tensor:
    """严格超过批内上四分位才给正向信号，明确负反馈优先。"""
    positive = scores > torch.quantile(scores, 0.75)
    # 负反馈优先，得分超过上四分位数的其余样本记为正，其余记为零。
    return torch.where(dislikes, -1., positive.float())
