"""只对成熟的曝光标签计算多任务 BCE。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def masked_loss(logits: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
    """返回三目标的标量 BCE 损失，只使用观察窗口已成熟的标签。

    logits/labels/mask 形状均为 [B,3]；mask 必须为 bool，标签为 0/1。
    先对每个目标的有效标签求均值，再对有监督的目标等权平均；
    全批次无有效标签时报错。未成熟位置梯度为零，排序权重不参与此损失。

    :param logits: 各候选在每个任务上的原始分数，尚未应用 sigmoid。
    :param labels: 按候选与任务对齐的二元标签。
    :param mask: 与标签同形的布尔掩码，True 表示观察窗口已结束。
    """
    loss, _, _ = masked_loss_with_stats(logits, labels, mask)
    return loss


def masked_loss_with_stats(logits: Tensor, labels: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """对准备好的标签计算一次 BCE，返回训练损失及各任务的损失和、成熟数。

    反向传播时各有效任务等权。整轮日志需按成熟数加权，不能直接平均各批损失。

    :param logits: 各候选在每个任务上的原始分数，尚未应用 sigmoid。
    :param labels: 按候选与任务对齐的二元标签。
    :param mask: 与标签同形的布尔掩码，True 表示观察窗口已结束。
    """
    counts = mask.sum(0)
    active = counts > 0
    if not active.any():
        raise ValueError('批次没有有效监督标签')
    elementwise = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    sums = (elementwise * mask).sum(0)
    loss = (sums[active] / counts[active]).mean()
    if not torch.isfinite(loss):
        raise RuntimeError('排序损失非有限')
    return loss, sums.detach(), counts
