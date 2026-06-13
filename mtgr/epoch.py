"""按用户窗口训练，只用候选位置的成熟标签更新模型。"""
from typing import TypedDict

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from common.schema import model_inputs
from hstu.data.events import ACTIONS
from hstu.ranking.losses import masked_loss_with_stats
from mtgr.model import MTGRRanker
from mtgr.schema import TokenGroup

from .data.dataset import MODEL_INPUTS


class EpochMetrics(TypedDict):
    training_loss: list[float]
    valid_counts: list[int]
    skipped_batches: int


def train_epoch(model: MTGRRanker, loader: DataLoader, optimizer: Optimizer) -> EpochMetrics:
    """按批更新模型，按任务汇总整轮成熟标签的平均损失。

    :param model: 本轮要更新参数的模型。
    :param loader: 提供分组编号、窗口特征、候选标签与成熟掩码的批次。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :return: 每项任务的平均损失、有效标签数以及整批跳过次数。
    """
    model.train()
    sums, counts = torch.zeros(len(ACTIONS)), torch.zeros(len(ACTIONS))
    skipped = 0
    for batch in loader:
        # 候选掩码将 [窗口数, 序列长度, 任务数] 展平为 [候选数, 任务数]。
        # 每个候选的各任务观察期可能不同，仍需逐任务检查成熟度。
        selected = batch['groups'] == TokenGroup.TARGET
        mask = batch['mask'][selected]
        if not mask.any():
            skipped += 1
            continue
        labels = batch['labels'][selected]
        optimizer.zero_grad(set_to_none=True)
        inputs = model_inputs(batch, MODEL_INPUTS)
        logits = model(**inputs)[selected]
        loss, batch_sums, batch_counts = masked_loss_with_stats(logits, labels, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        sums += batch_sums
        counts += batch_counts

    return dict(
        training_loss=(sums / counts.clamp_min(1)).tolist(),
        valid_counts=counts.long().tolist(),
        skipped_batches=skipped,
    )
