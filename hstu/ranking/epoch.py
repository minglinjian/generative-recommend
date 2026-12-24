"""按曝光候选更新排序模型，逐任务累计成熟标签损失。"""
import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from common.schema import model_inputs
from common.ranking import ACTIONS

from common.ranking.losses import masked_loss_with_stats
from .model import MODEL_INPUTS, HSTURanker


def train_epoch(model: HSTURanker, loader: DataLoader, optimizer: Optimizer) -> list[float]:
    """按批更新模型，按任务汇总整轮成熟标签的平均损失。

    :param model: 本轮要更新参数的模型。
    :param loader: 提供按候选展开的历史、标签及成熟掩码。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    """
    model.train()
    loss_sums, loss_counts = torch.zeros(len(ACTIONS)), torch.zeros(len(ACTIONS))
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        inputs = model_inputs(batch, MODEL_INPUTS)
        logits = model(**inputs)
        loss, batch_sums, batch_counts = masked_loss_with_stats(logits, batch['labels'], batch['mask'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        loss_sums += batch_sums
        loss_counts += batch_counts
    return (loss_sums / loss_counts).tolist()
