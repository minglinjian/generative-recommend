"""偏好训练关闭 dropout，使每轮开始时策略和参考模型对相同列表的打分一致。"""
from collections.abc import Iterable, Iterator
from typing import TypeVar

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from onerec.v1.model import OneRecV1
from semantic_ids.catalog import Catalog

from onerec.data.dataset import batch
from onerec.epoch import ntp_loss
from onerec.experiment import update
from .losses import dpo
from .preferences import CHOSEN, REJECTED

T = TypeVar('T')


def repeated_batches(loader: Iterable[T]) -> Iterator[T]:
    """反复遍历可重新迭代的非空数据源，使较短的一组批次能够循环使用。

    :param loader: 每次遍历均能产生批次的非空可迭代对象。
    :yield: 当前轮的下一个批次，轮末从头重新遍历。
    """
    while True:
        yield from loader


def align_epoch(
    model: OneRecV1,
    reference: OneRecV1,
    catalog: Catalog,
    loader: DataLoader,
    ntp_loader: DataLoader,
    optimizer: Optimizer,
    beta: float,
    dpo_weight: float,
) -> dict[str, float]:
    """用真实曝光的预测损失与列表偏好损失联合更新生成策略。

    :param model: 要更新的生成策略，关闭 dropout 后与冻结参考策略比较。
    :param reference: 本轮开始时冻结的策略快照，用于计算参考对数概率。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param loader: 逐批提供同一历史下的偏好列表与落选列表。
    :param ntp_loader: 提供真实曝光列表的监督训练批次。
    :param optimizer: 执行参数更新的优化器。
    :param beta: 策略相对参考模型的对数胜算差缩放系数。
    :param dpo_weight: 偏好损失相对于下一 token 预测损失的系数。
    :return: 每步平均总损失、两项分损失和按偏好对统计的判断准确率。
    """
    model.eval()
    total = ntp_total = dpo_total = 0.
    correct = count = 0
    # 两种筛选条件独立。较长的数据集遍历一次，较短的用完后重新洗牌。
    steps = max(len(loader), len(ntp_loader))
    pairs = repeated_batches(loader)
    sessions = repeated_batches(ntp_loader)
    for _ in range(steps):
        rows = next(pairs)
        targets = batch(catalog, next(sessions), model.config['max_history'])
        ntp = ntp_loss(model, targets)
        positive, negative = [batch(catalog, rows, model.config['max_history'], field)
                              for field in (CHOSEN, REJECTED)]
        with torch.no_grad():
            ref_pos = reference.log_probability(*positive)
            ref_neg = reference.log_probability(*negative)
        preference, logits = dpo(model.log_probability(*positive), model.log_probability(*negative),
                                 ref_pos, ref_neg, beta)
        loss = ntp + dpo_weight * preference
        update(model, optimizer, loss)
        total += loss.item()
        ntp_total += ntp.item()
        dpo_total += preference.item()
        correct += int((logits > 0).sum())
        count += len(rows)
    return dict(loss=total / steps, ntp_loss=ntp_total / steps, dpo_loss=dpo_total / steps,
                preference_accuracy=correct / count)
