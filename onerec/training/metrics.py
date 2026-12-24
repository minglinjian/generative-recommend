"""监督训练、偏好对齐和离线评估共用的会话统计。"""
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional, TypedDict

import torch
from torch import Tensor

from onerec.features.batching import training_batch
from onerec.modules.base import OneRecBase
from onerec.training.losses import ntp_loss


class EpochMetrics(TypedDict):
    token_ce: float
    balance: float
    usage: list[list[float]]


class EpochTotals:
    """按会话数加权，避免末尾小批次占据与完整批次相同的权重。"""

    def __init__(self) -> None:
        self.count = 0
        self.ce = self.balance = 0.
        self.usage: Optional[Tensor] = None

    def add(self, size: int, ce: Tensor, balance: Tensor, shares: list[list[float]]) -> None:
        self.count += size
        self.ce += float(ce.detach()) * size
        self.balance += float(balance.detach()) * size
        contribution = torch.tensor(shares) * size
        self.usage = contribution if self.usage is None else self.usage + contribution

    def mean(self) -> EpochMetrics:
        if self.usage is None:
            raise ValueError('会话批次不能为空')
        return dict(token_ce=self.ce / self.count, balance=self.balance / self.count,
                    usage=(self.usage / self.count).tolist())


@torch.no_grad()
def validate(model: OneRecBase,
             groups: Iterable[Sequence[Mapping[str, Any]]]) -> EpochMetrics:
    """监督训练和偏好对齐共用同一组验证指标。"""
    model.eval()
    totals = EpochTotals()
    for rows in groups:
        source, inputs, targets = training_batch(rows)
        ce = ntp_loss(model.log_probability(source, inputs, targets), targets)
        balance, shares = model.routing()
        totals.add(len(rows), ce, balance, shares)
    return totals.mean()
