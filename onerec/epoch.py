"""监督训练和验证按有效 SID 位置计算交叉熵。"""
from collections.abc import Iterable, Sequence
from typing import Optional, TypedDict

import torch
from torch import Tensor
from torch.optim import Optimizer

from onerec.data.schema import SessionExample
from onerec.model import OneRecBase
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary

from .data.dataset import batch
from .features.context import Source
from .experiment import update


class EpochMetrics(TypedDict):
    token_ce: float
    balance: float
    usage: list[list[float]]


def ntp_loss(model: OneRecBase, tensors: tuple[Source, Tensor, Tensor]) -> Tensor:
    """监督训练与偏好对齐共用真实展示列表的逐码位交叉熵。

    :param model: 对整条会话的商品编码逐位预测的生成模型。
    :param tensors: 历史、右移解码输入和监督目标三个张量。
    :return: 对有效 SID 码位取平均的标量损失。
    """
    return -model.log_probability(*tensors).sum() / tensors[-1].ne(Vocabulary.pad).sum()


def run_epoch(
    model: OneRecBase,
    catalog: Catalog,
    loader: Iterable[Sequence[SessionExample]],
    balance_weight: float = 0.,
    optimizer: Optional[Optimizer] = None,
) -> EpochMetrics:
    """遍历会话批次，提供优化器时训练，否则关闭梯度并评估。

    :param model: 对整条会话的商品编码逐位预测的生成模型。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param loader: 提供已展开历史和真实曝光列表的非空会话批次序列。
    :param balance_weight: 可选，专家负载均衡损失的系数，零表示只优化预测损失。
    :param optimizer: 传入时执行训练更新，省略时仅评估。
    :return: 按会话数加权的 token 交叉熵、负载均衡损失与各层专家使用率。
    """
    model.train(optimizer is not None)
    count = 0
    ce_total = aux_total = 0.
    usage = None
    with torch.set_grad_enabled(optimizer is not None):
        for rows in loader:
            tensors = batch(catalog, rows, model.config['max_history'])
            ce = ntp_loss(model, tensors)
            balance, shares = model.routing()
            if optimizer is not None:
                update(model, optimizer, ce + balance_weight * balance)
            count += len(rows)
            ce_total += float(ce.detach()) * len(rows)
            aux_total += float(balance.detach()) * len(rows)
            contribution = torch.tensor(shares) * len(rows)
            usage = contribution if usage is None else usage + contribution
    if usage is None:
        raise ValueError('会话批次不能为空')
    return dict(token_ce=ce_total / count, balance=aux_total / count, usage=(usage / count).tolist())
