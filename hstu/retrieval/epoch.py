"""用下一次点击的商品做全库分类，按样本数汇总交叉熵。"""
from typing import Sized, cast

import torch
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from common.schema import model_inputs

from .model import INPUTS, HSTURetriever


def train_epoch(model: HSTURetriever, loader: DataLoader, optimizer: Optimizer) -> float:
    """用全库分类交叉熵逐批更新召回模型。

    :param model: 本轮要更新参数的模型。
    :param loader: 提供补齐后的历史事件、有效长度与目标商品类别。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :return: 按训练样本数加权的平均交叉熵。
    """
    model.train()
    total = 0.
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        inputs = model_inputs(batch, INPUTS)
        logits = model(**inputs)
        loss = F.cross_entropy(logits, batch['targets'])
        if not torch.isfinite(loss):
            raise RuntimeError('召回损失非有限')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        # 批次损失是均值，按样本数累加以正确处理末尾不足一批的情况。
        total += loss.item() * len(batch['targets'])
    return total / len(cast(Sized, loader.dataset))
