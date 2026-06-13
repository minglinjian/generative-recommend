"""使用右移的真实 SID 训练解码器，按有效 Token 数汇总损失。"""
from typing import Union

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from semantic_ids.vocabulary import Vocabulary
from tiger.model import GenerativeRecommender


def train_epoch(
    model: GenerativeRecommender,
    loader: DataLoader,
    optimizer: Optimizer,
    device: Union[str, torch.device],
    epoch: int,
) -> float:
    """以真实 SID 的右移序列监督解码器，逐批更新模型。

    :param model: 本轮要更新参数的模型。
    :param loader: 按批提供补齐后的历史、右移解码输入和监督目标。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :param device: 执行张量计算的设备。
    :param epoch: 当前训练轮次，用于定位异常批次。
    :return: 按非补齐目标 token 数加权的整轮平均交叉熵。
    """
    model.train()
    total_loss, total_tokens = 0., 0
    for source, decoder_input, targets in loader:
        source = source.to(device)
        decoder_input = decoder_input.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(source, decoder_input, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f'第 {epoch} 轮损失出现非有限数')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        # 交叉熵按有效 Token 求均值，汇总整轮损失时使用同一分母。
        count = int(targets.ne(Vocabulary.pad).sum())
        total_loss += float(loss.detach()) * count
        total_tokens += count
    return total_loss / total_tokens
