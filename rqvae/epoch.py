"""联合优化重构、码本和承诺损失，轮末由评估模块统一计算指标。"""
import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .model import RQVAE, compute_loss


def train_epoch(
    model: RQVAE,
    loader: DataLoader,
    optimizer: Optimizer,
    device: torch.device,
    epoch: int,
) -> None:
    """遍历训练批次，联合优化重构、码本与承诺损失，原地更新模型。

    :param model: 本轮要更新参数的模型。
    :param loader: 每批提供一个只含标准化商品矩阵的单元素元组。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :param device: 执行张量计算的设备。
    :param epoch: 当前训练轮次，用于定位异常批次。
    """
    model.train()
    for (batch,) in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        losses = compute_loss(model(batch), batch)
        if not all(torch.isfinite(loss) for loss in losses.values()):
            raise RuntimeError(f"第 {epoch} 轮损失出现非有限数，训练已停止")
        losses['total'].backward()
        optimizer.step()
