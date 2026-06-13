"""用同一组模型权重计算整个切分的重构、码本和承诺损失。"""
import torch
from torch import Tensor

from common.runtime import evaluation_mode

from .model import RQVAE, compute_loss


@torch.inference_mode()
def evaluate(model: RQVAE, x: Tensor, batch_size: int = 256) -> dict[str, float]:
    """在评估模式下按样本数汇总重构、码本、承诺及总损失，返回各项均值。

    :param model: 已训练的残差量化自编码器，评估期间暂时关闭训练模式。
    :param x: 使用训练集均值与标准差变换后的商品矩阵。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    """
    device = next(model.parameters()).device
    totals = dict(reconstruction=0., codebook=0., commitment=0., total=0.)
    with evaluation_mode(model):
        for batch in x.split(batch_size):
            batch = batch.to(device)
            losses = compute_loss(model(batch), batch)
            for name, loss in losses.items():
                totals[name] += float(loss) * len(batch)
        return {name: value / len(x) for name, value in totals.items()}
