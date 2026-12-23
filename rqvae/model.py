"""显式实现残差量化、梯度隔离与三项损失。"""
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def squared_distances(x: Tensor, centers: Tensor) -> Tensor:
    """输入样本 [N,D] 和中心 [K,D]，返回平方距离矩阵 [N,K]。

    :param x: 每行一个样本的浮点特征矩阵 [N,D]。
    :param centers: 每行一个中心的浮点矩阵 [K,D]。
    """
    # 直接差平方避免 ||x||²+||e||²-2x·e 在相近码字处发生浮点抵消。
    # K-means 会传入整个训练集，分块限制 [N,K,D] 中间张量的峰值。
    blocks = []
    for batch in x.split(1024):
        blocks.append((batch[:, None, :] - centers[None, :, :]).square().sum(-1))
    return torch.cat(blocks)


class Codebook(nn.Module):
    """以欧氏距离最近邻选择可训练码字。"""

    def __init__(self, dim: int, size: int) -> None:
        """创建可训练的码字向量表。

        :param dim: 码字向量的维度。
        :param size: 该码本包含的可训练码字数。
        """
        super().__init__()
        if dim <= 0 or size <= 0:
            raise ValueError("码字维度和码本大小必须为正数")
        self.embedding = nn.Embedding(size, dim)
        nn.init.uniform_(self.embedding.weight, -1 / size, 1 / size)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """将 [批量, 码字维度] 映射为同形码字和 int64 索引 [批量]。

        :param x: 待匹配最近码字的连续向量 [批量,码字维度]。
        """
        # 离散索引不可微；码字查表保留梯度，供 codebook loss 使用。
        with torch.no_grad():
            indices = squared_distances(x, self.embedding.weight).argmin(dim=1)
        return self.embedding(indices), indices


@dataclass
class QuantizerOutput:
    quantized: Tensor
    indices: Tensor
    codebook_loss: Tensor
    commitment_loss: Tensor


class ResidualQuantizer(nn.Module):
    def __init__(self, dim: int = 32, num_codebooks: int = 3, codebook_size: int = 64) -> None:
        """创建多层码本，每层量化前面各层留下的残差。

        :param dim: 可选，码字向量的维度。
        :param num_codebooks: 可选，逐层量化残差的码本层数。
        :param codebook_size: 可选，每层码本可用的码字数。
        """
        super().__init__()
        if num_codebooks <= 0:
            raise ValueError("码本数量必须为正数")
        self.dim = dim
        self.codebooks = nn.ModuleList([Codebook(dim, codebook_size) for _ in range(num_codebooks)])

    def forward(self, z: Tensor) -> QuantizerOutput:
        """逐层量化剩余误差，返回直通向量、每层码字索引和两类训练损失。

        :param z: 编码器输出的连续隐向量 [B,潜在维度]。
        """
        # 每轮开始时，残差等于编码器输出减去已选码字之和。两者都保留原始向量维度。
        residual = z
        quantized = torch.zeros_like(z)
        indices, codebook_losses, commitment_losses = [], [], []
        for book in cast(Iterable[Codebook], self.codebooks):
            code, index = book(residual)
            # 两项误差数值相同，梯度方向不同。前者更新码字，后者约束编码器输出。
            codebook_losses.append(F.mse_loss(code, residual.detach()))
            commitment_losses.append(F.mse_loss(residual, code.detach()))
            quantized = quantized + code
            # 后层只优化自身码本，不能通过残差反向修改前层码字。
            residual = residual - code.detach()
            indices.append(index)
        # 只做一次 STE，避免三层分别直通造成 Encoder 梯度放大。
        straight_through = z + (quantized - z).detach()
        return QuantizerOutput(
            # 每层为每个样本选一个编号，沿新轴堆叠得到 [样本数,码本层数]。
            straight_through, torch.stack(indices, dim=1),
            torch.stack(codebook_losses).mean(), torch.stack(commitment_losses).mean(),
        )

    @torch.no_grad()
    def initialize_codebooks(self, z: Tensor, iterations: int = 20, seed: int = 42) -> None:
        """在训练隐向量上逐层运行聚类，用所得中心覆盖码本权重。

        :param z: 编码器输出的连续隐向量 [B,潜在维度]。
        :param iterations: 可选，每层聚类更新中心的最大轮数。
        :param seed: 可选，控制随机初始化或抽样顺序的种子。
        :raises ValueError: 迭代轮数无效，或样本数量少于每层码字数。
        """
        if iterations <= 0:
            raise ValueError("K-means 迭代次数必须为正数")
        # 初始化在 CPU 上完成，独立生成器不扰动训练随机数序列。
        residual = z.detach().cpu().float().clone()
        generator = torch.Generator().manual_seed(seed)
        for book in cast(Iterable[Codebook], self.codebooks):
            size = book.embedding.num_embeddings
            if len(residual) < size:
                raise ValueError("初始化样本数不能少于码本大小")
            centers = residual[torch.randperm(len(residual), generator=generator)[:size]].clone()
            for _ in range(iterations):
                distances = squared_distances(residual, centers)
                errors, assignments = distances.min(dim=1)
                counts = torch.bincount(assignments, minlength=size)
                sums = torch.zeros_like(centers).index_add_(0, assignments, residual)
                centers = sums / counts.clamp_min(1).unsqueeze(1)
                empty = counts == 0
                if empty.any():
                    # 空簇使用误差最大的不同样本，避免除零或保留无效中心。
                    centers[empty] = residual[errors.topk(int(empty.sum())).indices]
            book.embedding.weight.copy_(centers.to(book.embedding.weight))
            # 最后一次更新可能移动中心，重新分配后才能得到下一层的训练残差。
            assignments = squared_distances(residual, centers).argmin(dim=1)
            residual = residual - centers[assignments]


class Encoder(nn.Sequential):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        """构建从连续商品特征到量化隐空间的编码网络。

        :param input_dim: 每条样本的输入特征维度。
        :param hidden_dim: 隐藏层宽度。
        :param latent_dim: 编码器输出与量化码字共用的向量维度。
        """
        super().__init__(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))


class Decoder(nn.Sequential):
    def __init__(self, latent_dim: int, hidden_dim: int, input_dim: int) -> None:
        """构建从量化隐向量到原始特征空间的重构网络。

        :param latent_dim: 编码器输出与量化码字共用的向量维度。
        :param hidden_dim: 隐藏层宽度。
        :param input_dim: 每条样本的输入特征维度。
        """
        super().__init__(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))


@dataclass
class ModelOutput:
    reconstruction: Tensor
    indices: Tensor
    codebook_loss: Tensor
    commitment_loss: Tensor


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        num_codebooks: int = 3,
        codebook_size: int = 64,
    ) -> None:
        """连接编码器、残差量化器和解码器，建立商品向量重构模型。

        :param input_dim: 可选，每条样本的输入特征维度。
        :param hidden_dim: 可选，隐藏层宽度。
        :param latent_dim: 可选，编码器输出与量化码字共用的向量维度。
        :param num_codebooks: 可选，逐层量化残差的码本层数。
        :param codebook_size: 可选，每层码本可用的码字数。
        """
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim,
                           num_codebooks=num_codebooks, codebook_size=codebook_size)
        if any(value <= 0 for value in self.config.values()):
            raise ValueError("模型各项维度与数量必须为正数")
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.quantizer = ResidualQuantizer(latent_dim, num_codebooks, codebook_size)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def forward(self, x: Tensor) -> ModelOutput:
        """输入浮点向量 [批量, 输入维度]，返回同形重构、整数索引 [批量, 码本层数] 和标量损失。

        :param x: 每行一个样本的浮点特征矩阵 [N,D]。
        """
        quantized = self.quantizer(self.encoder(x))
        return ModelOutput(self.decoder(quantized.quantized), quantized.indices,
                           quantized.codebook_loss, quantized.commitment_loss)


def compute_loss(output: ModelOutput, target: Tensor, beta: float = 0.25) -> dict[str, Tensor]:
    """将重构误差、码本损失与加权承诺损失合并为训练目标。

    :param output: 前向计算得到的重构结果、码字索引及两项量化损失。
    :param target: 与重构结果逐行对应的原始输入 [B,D]。
    :param beta: 可选，承诺损失在总损失中的非负系数。
    :return: 包含三项分损失和总损失的标量张量字典。
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("Commitment 权重必须是非负有限数")
    reconstruction = F.mse_loss(output.reconstruction, target)
    return {
        'reconstruction': reconstruction,
        'codebook': output.codebook_loss,
        'commitment': output.commitment_loss,
        'total': reconstruction + output.codebook_loss + beta * output.commitment_loss,
    }
