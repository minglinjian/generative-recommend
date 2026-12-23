"""交替软聚类及固定平衡偏置的逐层残差编码。"""
import math
from typing import TypedDict, cast

import torch
from torch import Tensor

from rqvae.model import squared_distances

from .sinkhorn import SolverStats, sinkhorn


class ClusteringOptions(TypedDict, total=False):
    num_codebooks: int
    codebook_size: int
    iterations: int
    epsilon: float
    sinkhorn_iterations: int
    tolerance: float
    center_tolerance: float
    seed: int


class BalancedRQKMeans:
    def __init__(
        self,
        num_codebooks: int = 3,
        codebook_size: int = 64,
        iterations: int = 30,
        epsilon: float = 0.1,
        sinkhorn_iterations: int = 1000,
        tolerance: float = 1e-6,
        center_tolerance: float = 1e-5,
        seed: int = 42,
    ) -> None:
        """配置逐层残差聚类，中心与偏置在调用 fit 后可用。

        :param num_codebooks: 可选，逐层量化残差的码本层数。
        :param codebook_size: 可选，每层码本可用的码字数。
        :param iterations: 可选，每层聚类更新中心的最大轮数。
        :param epsilon: 可选，熵正则温度，须为有限正数。
        :param sinkhorn_iterations: 可选，每次平衡分配允许的最大迭代次数。
        :param tolerance: 可选，判定迭代收敛的误差上限。
        :param center_tolerance: 可选，判断聚类中心停止移动的均方根阈值。
        :param seed: 可选，控制随机初始化或抽样顺序的种子。
        """
        if any(type(v) is not int or v <= 0 for v in
               (num_codebooks, codebook_size, iterations, sinkhorn_iterations)):
            raise ValueError('层数、码本大小和迭代次数必须为正整数')
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('温度必须为正的有限数')
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError('求解容差必须位于 0 与 1 之间')
        if not math.isfinite(center_tolerance) or center_tolerance <= 0:
            raise ValueError('中心容差必须为正的有限数')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('随机种子必须位于 0 到 2^32-1')
        self.config: ClusteringOptions = dict(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            iterations=iterations,
            epsilon=epsilon,
            sinkhorn_iterations=sinkhorn_iterations,
            tolerance=tolerance,
            center_tolerance=center_tolerance,
            seed=seed,
        )
        self.centers: list[Tensor] = []
        self.biases: list[Tensor] = []
        self.history: list[dict[str, object]] = []

    def _solve(self, residual: Tensor, centers: Tensor) -> tuple[Tensor, Tensor, SolverStats]:
        """按残差与中心之间的平均平方距离求平衡软分配。

        :param residual: 当前量化层尚未解释的残差矩阵 [N,D]。
        :param centers: 每行一个中心的浮点矩阵 [K,D]。
        :return: 分配矩阵、各中心偏置及本次求解的收敛统计。
        """
        return sinkhorn(squared_distances(residual, centers) / residual.shape[1],
                        self.config['epsilon'], self.config['sinkhorn_iterations'],
                        self.config['tolerance'])

    def _assign(self, residual: Tensor, centers: Tensor, bias: Tensor) -> Tensor:
        """使用固定中心与训练偏置选择最高分码字，返回每行的中心索引。

        :param residual: 当前量化层尚未解释的残差矩阵 [N,D]。
        :param centers: 每行一个中心的浮点矩阵 [K,D]。
        :param bias: 训练时求得的各中心对数偏置。
        """
        distances = squared_distances(residual, centers) / residual.shape[1]
        scores = -distances / self.config['epsilon'] + bias
        if not torch.isfinite(scores).all():
            raise ValueError('编码距离或分数超出数值范围')
        return scores.argmax(1)

    @torch.no_grad()
    def fit(self, x: Tensor) -> 'BalancedRQKMeans':
        """逐层用软分配更新中心，再按推理时的硬分配计算下一层残差。

        :param x: 每行一个样本的浮点特征矩阵 [N,D]。
        """
        if x.shape[1] == 0:
            raise ValueError('Embedding 维度必须为正数')
        if len(x) < self.config['codebook_size']:
            raise ValueError('训练样本数不能少于码本大小')
        residual = x.detach().cpu().double().clone()
        generator = torch.Generator().manual_seed(self.config['seed'])
        centers_list, biases, history = [], [], []
        for layer in range(self.config['num_codebooks']):
            centers = residual[torch.randperm(len(residual), generator=generator)
                               [:self.config['codebook_size']]].clone()
            converged = False
            for iteration in range(1, self.config['iterations'] + 1):
                p, _, info = self._solve(residual, centers)
                # p 的每列是所有样本对一个中心的权重，按列归一化得到加权均值。
                cluster_mass = p.sum(0)[:, None]
                updated = (p.T @ residual) / cluster_mass
                shift = float((updated - centers).square().mean())
                centers = updated
                history.append(dict(layer=layer + 1, iteration=iteration,
                                    center_shift=shift, **info))
                if shift <= self.config['center_tolerance'] ** 2:
                    converged = True
                    break
            # 必须重新求解最终中心，不能保存上一次中心对应的平衡偏置。
            _, bias, info = self._solve(residual, centers)
            indices = self._assign(residual, centers, bias)
            residual -= centers[indices]
            history.append(dict(layer=layer + 1, final=True, center_converged=converged,
                                residual_mse=float(residual.square().mean()), **info))
            centers_list.append(centers)
            biases.append(bias)
        self.centers, self.biases, self.history = centers_list, biases, history
        return self

    @torch.no_grad()
    def encode(self, x: Tensor) -> Tensor:
        """浮点输入 [商品数, 向量维度] 转为 int64 码字 [商品数, 码本层数]。

        :param x: 每行一个样本的浮点特征矩阵 [N,D]。
        """
        if not self.centers:
            raise ValueError('模型尚未拟合')
        residual = x.detach().cpu().double().clone()
        codes = []
        for centers, bias in zip(self.centers, self.biases):
            indices = self._assign(residual, centers, bias)
            codes.append(indices)
            # 从每个样本减去本层命中的中心，下一层只编码尚未被前面各层解释的部分。
            residual -= centers[indices]
        return torch.stack(codes, dim=1)

    def reconstruct(self, x: Tensor) -> Tensor:
        """按每层选中的码字向量求和，返回与输入同形的重构矩阵。

        :param x: 每行一个样本的浮点特征矩阵 [N,D]。
        """
        codes = self.encode(x)
        return cast(Tensor, sum(center[codes[:, layer]] for layer, center in enumerate(self.centers)))
