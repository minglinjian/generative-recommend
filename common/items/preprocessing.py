"""用训练集统计量标准化商品向量；不依赖具体量化算法。"""
from torch import Tensor


def fit_standardizer(training: Tensor) -> tuple[Tensor, Tensor]:
    """仅用训练集拟合逐列标准化参数。

    :param training: 只含训练集商品的浮点矩阵 [N,D]。
    :return: 均值和总体标准差两个 [D] 向量，标准差下限为 1e-6。
    """
    # 每列单独统计训练集尺度。常量列的标准差为零，设置下限可避免标准化时除零。
    return training.mean(dim=0), training.std(dim=0, unbiased=False).clamp_min(1e-6)


def standardize(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """使用训练集统计量逐列中心化并缩放商品特征。

    :param x: 每行一个样本的浮点特征矩阵 [N,D]。
    :param mean: 训练集各特征维度的均值 [D]。
    :param std: 训练集各特征维度的标准差 [D]，每项须为正数。
    :return: 与输入同形的标准化矩阵。
    """
    return (x - mean) / std
