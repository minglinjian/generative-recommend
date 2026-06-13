"""仅用训练 Token 拟合连续特征标准化与类别词表。"""
import torch

from mtgr.data.dataset import WindowDataset
from mtgr.schema import FeatureSchema, FeatureState, TokenGroup


def fit_features(dataset: WindowDataset) -> FeatureState:
    """按语义组统计五维数值；常量维度缩放为 1，未知类别编码为 0。

    每个窗口的共享 Token 只统计一次，与实际训练组织一致；不读取验证/测试数据。
    使用 float64 累加，避免价格或计数较大时方差相减精度不足。

    :param dataset: 仅限训练切分的数据集，避免将留出数据用于统计。
    :return: 各组均值、缩放系数和排序去重后的类别表。
    """
    sums = torch.zeros(FeatureSchema.STATS_SHAPE, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    counts = torch.zeros(FeatureSchema.GROUP_VOCAB_SIZE, dtype=torch.float64)
    categories = set()
    for position in range(len(dataset)):
        row = dataset[position]
        categories.update(row['categories'][row['categories'] > 0].tolist())
        for group in TokenGroup:
            values = row['numerics'][row['groups'] == group].double()
            sums[group] += values.sum(0)
            squares[group] += values.square().sum(0)
            counts[group] += len(values)
    means = sums / counts.clamp_min(1).unsqueeze(1)
    variance = (squares / counts.clamp_min(1).unsqueeze(1) - means.square()).clamp_min(0)
    scales = variance.sqrt()
    scales[scales < 1e-6] = 1
    return dict(means=means.tolist(), scales=scales.tolist(), categories=sorted(categories))
