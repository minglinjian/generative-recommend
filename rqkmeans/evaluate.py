"""按固定切分统计语义 ID 使用情况及标准化空间中的重构误差。"""
from collections.abc import Mapping

from torch import Tensor

from common.samples import Split
from rqkmeans.model import BalancedRQKMeans

from .metrics import sid_statistics


def evaluate(model: BalancedRQKMeans, normalized: Mapping[str, Tensor]) -> dict[str, object]:
    """对固定切分计算标准化空间中的重构误差与各层编码统计。

    :param model: 已用训练商品拟合中心和偏置的量化器。
    :param normalized: 按切分名组织的商品矩阵，均使用训练集统计量标准化。
    :return: 模型配置、样本数、均值基线及各切分的量化指标。
    """
    summary = dict(model_config=model.config, num_train=len(normalized[Split.TRAIN]),
                   num_validation=len(normalized[Split.VALIDATION]), num_test=len(normalized[Split.TEST]),
                   mean_baseline_validation_mse=float(normalized[Split.VALIDATION].square().mean()))
    for name, subset in normalized.items():
        metrics: dict[str, object] = dict(sid_statistics(model.encode(subset), model.config['codebook_size']))
        metrics['reconstruction_mse'] = float((model.reconstruct(subset) - subset).square().mean())
        summary[name] = metrics
    return summary
