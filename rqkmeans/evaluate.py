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
    summary: dict[str, object] = dict(model_config=model.config)
    if Split.VALIDATION in normalized:
        # 在标准化空间中，始终预测训练集均值等价于预测零向量，误差就是验证样本的均方值。
        summary['mean_baseline_validation_mse'] = float(normalized[Split.VALIDATION].square().mean())
    for name, subset in normalized.items():
        summary[f'num_{name}'] = len(subset)
        metrics: dict[str, object] = dict(sid_statistics(model.encode(subset), model.config['codebook_size']))
        metrics['reconstruction_mse'] = float((model.reconstruct(subset) - subset).square().mean())
        summary[name] = metrics
    return summary


def main() -> None:
    import json
    from pathlib import Path
    from common.cli import parser_for

    parser = parser_for('使用保存的权重独立评估留出样本')
    parser.add_argument('--checkpoint', type=Path, required=True, help='模型权重')
    parser.add_argument('--test-file', type=Path, required=True, help='测试样本')
    parser.add_argument('--validation-file', type=Path, required=True, help='验证样本')
    args = parser.parse_args()
    from common.items.dataset import load_items
    from .checkpoint import load_model
    model, _ = load_model(args.checkpoint)
    result = evaluate(model, {Split.TEST: load_items(args.test_file)['embeddings'],
                              Split.VALIDATION: load_items(args.validation_file)['embeddings']})
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
