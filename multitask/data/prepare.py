"""共享潜变量生成相关任务，准备阶段固定数据集归属。"""
import math

import torch

from common.cli import parser_for
from common.samples import Split, save_samples
from common.schema import FilePath, Manifest
from common.validation import integer

from .schema import TaskSample


def prepare(
    output_dir: FilePath,
    mode: str = 'mixed',
    n_samples: int = 1000,
    seed: int = 42,
    noise: float = .3,
    scale: float = 5.,
    correlation: float = .5,
) -> Manifest:
    """混合模式依次生成两个二分类任务和一个回归任务，标签列与 task_types 对齐。

    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param mode: 任务组合，可选 binary、regression 或 mixed。
    :param n_samples: 可选，切分前生成的总样本数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param noise: 可选，加入任务信号的高斯噪声尺度。
    :param scale: 可选，回归任务目标值的缩放系数。
    :param correlation: 可选，任务信号与共享因子的相关系数，取值在 [-1,1]。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    integer(n_samples, '样本数', 30)
    integer(seed, '种子', 0)
    if mode not in ('binary', 'regression', 'mixed'):
        raise ValueError('任务模式必须为 binary、regression 或 mixed')
    if not all(math.isfinite(v) for v in (noise, scale, correlation)) or noise < 0 or scale <= 0 or abs(correlation) > 1:
        raise ValueError('噪声须非负、尺度须为正、相关系数须在 [-1,1] 内，且均有限')
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n_samples, 8, generator=generator)
    shared = features[:, 0] + .5 * torch.sin(features[:, 1])
    types = ['binary', 'binary', 'regression'] if mode == 'mixed' else [mode] * 3
    labels = []
    for i, kind in enumerate(types):
        # 前两列构成共享信号，各任务从第三列起各取一列私有信号。
        # correlation 控制混合权重，加入噪声和采样后标签相关性会发生变化。
        signal = correlation * shared + math.sqrt(1 - correlation ** 2) * features[:, i + 2]
        signal = signal + noise * (i + 1) * torch.randn(n_samples, generator=generator)
        if kind == 'binary':
            target = torch.bernoulli(signal.sigmoid(), generator=generator)
        else:
            # 只放大第三个任务的回归目标，用于观察损失尺度对联合训练的影响。
            target = signal * (scale if i == 2 else 1.)
        labels.append(target)
    targets = torch.stack(labels, dim=1)
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError('模拟特征或标签溢出，请减小噪声和缩放系数')
    rows = [TaskSample(sample_id=i, features=x.tolist(), targets=y.tolist())
            for i, (x, y) in enumerate(zip(features, targets))]
    order = torch.randperm(n_samples, generator=generator).tolist()
    rows = [rows[i] for i in order]
    first, second = int(n_samples * .8), int(n_samples * .9)
    return save_samples(output_dir, 'multitask',
                        {Split.TRAIN: rows[:first], Split.VALIDATION: rows[first:second], Split.TEST: rows[second:]},
                        dict(task_types=types, input_dim=features.shape[1], mode=mode, seed=seed,
                             noise=noise, scale=scale, correlation=correlation),
                        input_config=dict(task_types=types))


def main() -> None:
    """解析命令行选项，准备多任务模拟数据。"""
    parser = parser_for('准备多任务模拟数据')
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--mode', choices=['binary', 'regression', 'mixed'], default='mixed',
                        help='标签类型组合，混合模式为两个二分类和一个回归任务')
    parser.add_argument('--n-samples', type=int, default=1000, help='生成的样本总数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--noise', type=float, default=.3, help='任务噪声强度')
    parser.add_argument('--scale', type=float, default=5., help='第三个回归目标的放大倍数')
    parser.add_argument('--correlation', type=float, default=.5, help='共享信号混合权重')
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
