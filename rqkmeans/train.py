"""仅用训练集拟合中心、平衡偏置和标准化参数。"""
import time
from pathlib import Path
from typing import Optional

import torch
from typing_extensions import Unpack

from common.cli import RQ_KMEANS, add_sample_files, parser_for, training_options
from common.items.dataset import load_prepared_items
from common.items.preprocessing import fit_standardizer, standardize
from common.runtime import reserve_output_dir, write_json
from common.samples import Split
from common.schema import FilePath, JsonRow, SplitFiles

from .evaluate import evaluate
from .model import BalancedRQKMeans, ClusteringOptions


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    threads: int = 1,
    split_files: Optional[SplitFiles] = None,
    **model_config: Unpack[ClusteringOptions],
) -> JsonRow:
    """仅用训练商品拟合标准化参数、聚类中心和偏置，保存模型与求解历史。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param threads: 可选，CPU 计算使用的线程数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param model_config: 覆盖量化器默认值的关键字参数，包括码本规模、迭代上限与收敛阈值。
    :return: 各切分量化指标、耗时及运行配置。
    """
    if threads <= 0:
        raise ValueError('线程数必须为正数')
    torch.set_num_threads(threads)
    model = BalancedRQKMeans(**model_config)
    parts, manifest = load_prepared_items(data_dir, split_files=split_files)
    mean, std = fit_standardizer(parts[Split.TRAIN]['embeddings'])
    normalized = {name: standardize(part['embeddings'], mean, std) for name, part in parts.items()}
    start = time.perf_counter()
    output_dir = Path(output_dir)
    with reserve_output_dir(output_dir):
        model.fit(normalized[Split.TRAIN])
        summary = evaluate(model, normalized)
        summary['elapsed_seconds'] = time.perf_counter() - start
        summary['environment'] = dict(torch=str(torch.__version__), device='cpu', threads=threads)
        torch.save(dict(version=1, algorithm='balanced_rqkmeans', model_config=model.config,
                        centers=model.centers, biases=model.biases, mean=mean, std=std, data_manifest=manifest), output_dir / 'model.pt')
        write_json(output_dir / 'history.json', model.history)
        write_json(output_dir / 'summary.json', summary)
    return summary


def main() -> None:
    """解析命令行选项，训练独立的平衡残差 K-Means（CPU）。"""
    parser = parser_for('训练独立的平衡残差 K-Means（CPU）')
    parser.add_argument('--output-dir', default=RQ_KMEANS / 'model', help='空的输出目录')
    add_sample_files(parser, RQ_KMEANS)
    for name, default, description in [
        ('num-codebooks', 3, '残差层数'),
        ('codebook-size', 64, '每层码字数'), ('iterations', 30, '每层中心更新上限'),
        ('sinkhorn-iterations', 1000, '每次平衡求解迭代上限'), ('seed', 42, '随机种子'),
        ('threads', 1, 'CPU 线程数')]:
        parser.add_argument('--' + name, type=int, default=default, help=description)
    parser.add_argument('--epsilon', type=float, default=.1, help='平均平方距离对应的正则温度')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='边际相对误差容差')
    parser.add_argument('--center-tolerance', type=float, default=1e-5, help='中心均方根变化容差')
    result = train(**training_options(parser.parse_args()))
    print(f"训练完成，验证重构 MSE {result[Split.VALIDATION]['reconstruction_mse']:.6f}")


if __name__ == '__main__':
    main()
