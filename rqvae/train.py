"""读取准备样本并训练 RQ-VAE，按验证重构误差保存最优权重。"""

import platform
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import TensorDataset

from common.cli import RQ_VAE, add_sample_files, parser_for, training_options
from common.items.dataset import load_prepared_items
from common.items.preprocessing import fit_standardizer, standardize
from common.runtime import reserve_output_dir, resolve_device
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options
from common.validation import integer

from .epoch import train_epoch
from .evaluate import evaluate
from .model import RQVAE


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    epochs: int = 100,
    seed: int = 42,
    device: str = 'cpu',
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    kmeans_iterations: int = 20,
    threads: int = 1,
    split_files: Optional[SplitFiles] = None,
) -> dict[str, object]:
    """使用训练商品拟合标准化参数和码本，按验证重构误差选择并保存最优模型。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param device: 可选，执行张量计算的设备。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param kmeans_iterations: 可选，初始化各层码本时运行的聚类轮数。
    :param threads: 可选，CPU 计算使用的线程数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 最优轮次、各切分的重构与量化损失、模型配置及运行统计。
    """
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    integer(kmeans_iterations, 'K-means 次数', 1)
    if seed >= 2**32:
        raise ValueError("随机种子必须位于 0 到 2^32-1")
    selected_device = resolve_device(device)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("输出目录非空，请使用新目录，避免覆盖已有实验")
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    parts, manifest = load_prepared_items(data_dir, split_files=split_files)
    training_raw = parts[Split.TRAIN]['embeddings']
    model = RQVAE(input_dim=training_raw.shape[1]).to(selected_device)
    codebook_size = model.config['codebook_size']
    if len(training_raw) < codebook_size:
        raise ValueError(f'训练样本数不能少于 {codebook_size} 个码字')
    mean, std = fit_standardizer(training_raw)
    normalized = {name: standardize(part['embeddings'], mean, std) for name, part in parts.items()}
    training, validation, testing = (normalized[name] for name in Split.ALL)
    with torch.no_grad():
        # 码本量化的是编码器输出。分批编码训练集，再在 CPU 上用全部潜向量初始化中心。
        latents = torch.cat([
            model.encoder(batch.to(selected_device)).cpu()
            for batch in training.split(batch_size)
        ])
        model.quantizer.initialize_codebooks(latents, iterations=kmeans_iterations, seed=seed)
    initial_validation = evaluate(model, validation, batch_size)
    # 标准化后的训练集均值为零，因此全零重构对应原始空间的训练均值基线。
    baseline_mse = float(validation.square().mean())
    loader = training_loader(TensorDataset(training), batch_size, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    config = dict(epochs=epochs, seed=seed, device=device, data_dir=str(data_dir),
                  batch_size=batch_size, learning_rate=learning_rate,
                  kmeans_iterations=kmeans_iterations, threads=threads, commitment_weight=0.25)
    with reserve_output_dir(output_dir):
        output = TrainingOutput(
            output_dir, model_config=model.config, training_config=config,
            mean=mean, std=std, data_manifest=manifest,
        )
        best_mse = float('inf')
        for epoch in range(1, epochs + 1):
            train_epoch(model, loader, optimizer, selected_device, epoch)
            # 训练集与验证集均使用本轮固定权重统计，避免混合不同批次的模型状态。
            training_metrics = evaluate(model, training, batch_size)
            validation_metrics = evaluate(model, validation, batch_size)
            output.log_epoch(epoch=epoch, train=training_metrics, validation=validation_metrics)
            # 选模只比较重构误差，码本和承诺损失仅用于训练。
            if validation_metrics['reconstruction'] < best_mse:
                best_mse = validation_metrics['reconstruction']
                output.save_best(model, epoch=epoch, validation=validation_metrics)
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f"轮次 {epoch:3d}/{epochs} | 训练重构 {training_metrics['reconstruction']:.6f} | "
                      f"验证重构 {validation_metrics['reconstruction']:.6f}", flush=True)
        from .export import load_model

        best_model, checkpoint = load_model(output.best_path, device)
        summary = dict(
            num_train=len(training), num_validation=len(validation), num_test=len(testing), best_epoch=checkpoint['epoch'],
            test=evaluate(best_model, testing, batch_size),
            initial_validation=initial_validation, mean_baseline_validation_mse=baseline_mse,
            best_validation=evaluate(best_model, validation, batch_size),
            best_train=evaluate(best_model, training, batch_size),
            elapsed_seconds=time.perf_counter() - start,
            environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                             numpy=np.__version__, device=device, threads=threads),
            training_config=config,
        )
        output.write_summary(summary)
        return summary


def main() -> None:
    """解析命令行选项，训练小型 Item RQ-VAE。"""
    parser = parser_for('训练小型 Item RQ-VAE')
    parser.add_argument('--output-dir', default=RQ_VAE / 'model', help='实验输出目录，必须为空或不存在')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--device', default='cpu', help='cpu、cuda 或 mps')
    add_sample_files(parser, RQ_VAE)
    parser.add_argument('--batch-size', type=int, default=256, help='批量大小')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='学习率')
    parser.add_argument('--kmeans-iterations', type=int, default=20, help='初始化迭代次数')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数，小矩阵默认单线程')
    args = parser.parse_args()
    result = train(**training_options(args))
    print(f"训练完成，最优轮次 {result['best_epoch']}，用时 {result['elapsed_seconds']:.2f} 秒")


if __name__ == '__main__':
    main()
