"""CPU MTGR：成熟标签等权 BCE、验证选模。"""
import math
import platform
import time
from pathlib import Path
from typing import Optional

import torch

from common.cli import MTGR, add_sample_files, parser_for, training_options
from common.runtime import reserve_output_dir
from common.samples import Split, training_files
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options

from .data.dataset import collate_windows, load_data
from .epoch import train_epoch
from .evaluate import evaluate_model
from .model import MTGRRanker


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = .001,
    max_tokens: int = 512,
    d_model: int = 32,
    nhead: int = 2,
    num_layers: int = 2,
    dropout: float = .1,
    seed: int = 42,
    threads: int = 1,
    split_files: Optional[SplitFiles] = None,
) -> dict[str, object]:
    """以验证成熟标签平均 BCE 选模并保存权重。

    BCE 不要求每个请求有正收益，适合稀疏多目标；同时报告请求级 NDCG。
    一个 batch 的某任务无成熟标签时仅优化其他任务，全无监督则跳过。

    :param data_dir: 包含输入配置与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
    :param d_model: 可选，每个位置的隐藏向量维度。
    :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
    :param num_layers: 可选，堆叠的网络层数。
    :param dropout: 可选，训练时随机丢弃激活值的概率。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param threads: 可选，CPU 计算使用的线程数。
    :param split_files: 可选，只读取映射中列出的切分，仅使用训练和验证文件。
    :return: 本次实验的最优轮次、验证结果及运行配置。
    """
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    started = time.perf_counter()

    datasets, index, inputs = load_data(
        data_dir, max_tokens, split_files=training_files(data_dir, split_files))
    features = inputs['feature_state']
    baseline = inputs['baseline']
    max_history = inputs['max_history']
    model = MTGRRanker(len(index.item_ids), features, max_history, max_tokens, d_model, nhead, num_layers, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    loader = training_loader(datasets[Split.TRAIN], batch_size, seed, collate_fn=collate_windows)

    config = dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed, threads=threads,
                  device='cpu', selection='validation_masked_bce', data_dir=str(Path(data_dir).resolve()))
    output_dir = Path(output_dir)
    output = TrainingOutput(
        output_dir, version=1, model_type='mtgr', model_config=model.config,
        input_config=inputs,
        training_config=config, baseline=baseline,
    )
    best_loss, best_epoch = math.inf, 0
    with reserve_output_dir(output_dir):
        for epoch in range(1, epochs + 1):
            training = train_epoch(model, loader, optimizer)
            validation = evaluate_model(model, datasets[Split.VALIDATION], baseline, batch_size)
            if validation['loss'] < best_loss:
                best_loss, best_epoch = validation['loss'], epoch
                best_validation = validation
                output.save_best(model, best_epoch=epoch, validation=validation)
            output.log_epoch(epoch=epoch, **training, validation=validation)
            print(f"第 {epoch}/{epochs} 轮：验证 BCE={validation['loss']:.6f}", flush=True)

        result = dict(best_epoch=best_epoch, validation=best_validation,
                      training_config=config,
                      model_config=model.config,
                      window_counts={split: len(dataset) for split, dataset in datasets.items()},
                      parameter_count=sum(p.numel() for p in model.parameters()),
                      elapsed_seconds=time.perf_counter() - started,
                      environment=dict(python=platform.python_version(), torch=str(torch.__version__), device='cpu'))
        output.write_summary(result)
    return result


def main() -> None:
    """解析命令行选项，在 CPU 上训练 MTGR 多目标排序器。"""
    parser = parser_for('CPU MTGR 三目标精排训练')
    add_sample_files(parser, MTGR)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    for name, default, description in [('epochs', 5, '训练轮数'), ('batch-size', 8, '每批用户窗口数'),
                                      ('max-tokens', 512, '总 Token 上限，超限报错'),
                                      ('d-model', 32, '模型维度'), ('nhead', 2, '注意力头数'),
                                      ('num-layers', 2, '层数'), ('seed', 42, '随机种子'), ('threads', 1, 'CPU 线程数')]:
        parser.add_argument('--' + name, type=int, default=default, help=description)
    parser.add_argument('--learning-rate', type=float, default=.001, help='优化器学习率')
    parser.add_argument('--dropout', type=float, default=.1, help='训练时随机丢弃的概率')
    result = train(**training_options(parser.parse_args()))
    print(f"训练完成，最优轮次 {result['best_epoch']}")


if __name__ == '__main__':
    main()
