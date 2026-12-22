"""CPU 多目标排序训练：成熟标签、验证选模。"""

import math
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import torch

from common.cli import RANKING, add_sample_files, parser_for, training_options
from common.runtime import reserve_output_dir
from common.samples import Split, training_files
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options
from hstu.data.events import ACTIONS
from hstu.ranking.metrics import validate_weights

from .data.dataset import collate_examples, load_data
from .epoch import train_epoch
from .evaluate import evaluate_model
from common.runtime import load_checkpoint
from .model import HSTURanker


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = .001,
    d_model: int = 32,
    nhead: int = 2,
    num_layers: int = 2,
    dropout: float = .1,
    weights: Sequence[float] = (1,) * len(ACTIONS),
    seed: int = 42,
    threads: int = 1,
    split_files: Optional[SplitFiles] = None,
) -> dict[str, object]:
    """运行完整 CPU 实验，返回与 summary.json 一致的汇总字典。

    data_dir 提供训练、验证候选样本与 config.txt；output_dir 必须为空，保存 best.pt、history.jsonl 和 summary.json。
    d_model/nhead/num_layers/dropout 控制模型；epochs/batch_size/learning_rate 控制训练。
    weights 是三目标的排序收益权重，用于验证选模和报告，不改变 BCE 的目标权重。
    流程为固定样本加载 → 候选张量 → 训练集基线 → 逐轮训练/验证。
    验证综合 NDCG@10 严格提升才保存，测试不参与选模；seed/threads 设置 PyTorch 全局随机种子及线程数。

    :param data_dir: 包含输入配置与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param d_model: 可选，每个位置的隐藏向量维度。
    :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
    :param num_layers: 可选，堆叠的网络层数。
    :param dropout: 可选，训练时随机丢弃激活值的概率。
    :param weights: 可选，按 ACTIONS 排列的任务权重，须非负且总和为正。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param threads: 可选，CPU 计算使用的线程数。
    :param split_files: 可选，只读取映射中列出的切分，仅使用训练和验证文件。
    :return: 本次实验的最优轮次、验证结果及运行配置。
    """
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    if seed >= 2**32:
        raise ValueError('种子须小于 2^32')
    weights = validate_weights(weights).tolist()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    started = time.perf_counter()
    output_dir = Path(output_dir)
    with reserve_output_dir(output_dir):
        datasets, index, inputs = load_data(
            data_dir, split_files=training_files(data_dir, split_files))
        training = datasets[Split.TRAIN]
        max_history = inputs['max_history']
        model = HSTURanker(len(index.item_ids), max_history, d_model, nhead, num_layers, dropout)
        baseline = inputs['baseline']
        config = dict(max_history=max_history, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, weights=weights,
                      seed=seed, threads=threads, device='cpu', data_dir=str(Path(data_dir).resolve()))
        loader = training_loader(training, batch_size, seed, collate_fn=collate_examples)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
        output = TrainingOutput(
            output_dir, version=1, model_type='hstu_multitask', model_config=model.config,
            item_ids=index.item_ids, item_fingerprint=index.fingerprint,
            training_config=config, baseline=baseline,
        )
        best_score, best_epoch = -math.inf, 0
        for epoch in range(1, epochs + 1):
            epoch_loss = train_epoch(model, loader, optimizer)
            # 只用验证集选择轮次；同分不覆盖，保留较早模型。
            validation = evaluate_model(model, datasets[Split.VALIDATION], index, baseline, weights, batch_size)
            score = validation['model']['combined']['ndcg@10']
            if score is None:
                raise ValueError('验证集没有三目标成熟且有正收益的请求，无法按综合 NDCG 选模')
            if score > best_score:
                best_score, best_epoch = score, epoch
                output.save_best(model, best_epoch=epoch, validation=validation)
            output.log_epoch(epoch=epoch, training_loss=epoch_loss, validation=validation)
            print(f'第 {epoch}/{epochs} 轮：三目标损失 {epoch_loss}，验证综合 NDCG@10={score:.6f}', flush=True)
        state = load_checkpoint(output.best_path)
        summary = dict(best_epoch=best_epoch, validation=state[Split.VALIDATION],
                       candidate_counts={s: len(rows) for s, rows in datasets.items()},
                       training_candidate_count=len(training),
                       model_config=model.config, training_config=config,
                       environment=dict(python=platform.python_version(), torch=str(torch.__version__), device='cpu'),
                       elapsed_seconds=time.perf_counter() - started)
        output.write_summary(summary)
    return summary


def main() -> None:
    """解析训练命令行参数并调用 train。"""
    parser = parser_for('CPU HSTU 点击/收藏/购买多目标排序训练')
    add_sample_files(parser, RANKING)
    parser.add_argument('--output-dir', required=True, help='新的实验输出目录')
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, help='候选样本批量')
    parser.add_argument('--learning-rate', type=float, default=.001, help='AdamW 学习率')
    parser.add_argument('--d-model', type=int, default=32, help='模型维度')
    parser.add_argument('--nhead', type=int, default=2, help='注意力头数')
    parser.add_argument('--num-layers', type=int, default=2, help='HSTU 层数')
    parser.add_argument('--dropout', type=float, default=.1, help='dropout 比例')
    parser.add_argument('--weights', type=float, nargs=len(ACTIONS), default=[1] * len(ACTIONS),
                        help='点击/收藏/购买排序权重')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数')
    args = training_options(parser.parse_args())
    result = train(**args)
    print(f"训练完成，最优轮次 {result['best_epoch']}，耗时 {result['elapsed_seconds']:.2f} 秒")


if __name__ == '__main__':
    main()
