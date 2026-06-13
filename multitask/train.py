"""统一训练流程与诊断，算法细节由策略模块负责。"""
import math
from pathlib import Path
from typing import Optional

import torch

from common.cli import MULTITASK, add_sample_files, parser_for, training_options
from common.runtime import load_checkpoint, reserve_output_dir
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options
from common.validation import integer

from .data.dataset import load_data
from .epoch import train_epoch
from .evaluate import evaluate_model
from .methods import METHODS, create_method
from .model import MultiTaskModel


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    method: str = 'equal',
    epochs: int = 10,
    batch_size: int = 64,
    hidden_dim: int = 16,
    learning_rate: float = .01,
    seed: int = 42,
    split_files: Optional[SplitFiles] = None,
) -> dict[str, object]:
    """读取固定切分，逐批应用策略，按验证损失选模后仅测试最佳权重。

    模型优化器由本函数推进；UWL/GradNorm 的内部优化器只更新策略参数。
    输出 best.pt、逐轮 history.jsonl 和 summary.json，并返回汇总报告。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param method: 可选，训练时采用的多任务优化策略名。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param hidden_dim: 可选，隐藏层宽度。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 本次实验的最优轮次、验证与测试结果及运行配置。
    """
    validate_training_options(epochs, batch_size, learning_rate, seed, threads=1)
    integer(hidden_dim, '隐藏维度', 1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    datasets, manifest = load_data(data_dir, split_files=split_files)
    types = manifest['metadata']['task_types']
    model_config = dict(input_dim=manifest['metadata']['input_dim'], task_count=len(types), hidden_dim=hidden_dim)
    model = MultiTaskModel(**model_config)
    strategy = create_method(method, types, learning_rate=learning_rate, seed=seed)
    # SGD 无动量、不加权重衰减，使实际更新方向与梯度诊断一致。
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    # 批次洗牌独立于模型和策略随机数，保证同种子下不同方法读取相同批次。
    loader = training_loader(datasets[Split.TRAIN], batch_size, seed)
    initial = evaluate_model(model, datasets[Split.TRAIN], types)
    reference = torch.tensor(initial['losses']).clamp_min(1e-12)
    output_dir = Path(output_dir)
    best_score, best_epoch = math.inf, 0
    config = dict(method=method, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed)
    output = TrainingOutput(
        output_dir, version=1, model_type='multitask', model_config=model_config,
        task_types=types, training_config=config, data_manifest=manifest,
    )
    with reserve_output_dir(output_dir):
        for epoch in range(1, epochs + 1):
            training = train_epoch(model, loader, optimizer, strategy, types, method)
            validation = evaluate_model(model, datasets[Split.VALIDATION], types)
            # 固定初始训练损失归一化，仅用于选模，不影响训练目标。
            score = float((torch.tensor(validation['losses']) / reference).mean())
            if not math.isfinite(score):
                raise ValueError('验证损失非有限，请降低学习率')
            output.log_epoch(epoch=epoch, **training, validation=validation, selection_score=score)
            if score < best_score:
                best_score, best_epoch = score, epoch
                output.save_best(model, strategy_state=strategy.state_dict(),
                                 best_epoch=epoch, validation=validation)
            print(f'第 {epoch}/{epochs} 轮，方法 {method}，验证归一化损失 {score:.4f}', flush=True)
        # 测试不参与选模，重载最佳轮次以避免误评估最后一轮的内存模型。
        state = load_checkpoint(output.best_path)
        model.load_state_dict(state['model_state'])
        summary = dict(method=method, best_epoch=best_epoch, validation=state[Split.VALIDATION],
                       test=evaluate_model(model, datasets[Split.TEST], types),
                       initial_training_losses=reference.tolist(), training_config=config,
                       data_manifest=manifest)
        output.write_summary(summary)
    return summary


def main() -> None:
    """解析命令行选项，训练多任务损失与梯度优化方法。"""
    parser = parser_for('训练多任务损失与梯度优化方法')
    add_sample_files(parser, MULTITASK)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--method', choices=list(METHODS), default='equal', help='多任务优化方法')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, help='每批处理的样本数')
    parser.add_argument('--hidden-dim', type=int, default=16, help='共享隐藏层维度')
    parser.add_argument('--learning-rate', type=float, default=.01, help='优化器学习率')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    train(**training_options(parser.parse_args()))


if __name__ == '__main__':
    main()
