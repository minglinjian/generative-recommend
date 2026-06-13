"""CPU 全量 softmax 训练，以验证损失选模。"""
import math
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from typing_extensions import Unpack

from common.cli import RETRIEVAL, add_sample_files, parser_for, training_options
from common.json_io import fingerprint
from common.runtime import reserve_output_dir
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, validate_training_options
from hstu.data import RETRIEVAL_TASK

from .data.dataset import collate, load_data
from .epoch import train_epoch
from .evaluate import evaluate
from .model import HSTURetriever, RetrievalOptions


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = .001,
    seed: int = 42,
    max_history: int = 20,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
    **model_config: Unpack[RetrievalOptions],
) -> dict[str, object]:
    """用点击商品做全库分类，按验证交叉熵选模，重载最佳权重后评估测试集。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param max_history: 可选，最多保留的最近历史事件数，不含当前候选。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :param model_config: 召回编码器的维度、头数、层数、丢弃概率和温度。
    :return: 最优轮次、逐轮训练与验证记录、测试指标及各切分样本数。
    """
    validate_training_options(epochs, batch_size, learning_rate, seed, threads=1)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rows, index, manifest = load_data(
        data_dir, max_history, split_files=split_files, sequences_file=sequences_file)
    model = HSTURetriever(len(index.item_ids), max_history=max_history, **model_config)
    if any(not r for r in rows.values()):
        raise ValueError('各切分均须包含点击')
    loaders = {s: DataLoader(r, batch_size=batch_size, shuffle=s == Split.TRAIN, collate_fn=collate)
               for s, r in rows.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir = Path(output_dir)
    config = dict(max_history=max_history, seed=seed, batch_size=batch_size,
                  epochs=epochs, learning_rate=learning_rate)
    output = TrainingOutput(
        output_dir, version=1, model_type=RETRIEVAL_TASK, model_config=model.config,
        item_ids=index.item_ids, item_fingerprint=index.fingerprint,
        data_fingerprint=fingerprint(manifest), data_meta=manifest['metadata']['event_meta'],
        data_manifest=manifest, training_config=config,
    )
    with reserve_output_dir(output_dir):
        best, history = math.inf, []
        for epoch in range(1, epochs + 1):
            training_loss = train_epoch(model, loaders[Split.TRAIN], optimizer)
            validation = evaluate(model, loaders[Split.VALIDATION])
            history.append(dict(epoch=epoch, training_loss=training_loss, validation=validation))
            if validation['cross_entropy'] < best:
                best = validation['cross_entropy']
                output.save_best(model, best_epoch=epoch)
            print(f'第 {epoch} 轮：验证交叉熵 {validation["cross_entropy"]:.6f}')
        from .export import load_model
        model, state = load_model(output.best_path)
        summary = dict(best_epoch=state['best_epoch'], history=history, test=evaluate(model, loaders[Split.TEST]),
                       sample_counts={s: len(r) for s, r in rows.items()})
        output.write_summary(summary)
    return summary


def main() -> None:
    """解析命令行选项，在 CPU 上训练下一次点击召回模型。"""
    parser = parser_for('CPU HSTU 下一次点击训练')
    add_sample_files(parser, RETRIEVAL, sequences=True)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--max-history', type=int, default=20, help='读取时保留的最大历史事件数')
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, help='每批处理的样本数')
    parser.add_argument('--learning-rate', type=float, default=.001, help='AdamW 学习率')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    train(**training_options(parser.parse_args()))


if __name__ == '__main__':
    main()
