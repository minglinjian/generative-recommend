"""读取固定 SID 样本，训练、验证选模并评估测试集。"""

import math
import platform
import time
from pathlib import Path
from typing import Optional

import torch

from common.cli import TIGER, add_sample_files, parser_for, training_options
from common.runtime import reserve_output_dir, resolve_device
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options
from common.validation import integer
from tiger.metrics import ranking_metrics

from .data.dataset import SequenceDataset, collate_examples, load_data
from .epoch import train_epoch
from .evaluate import evaluate_model
from .export import load_recommender
from .generation import Generator
from .model import GenerativeRecommender


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    *,
    epochs: int = 10,
    seed: int = 42,
    device: str = 'cpu',
    batch_size: int = 64,
    eval_batch_size: int = 32,
    learning_rate: float = 1e-3,
    beam_width: int = 20,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 512,
    dropout: float = 0.1,
    threads: int = 1,
    max_history: int = 20,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
    catalog_file: Optional[FilePath] = None,
) -> dict[str, object]:
    """在固定时间切分上训练下一商品生成模型，按验证 NDCG@10 保存最优权重。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param device: 可选，执行张量计算的设备。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param eval_batch_size: 可选，评估时每批同时解码的历史序列数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param beam_width: 可选，验证和测试时保留的路径数，须支持前十个推荐结果。
    :param d_model: 可选，每个位置的隐藏向量维度。
    :param nhead: 可选，多头注意力的头数，须整除隐藏维度。
    :param num_layers: 可选，堆叠的网络层数。
    :param dim_feedforward: 可选，Transformer 前馈网络的中间层宽度。
    :param dropout: 可选，训练时随机丢弃激活值的概率。
    :param threads: 可选，CPU 计算使用的线程数。
    :param max_history: 可选，每个请求最多保留的最近历史商品数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :param catalog_file: 可选，与样本匹配的商品语义目录文件。
    :return: 最优轮次、验证与测试指标、模型配置和运行统计。
    """
    output_dir = Path(output_dir)
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    integer(eval_batch_size, '评估批量', 1)
    if type(beam_width) is not int or beam_width < 10:
        raise ValueError('评估 beam_width 必须至少为 10')
    if seed >= 2**32:
        raise ValueError('种子须小于 2^32')
    selected_device = resolve_device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    start = time.perf_counter()
    # 尽早占用目录，防止两个任务同时完成昂贵准备后混写产物。
    with reserve_output_dir(output_dir):
        splits, catalog, manifest = load_data(
            data_dir, max_history, split_files=split_files, sequences_file=sequences_file, catalog_file=catalog_file)
        training, validation, testing = (splits[s] for s in Split.ALL)
        baseline = manifest['metadata']['baseline']
        dataset = SequenceDataset(training, catalog, max_history)
        loader = training_loader(dataset, batch_size, seed, collate_fn=collate_examples)
        model = GenerativeRecommender(catalog.vocabulary.size, len(catalog.sizes), max_history,
                                      d_model, nhead, num_layers, dim_feedforward, dropout).to(selected_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        generator = Generator(model, catalog)
        config = dict(max_history=max_history, epochs=epochs, seed=seed, device=device, threads=threads,
                      batch_size=batch_size, eval_batch_size=eval_batch_size,
                      learning_rate=learning_rate, beam_width=beam_width,
                      data_dir=str(data_dir))
        catalog.save(output_dir / 'catalog.json')
        output = TrainingOutput(
            output_dir, version=1, catalog_fingerprint=catalog.fingerprint,
            model_config=model.config, training_config=config, data_manifest=manifest,
        )
        best_score = -math.inf
        for epoch in range(1, epochs + 1):
            token_loss = train_epoch(model, loader, optimizer, selected_device, epoch)
            # 验证时从历史生成完整商品，按推荐排名选模，避免仅凭单步预测损失判断效果。
            metrics = evaluate_model(generator, validation, eval_batch_size, beam_width)
            output.log_epoch(epoch=epoch, train_token_loss=token_loss, validation=metrics)
            if metrics['ndcg@10'] > best_score:
                best_score = metrics['ndcg@10']
                output.save_best(model, epoch=epoch, validation=metrics)
            print(f"轮次 {epoch}/{epochs} | token 损失 {token_loss:.4f} | "
                  f"验证 NDCG@10 {metrics['ndcg@10']:.4f}", flush=True)
        best_generator, state = load_recommender(output.best_path, output_dir / 'catalog.json', device)
        result = dict(best_epoch=state['epoch'], validation=state[Split.VALIDATION],
                      test=evaluate_model(best_generator, testing, eval_batch_size, beam_width),
                      popularity_validation=ranking_metrics([baseline] * len(validation),
                                                            [target for _, target in validation], catalog.item_ids),
                      popularity_test=ranking_metrics([baseline] * len(testing),
                                                      [target for _, target in testing], catalog.item_ids),
                      num_items=len(catalog.item_ids), num_users=manifest['metadata']['num_users'], num_train=len(training),
                      catalog_fingerprint=catalog.fingerprint, model_config=model.config, training_config=config,
                      elapsed_seconds=time.perf_counter() - start,
                      environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                       device=device, threads=threads))
        output.write_summary(result)
    return result


def main() -> None:
    """解析命令行选项，训练 TIGER 风格的小型自回归推荐模型。"""
    parser = parser_for('训练 TIGER 风格的小型自回归推荐模型')
    add_sample_files(parser, TIGER, sequences=True)
    parser.add_argument('--catalog', dest='catalog_file', type=Path, default=TIGER / 'data/catalog.json',
                        help='准备样本时绑定的商品语义 ID 映射')
    parser.add_argument('--output-dir', default=TIGER / 'model', help='空的输出目录')
    parser.add_argument('--device', default='cpu', help='cpu、cuda 或 mps')
    integers = [('max-history', 20, '最大历史 Item 数'), ('epochs', 10, '轮数'), ('seed', 42, '随机种子'),
                ('batch-size', 64, '训练批量大小'), ('eval-batch-size', 32, '评估批量大小'),
                ('beam-width', 20, '搜索宽度，至少为 10'),
                ('d-model', 128, '隐藏维度'), ('nhead', 4, '注意力头数'), ('num-layers', 2, '每侧层数'),
                ('dim-feedforward', 512, '前馈维度'), ('threads', 1, 'CPU 线程数')]
    for name, default, help_text in integers:
        parser.add_argument('--' + name, type=int, default=default, help=help_text)
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='AdamW 学习率')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout 概率')
    args = parser.parse_args()
    result = train(**training_options(args))
    print(f"训练完成，最优轮次 {result['best_epoch']}，用时 {result['elapsed_seconds']:.2f} 秒")


if __name__ == '__main__':
    main()
