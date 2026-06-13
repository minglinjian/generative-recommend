"""使用固定模型评估独立的时间留出集。"""
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from common.cli import TIGER, add_sample_files, evaluation_files, parser_for
from common.samples import Split
from tiger.data.schema import HistoryTarget
from tiger.generation import Generator
from tiger.metrics import ranking_metrics

from .data.dataset import load_data
from .export import load_recommender


def evaluate_model(
    generator: Generator,
    examples: Sequence[HistoryTarget],
    batch_size: int = 32,
    beam_width: int = 20,
) -> dict[str, float]:
    """为每条历史生成前十个候选并与唯一留出商品对照。

    :param generator: 已绑定模型和商品目录的单商品生成器。
    :param examples: 按历史和下一件目标商品配对的样本序列。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param beam_width: 可选，每步保留的路径数，评估前十个商品时至少为 10。
    :return: 各截断位置的召回率和 NDCG，以及合法率、平均返回数和覆盖率。
    """
    if batch_size <= 0 or not examples:
        raise ValueError('评估批量大小必须为正数，样本不能为空')
    predictions: list[list[int]] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        rows = generator.recommend([history for history, _ in batch], top_k=10, beam_width=beam_width)
        predictions.extend([row['item_id'] for row in candidates] for candidates in rows)
    return ranking_metrics(predictions, [target for _, target in examples], generator.catalog.item_ids)


def main() -> None:
    """解析命令行选项，评估固定推荐模型和训练集热门基线。"""
    parser = parser_for('评估固定推荐模型和训练集热门基线')
    parser.add_argument('--checkpoint', type=Path, default=TIGER / 'model/best.pt', help='推荐模型 best.pt')
    parser.add_argument('--catalog', type=Path, default=TIGER / 'model/catalog.json',
                        help='对应的 catalog.json')
    add_sample_files(parser, TIGER, sequences=True, splits=(Split.VALIDATION, Split.TEST))
    parser.add_argument('--split', choices=[Split.VALIDATION, Split.TEST], default=Split.TEST,
                        help='选择计算指标的切分')
    parser.add_argument('--batch-size', type=int, default=32, help='评估批量大小')
    parser.add_argument('--beam-width', type=int, help='至少为 10；省略则沿用 checkpoint 配置')
    parser.add_argument('--device', default='cpu', help='cpu、cuda 或 mps')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数')
    args = parser.parse_args()
    if args.threads <= 0:
        raise ValueError('线程数必须为正数')
    torch.set_num_threads(args.threads)
    generator, state = load_recommender(args.checkpoint, args.catalog, args.device)
    beam_width = args.beam_width if args.beam_width is not None else state['training_config']['beam_width']
    splits, catalog, manifest = load_data(
        args.sequences_file.parent, state['model_config']['max_history'], catalog_file=args.catalog,
        split_files=evaluation_files(args),
        sequences_file=args.sequences_file)
    if catalog.fingerprint != generator.catalog.fingerprint:
        raise ValueError('评估商品目录与模型不一致')
    examples = splits[args.split]
    baseline = manifest['metadata']['baseline']
    result = dict(beam_width=beam_width,
                  model=evaluate_model(generator, examples, args.batch_size, beam_width),
                  popularity=ranking_metrics([baseline] * len(examples),
                                             [target for _, target in examples], generator.catalog.item_ids))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
