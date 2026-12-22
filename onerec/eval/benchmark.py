"""独立对照实验入口。读取准备好的 TIGER 单商品训练目标。"""
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

from common.json_io import read_lines
from common.runtime import load_checkpoint, reserve_output_dir, write_json
from semantic_ids.catalog import Catalog
from common.training import training_loader
from common.validation import integer
from generation.transformer import TransformerConfig
from onerec.data.dataset import batches, load_sessions
from tiger.data.schema import TargetExample
from onerec.data.schema import SessionExample, TIGER_FILE
from tiger.data.dataset import SequenceDataset, collate_examples
from tiger.epoch import train_epoch
from tiger.generation import Generator
from tiger.model import GenerativeRecommender

from onerec.training.cli import (
    ALIGNED,
    DATA,
    DENSE,
    MOE,
    add_beam_width,
    add_items,
    add_session_inputs,
    add_test_input,
    training_parser,
)
from .evaluate import EvaluationData, evaluate, load_evaluation_data
from onerec.training.checkpoint import restore
from onerec.training.supervised import setup_training
from .metrics import metrics


def tiger_baseline(args: Namespace, data: EvaluationData, config: TransformerConfig) -> dict[str, float]:
    """将列表目标展开为单商品目标，训练并保存可与 OneRec 比较的 TIGER 基线。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :param data: 已加载的会话数据和与之绑定的商品目录。
    :param config: 用作基线的词表和 Transformer 维度，忽略列表及专家配置。
    :return: 最优基线模型在测试会话上的列表指标。
    """
    size = len(data.rows[0]['target'])
    dataset = SequenceDataset(cast(list[TargetExample], read_lines(args.train_file)))
    loader = training_loader(dataset, args.batch_size, args.seed, collate_examples)
    # 显式选取共用参数，避免把列表长度或专家路由配置传给单商品模型。
    model = GenerativeRecommender(
        vocab_size=config['vocab_size'],
        sid_length=config['sid_length'],
        max_history=config['max_history'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout'],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = Generator(model, data.catalog)

    def score(rows: Sequence[SessionExample]) -> dict[str, float]:
        """对每条历史独立生成多个商品，按会话列表口径返回指标。

        :param rows: 本次处理的会话样本，历史均截断在曝光之前。
        """
        predictions: list[list[int]] = []
        for group in batches(rows, args.batch_size):
            results = generator.recommend([r['history'] for r in group], size, args.beam_width)
            predictions.extend([v['item_id'] for v in choices] for choices in results)
        return metrics(rows, predictions, data.features, size)

    valid = load_sessions(args.validation_file)
    best = -1.
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, loader, optimizer, 'cpu', epoch)
        validation = score(valid)
        if validation['ndcg'] > best:
            best = validation['ndcg']
            torch.save(dict(version=1, model_state=model.state_dict(), model_config=model.config, epoch=epoch,
                            catalog_fingerprint=data.catalog.fingerprint),
                       args.output_dir / 'tiger.pt')
    model.load_state_dict(load_checkpoint(args.output_dir / 'tiger.pt')['model_state'])
    return score(data.rows)


def main() -> None:
    """解析命令行选项，用相同请求比较单商品与列表生成。"""
    parser = training_parser('用相同请求比较单商品与列表生成',
                             output_help='保存 TIGER 基线权重和比较报告的目录')
    add_test_input(parser)
    add_items(parser)
    add_beam_width(parser)
    add_session_inputs(parser)
    parser.set_defaults(train_file=DATA / TIGER_FILE)
    parser.add_argument('--dense', type=Path, default=DENSE, help='Dense 基线权重')
    parser.add_argument('--moe', type=Path, default=MOE, help='MoE 模型权重')
    parser.add_argument('--alignment', type=Path, default=ALIGNED, help='偏好对齐后的生成模型权重')
    parser.add_argument('--v2', type=Path, help='可选的 V2 监督模型权重')
    parser.add_argument('--gbpo', type=Path, help='可选的 V2 对齐权重')
    parser.add_argument('--ablation', type=Path, nargs='+', help='额外消融权重，使用各自的父目录名作报告键')
    args = parser.parse_args()
    variants = [name for name in ('dense', 'moe', 'alignment', 'v2', 'gbpo') if getattr(args, name)]
    setup_training(args)
    data = load_evaluation_data(Catalog.load(args.catalog), args.test_file, args.items)
    integer(args.beam_width, '对照搜索宽度', len(data.rows[0]['target']))
    with reserve_output_dir(args.output_dir):
        models = {name: restore(getattr(args, name), data.catalog) for name in variants}
        for path in args.ablation or []:
            name = path.parent.name
            if name in models or name == 'tiger':
                raise ValueError('消融实验目录名不能与其他模型重复')
            models[name] = restore(path, data.catalog)
        if len({model.config['max_history'] for model in models.values()}) != 1:
            raise ValueError('对照模型的最大历史长度须一致')
        torch.manual_seed(args.seed)
        report: dict[str, object] = dict(tiger=tiger_baseline(args, data, models['dense'].config))
        for name, model in models.items():
            report[name] = evaluate(model, data, args.beam_width, args.batch_size)
        write_json(args.output_dir / 'comparison.json', report)


if __name__ == '__main__':
    main()
