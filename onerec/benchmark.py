"""独立对照实验入口。仅在这里适配 TIGER 的单商品训练目标。"""
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path

import torch

from common.runtime import load_checkpoint, reserve_output_dir, write_json
from common.samples import Split
from common.training import training_loader
from common.validation import integer
from generation.transformer import TransformerConfig
from onerec.data.dataset import SessionData
from onerec.data.schema import SessionExample
from tiger.data.dataset import SequenceDataset, collate_examples
from tiger.epoch import train_epoch
from tiger.generation import Generator
from tiger.model import GenerativeRecommender

from .cli import (
    ALIGNED,
    DENSE,
    MOE,
    add_beam_width,
    add_items,
    add_min_reward,
    add_test_input,
    training_parser,
)
from .evaluate import evaluate
from .experiment import batches, restore, setup
from .metrics import metrics


def tiger_baseline(args: Namespace, data: SessionData, config: TransformerConfig) -> dict[str, float]:
    """将列表目标展开为单商品目标，训练并保存可与 OneRec 比较的 TIGER 基线。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :param data: 已加载的会话数据和与之绑定的商品目录。
    :param config: 用作基线的词表和 Transformer 维度，忽略列表及专家配置。
    :return: 最优基线模型在测试会话上的列表指标。
    """
    # 每条合格会话展开为同一请求历史下的多个单商品监督目标。
    rows = data.supervised(config['max_history'], args.min_reward)
    examples = [(row['history'], item) for row in rows for item in row['target']]
    dataset = SequenceDataset(examples, data.catalog, config['max_history'])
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
            results = generator.recommend([r['history'] for r in group], data.size, args.beam_width)
            predictions.extend([v['item_id'] for v in choices] for choices in results)
        return metrics(rows, predictions, data.features, data.size)

    best = -1.
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, loader, optimizer, 'cpu', epoch)
        validation = score(data.examples(Split.VALIDATION, config['max_history']))
        if validation['ndcg'] > best:
            best = validation['ndcg']
            torch.save(dict(version=1, model_state=model.state_dict(), model_config=model.config, epoch=epoch,
                            catalog_fingerprint=data.catalog.fingerprint, data_id=data.identity),
                       args.output_dir / 'tiger.pt')
    model.load_state_dict(load_checkpoint(args.output_dir / 'tiger.pt')['model_state'])
    return score(data.examples(Split.TEST, config['max_history']))


def main() -> None:
    """解析命令行选项，用相同请求比较单商品与列表生成。"""
    parser = training_parser('用相同请求比较单商品与列表生成',
                             output_help='保存 TIGER 基线权重和比较报告的目录')
    add_test_input(parser)
    add_items(parser)
    add_beam_width(parser)
    add_min_reward(parser)
    parser.add_argument('--dense', type=Path, default=DENSE, help='Dense 基线权重')
    parser.add_argument('--moe', type=Path, default=MOE, help='MoE 模型权重')
    parser.add_argument('--alignment', type=Path, default=ALIGNED, help='偏好对齐后的生成模型权重')
    parser.add_argument('--v2', type=Path, help='可选的 V2 监督模型权重')
    parser.add_argument('--gbpo', type=Path, help='可选的 V2 对齐权重')
    parser.add_argument('--ablation', type=Path, nargs='+', help='额外消融权重，使用各自的父目录名作报告键')
    args = parser.parse_args()
    variants = [name for name in ('dense', 'moe', 'alignment', 'v2', 'gbpo') if getattr(args, name)]
    data = setup(args, test_file=args.test_file, items_file=args.items)
    integer(args.beam_width, '对照搜索宽度', data.size)
    with reserve_output_dir(args.output_dir):
        models = {name: restore(getattr(args, name), data.catalog, data=data) for name in variants}
        for path in args.ablation or []:
            name = path.parent.name
            if name in models or name == 'tiger':
                raise ValueError('消融实验目录名不能与其他模型重复')
            models[name] = restore(path, data.catalog, data=data)
        if len({model.config['max_history'] for model in models.values()}) != 1:
            raise ValueError('对照模型的最大历史长度须一致')
        torch.manual_seed(args.seed)
        report: dict[str, object] = dict(tiger=tiger_baseline(args, data, models['dense'].config))
        for name, model in models.items():
            report[name] = evaluate(model, data, args.beam_width, args.batch_size)
        write_json(args.output_dir / 'comparison.json', report)


if __name__ == '__main__':
    main()
