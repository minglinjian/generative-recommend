"""只用达到奖励阈值的会话监督训练，按验证集 Token 交叉熵选模。"""
import math
from argparse import ArgumentParser, Namespace
from typing import Callable

import torch

from common.runtime import reserve_output_dir
from common.samples import Split
from common.training import training_loader

from .cli import add_min_reward, add_model_dimensions, training_parser
from .epoch import run_epoch
from .experiment import POLICY, batches, dimensions, output_for, setup
from .model import OneRecBase


def train(args: Namespace, factory: Callable[..., OneRecBase]) -> None:
    """对达到奖励阈值的会话进行监督训练，按验证交叉熵保存最优模型和摘要。

    :param factory: 已绑定版本专用参数的模型构造函数。
    :param args: 训练与验证文件、最低奖励、模型结构、专家路由及优化参数。
    """
    data = setup(args)
    if not math.isfinite(args.balance_weight) or args.balance_weight < 0:
        raise ValueError('负载均衡权重须非负且有限')
    rows = data.supervised(args.max_history, args.min_reward)
    valid = data.examples(Split.VALIDATION, args.max_history)
    loader = training_loader(rows, args.batch_size, args.seed, collate_fn=list)
    config = dict(**dimensions(data, args), experts=args.experts, top_k=args.top_k,
                  nhead=args.nhead, num_layers=args.num_layers, dropout=args.dropout,
                  dim_feedforward=args.dim_feedforward)
    model = factory(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, data, model, POLICY)
        best = math.inf
        for epoch in range(1, args.epochs + 1):
            training = run_epoch(model, data.catalog, loader, args.balance_weight, optimizer)
            validation = run_epoch(model, data.catalog, batches(valid, args.batch_size),
                                   args.balance_weight)
            output.log_epoch(epoch=epoch, training=training, validation=validation)
            if validation['token_ce'] < best:
                best = validation['token_ce']
                summary = dict(epoch=epoch, validation=validation, sessions=len(rows))
                output.save_best(model, **summary)
        output.write_summary(dict(**summary, **output.metadata))


def supervised_parser(description: str) -> ArgumentParser:
    parser = training_parser(description)
    add_model_dimensions(parser)
    add_min_reward(parser)
    parser.add_argument('--experts', type=int, default=0, help='专家数量，设为 0 时使用 Dense 网络')
    parser.add_argument('--top-k', type=int, default=1, help='MoE 每个位置激活的专家数')
    parser.add_argument('--nhead', type=int, default=2, help='多头注意力的头数')
    parser.add_argument('--num-layers', type=int, default=1, help='网络层数')
    parser.add_argument('--dim-feedforward', type=int, default=64, help='前馈网络中间层维度')
    parser.add_argument('--dropout', type=float, default=0.1, help='训练时随机丢弃的概率')
    return parser


if __name__ == '__main__':
    raise SystemExit('请用 python3 -m onerec.v1.train 或 python3 -m onerec.v2.train 进行监督训练')
