"""从全部训练曝光学习奖励，包括低质量会话。"""
import math
from argparse import Namespace
from typing import Sized, cast

import torch

from common.runtime import reserve_output_dir
from common.samples import Split
from common.training import training_loader

from onerec.cli import add_model_dimensions, training_parser
from onerec.data.dataset import encode_lists
from onerec.experiment import REWARD, dimensions, output_for, setup, update
from .evaluate import evaluate
from .model import RewardModel


def train(args: Namespace) -> None:
    """用全部训练曝光拟合会话奖励，按验证集平均绝对误差保存最优权重和训练记录。

    :param args: 训练与验证文件、模型维度、优化参数及权重输出目录。
    """
    data = setup(args)
    model = RewardModel(**dimensions(data, args))
    rows = data.examples(Split.TRAIN, args.max_history)
    valid = data.examples(Split.VALIDATION, args.max_history)
    loader = training_loader(rows, args.batch_size, args.seed, collate_fn=list)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, data, model, REWARD)
        best = math.inf
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.
            for rows in loader:
                estimates = model(*encode_lists(data.catalog, rows, args.max_history))
                loss = (estimates - torch.tensor([r['reward'] for r in rows])).square().mean()
                update(model, optimizer, loss)
                total += loss.item() * len(rows)
            validation = evaluate(model, data.catalog, valid, args.batch_size)
            output.log_epoch(epoch=epoch, mse=total / len(cast(Sized, loader.dataset)), validation=validation)
            if validation['mae'] < best:
                best = validation['mae']
                summary = dict(epoch=epoch, validation=validation)
                output.save_best(model, **summary)
        output.write_summary(dict(**summary, **output.metadata))


def main() -> None:
    """解析命令行选项，使用全部训练曝光学习会话奖励。"""
    parser = training_parser('使用全部训练曝光学习会话奖励')
    add_model_dimensions(parser)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
