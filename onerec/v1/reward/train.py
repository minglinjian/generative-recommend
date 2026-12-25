"""从全部训练曝光学习奖励，包括低质量会话。"""
import math
from argparse import Namespace

import torch

from common.json_io import read_lines
from common.runtime import reserve_output_dir
from common.samples import INPUT_CONFIG
from common.training import setup_training, training_loader

from onerec.data.dataset import input_fingerprint, load_encoded
from onerec.data.schema import REWARD_FILE
from onerec.features.batching import reward_batch
from onerec.training.checkpoint import REWARD, output_for
from onerec.training.cli import DATA, add_model_dimensions, training_parser
from onerec.training.config import MAX_GRAD_NORM, shared_model_config
from .evaluate import evaluate
from onerec.reward.model import RewardModel


def train(args: Namespace) -> None:
    """用全部训练曝光拟合会话奖励，按验证集平均绝对误差保存最优权重和训练记录。

    :param args: 训练与验证文件、模型维度、优化参数及权重输出目录。
    """
    setup_training(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    config_row, = read_lines(args.train_file.parent / INPUT_CONFIG)
    signature = input_fingerprint(config_row, config_row['catalog'])
    rows = load_encoded(args.train_file, signature)
    valid = load_encoded(args.validation_file, signature)
    model = RewardModel(**shared_model_config(config_row, rows, args))
    loader = training_loader(rows, args.batch_size, args.seed, collate_fn=reward_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, config_row['catalog'], model, REWARD)
        best = math.inf
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.
            for source, codes, rewards in loader:
                estimates = model(source, codes)
                loss = (estimates - rewards).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('会话训练损失非有限')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(rewards)
            validation = evaluate(model, valid, args.batch_size)
            output.log_epoch(epoch=epoch, mse=total / len(rows), validation=validation)
            if validation['mae'] < best:
                best = validation['mae']
                summary = dict(epoch=epoch, validation=validation)
                output.save_best(model, **summary)
        output.write_summary(dict(**summary, **output.metadata))


def main() -> None:
    """解析命令行选项，使用全部训练曝光学习会话奖励。"""
    parser = training_parser('使用全部训练曝光学习会话奖励')
    parser.set_defaults(train_file=DATA / REWARD_FILE)
    add_model_dimensions(parser)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
