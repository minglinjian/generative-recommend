"""只用达到奖励阈值的会话监督训练，按验证集 Token 交叉熵选模。"""
import math
from argparse import Namespace
from collections.abc import Callable

import torch

from common.json_io import read_lines
from common.runtime import reserve_output_dir
from common.samples import INPUT_CONFIG
from common.training import setup_training, training_loader
from onerec.data.dataset import batches, input_fingerprint, load_encoded
from onerec.features.batching import training_batch
from onerec.modules.base import OneRecBase
from onerec.training.checkpoint import POLICY, output_for
from onerec.training.config import MAX_GRAD_NORM, shared_model_config
from onerec.training.losses import ntp_loss
from onerec.training.metrics import EpochTotals, validate


def train(args: Namespace, factory: Callable[..., OneRecBase]) -> None:
    """对达到奖励阈值的会话进行监督训练，按验证交叉熵保存最优模型和摘要。

    :param factory: 已绑定版本专用参数的模型构造函数。
    :param args: 训练与验证文件、模型结构、专家路由及优化参数。
    """
    setup_training(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    config_row, = read_lines(args.train_file.parent / INPUT_CONFIG)
    if not math.isfinite(args.balance_weight) or args.balance_weight < 0:
        raise ValueError('负载均衡权重须非负且有限')
    signature = input_fingerprint(config_row, config_row['catalog'])
    rows = load_encoded(args.train_file, signature)
    valid = load_encoded(args.validation_file, signature)
    loader = training_loader(rows, args.batch_size, args.seed, collate_fn=training_batch)

    config = dict(**shared_model_config(config_row, rows, args), experts=args.experts, top_k=args.top_k,
                  nhead=args.nhead, num_layers=args.num_layers, dropout=args.dropout,
                  dim_feedforward=args.dim_feedforward)
    model = factory(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    with reserve_output_dir(args.output_dir):
        output = output_for(args, config_row['catalog'], model, POLICY)
        best = math.inf
        for epoch in range(1, args.epochs + 1):
            model.train()
            totals = EpochTotals()
            for source, inputs, targets in loader:
                ce = ntp_loss(model.log_probability(source, inputs, targets), targets)
                balance, shares = model.routing()
                loss = ce + args.balance_weight * balance
                if not torch.isfinite(loss):
                    raise RuntimeError('会话训练损失非有限')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
                model.balance_experts()
                totals.add(len(targets), ce, balance, shares)

            validation = validate(model, batches(valid, args.batch_size))
            output.log_epoch(epoch=epoch, training=totals.mean(), validation=validation)
            if validation['token_ce'] < best:
                best = validation['token_ce']
                summary = dict(epoch=epoch, validation=validation, sessions=len(rows))
                output.save_best(model, **summary)
        output.write_summary(dict(**summary, **output.metadata))


if __name__ == '__main__':
    raise SystemExit('请用 python3 -m onerec.v1.train 或 python3 -m onerec.v2.train 进行监督训练')
