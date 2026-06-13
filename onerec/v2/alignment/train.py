"""每轮重新生成曝光，按视频反馈进行 GBPO 对齐。"""
import math
from argparse import Namespace

import torch

from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.samples import Split
from common.validation import integer
from onerec.cli import training_parser
from onerec.epoch import run_epoch
from onerec.experiment import POLICY, batches, output_for, restore, setup, update
from onerec.generation import Generator

from ..model import OneRecV2
from ..reward.simulator import Simulator
from .policy import gbpo
from .rollout import add_exposure_options, rollout


def train(args: Namespace) -> None:
    data = setup(args)
    integer(args.updates, '每批更新次数', 1)
    model = restore(args.checkpoint, data.catalog, data=data)
    if not isinstance(model, OneRecV2):
        raise ValueError('GBPO 实验需要 V2 监督模型')
    simulator = Simulator(data, args.sequences_file.parent, args.seed, args.dislike_rate)
    generator = Generator(model, data.catalog)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    limit = model.config['max_history']
    valid = data.examples(Split.VALIDATION, limit)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, data, model, POLICY)
        best = math.inf
        for epoch in range(1, args.epochs + 1):
            records = []
            losses = []
            positive = negative = 0
            for users in batches(simulator.users, args.batch_size):
                exposure, advantage, rows = rollout(generator, simulator, users)
                records.extend(rows)
                positive += int((advantage > 0).sum())
                negative += int((advantage < 0).sum())
                if not advantage.any():
                    continue
                # 保持 eval 关闭 dropout，但保留梯度，避免重算时引入策略以外的随机差异。
                for _ in range(args.updates):
                    loss = gbpo(exposure.probabilities(model), exposure.old, advantage)
                    update(model, optimizer, loss)
                    losses.append(float(loss.detach()))
            write_lines(args.output_dir / f'exposures-{epoch}.jsonl', records)
            validation = run_epoch(model, data.catalog, batches(valid, args.batch_size))
            record = dict(epoch=epoch, positive=positive, negative=negative, updates=len(losses),
                          loss=sum(losses) / len(losses) if losses else None, validation=validation)
            output.log_epoch(**record)
            if validation['token_ce'] < best:
                best = validation['token_ce']
                summary = record
                output.save_best(model, **record)
        output.write_summary(dict(**summary, **output.metadata))


def main() -> None:
    parser = training_parser('使用模拟曝光和 GBPO 对齐 OneRec V2')
    add_exposure_options(parser)
    parser.add_argument('--updates', type=int, default=2, help='每批曝光重复优化次数')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
