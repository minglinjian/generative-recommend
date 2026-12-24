"""每轮重新生成曝光，按视频反馈进行 GBPO 对齐。"""
import math
from argparse import Namespace

import torch

from semantic_ids.catalog import Catalog

from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.validation import integer
from common.training import setup_training

from onerec.data.dataset import batches, load_sessions
from onerec.modules.generation import Generator
from onerec.training.checkpoint import POLICY, output_for, restore
from onerec.training.cli import add_session_inputs, training_parser
from onerec.training.config import MAX_GRAD_NORM
from onerec.training.metrics import validate

from ..model import OneRecV2
from onerec.reward.simulator import Simulator
from onerec.training.losses import gbpo
from .rollout import add_exposure_options, rollout


def train(args: Namespace) -> None:
    setup_training(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    catalog = Catalog.load(args.catalog)
    integer(args.updates, '每批更新次数', 1)
    model = restore(args.checkpoint, catalog)
    if not isinstance(model, OneRecV2):
        raise ValueError('GBPO 实验需要 V2 监督模型')
    simulator = Simulator(args.simulation_dir, args.seed, args.dislike_rate)
    generator = Generator(model, catalog)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    valid = load_sessions(args.validation_file)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, catalog.fingerprint, model, POLICY)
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
                    if not torch.isfinite(loss):
                        raise RuntimeError('会话训练损失非有限')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                    optimizer.step()
                    model.balance_experts()
                    losses.append(float(loss.detach()))
            write_lines(args.output_dir / f'exposures-{epoch}.jsonl', records)
            validation = validate(model, batches(valid, args.batch_size))
            record = dict(epoch=epoch, positive=positive, negative=negative, updates=len(losses),
                          loss=sum(losses) / len(losses) if losses else None, validation=validation)
            output.log_epoch(**record)
            if validation['token_ce'] < best:
                best = validation['token_ce']
                summary = record
                output.save_best(model, **record)
        output.write_summary(dict(**summary, **output.metadata))


def main() -> None:
    parser = training_parser('使用模拟曝光和 GBPO 对齐 OneRec V2', offline=False)
    add_session_inputs(parser)
    add_exposure_options(parser)
    parser.add_argument('--updates', type=int, default=2, help='每批曝光重复优化次数')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
