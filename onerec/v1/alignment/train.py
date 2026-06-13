"""每轮刷新参考策略和偏好对，联合优化真实曝光的 NTP 与候选列表的 DPO。"""
import math
from argparse import Namespace
from pathlib import Path

import torch

from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.samples import Split
from common.training import training_loader
from common.validation import integer

from onerec.cli import MOE, REWARD_MODEL, add_beam_width, add_min_reward, training_parser
from onerec.epoch import run_epoch
from onerec.experiment import POLICY, REWARD, batches, output_for, restore, setup
from ..model import OneRecV1
from .epoch import align_epoch
from .preferences import preferences


def train(args: Namespace) -> None:
    """每轮冻结参考策略并重新采样偏好对，按验证交叉熵保存最优模型和训练记录。

    :param args: 初始策略、奖励模型、采样轮数、偏好阈值及联合训练选项。
    """
    data = setup(args)
    integer(args.rounds, '迭代轮数', 1)
    integer(args.beam_width, '偏好搜索宽度', 2)
    if not 0 < args.beta < math.inf or not 0 <= args.min_margin < 1:
        raise ValueError('偏好强度须为有限正数，最小奖励差须位于 [0,1)')
    if not 0 < args.dpo_weight < math.inf:
        raise ValueError('DPO 权重须为有限正数')
    model = restore(args.checkpoint, data.catalog, data=data)
    reference = restore(args.checkpoint, data.catalog, data=data).requires_grad_(False)
    if not isinstance(model, OneRecV1) or not isinstance(reference, OneRecV1):
        raise ValueError('IPA 实验需要 V1 监督模型')
    reward = restore(args.reward, data.catalog, REWARD, data).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = max(model.config['max_history'], reward.config['max_history'])
    training = data.examples(Split.TRAIN, history)
    supervised = data.supervised(model.config['max_history'], args.min_reward)
    ntp_loader = training_loader(supervised, args.batch_size, args.seed, collate_fn=list)
    valid = data.examples(Split.VALIDATION, model.config['max_history'])
    with reserve_output_dir(args.output_dir):
        output = output_for(args, data, model, POLICY)
        best = math.inf
        for iteration in range(1, args.rounds + 1):
            # 复制上一轮结束时的参数，轮内所有 epoch 共用同一份冻结快照。
            reference.load_state_dict(model.state_dict())
            pairs = preferences(model, reward, data, training, args.beam_width,
                                args.batch_size, args.min_margin)
            write_lines(args.output_dir / f'pairs_{iteration}.txt', pairs)
            loader = training_loader(pairs, args.batch_size, args.seed + iteration, collate_fn=list)
            for epoch in range(1, args.epochs + 1):
                metrics = align_epoch(model, reference, data.catalog, loader, ntp_loader,
                                      optimizer, args.beta, args.dpo_weight)
                validation = run_epoch(model, data.catalog,
                                       batches(valid, args.batch_size))
                record = dict(iteration=iteration, epoch=epoch, pairs=len(pairs), validation=validation,
                              reward_margin=sum(p['margin'] for p in pairs) / len(pairs), **metrics)
                output.log_epoch(**record)
                # 不同轮次的偏好对难度不同，用相同验证会话的交叉熵比较。
                if validation['token_ce'] < best:
                    best = validation['token_ce']
                    summary = record
                    output.save_best(model, **record)
        output.write_summary(dict(**summary, **output.metadata))


def main() -> None:
    """解析命令行选项，迭代生成偏好对并训练 OneRec。"""
    parser = training_parser('迭代生成偏好对并训练 OneRec')
    parser.set_defaults(epochs=1, learning_rate=0.0001)
    parser.add_argument('--checkpoint', type=Path, default=MOE, help='初始生成模型权重，首轮据此建立参考模型')
    parser.add_argument('--reward', type=Path, default=REWARD_MODEL, help='为候选列表打分的奖励模型权重')
    parser.add_argument('--rounds', type=int, default=2, help='重新生成偏好对并训练的轮数')
    add_beam_width(parser)
    add_min_reward(parser)
    parser.add_argument('--dpo-weight', type=float, default=1., help='联合损失中 DPO 项的权重')
    parser.add_argument('--beta', type=float, default=0.1, help='偏好损失的缩放系数')
    parser.add_argument('--min-margin', type=float, default=0., help='偏好对的奖励差必须超过此值')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
