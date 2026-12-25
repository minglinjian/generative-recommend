"""每轮刷新参考策略和偏好对，联合优化真实曝光的 NTP 与候选列表的 DPO。"""
import math
from argparse import Namespace
from functools import partial
from pathlib import Path

import torch

from semantic_ids.catalog import Catalog

from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.training import setup_training, training_loader
from common.validation import integer

from onerec.data.dataset import batches, input_fingerprint, load_encoded, load_sessions
from onerec.data.schema import REQUESTS_FILE
from onerec.features.batching import preference_batch, training_batch
from onerec.training.checkpoint import POLICY, REWARD, output_for, restore
from onerec.training.cli import DATA, MOE, REWARD_MODEL, add_beam_width, add_session_inputs, training_parser
from onerec.training.metrics import validate
from ..model import OneRecV1
from .epoch import align_epoch
from .preferences import preferences


def train(args: Namespace) -> None:
    """每轮冻结参考策略并重新采样偏好对，按验证交叉熵保存最优模型和训练记录。

    :param args: 初始策略、奖励模型、采样轮数、偏好阈值及联合训练选项。
    """
    setup_training(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    catalog = Catalog.load(args.catalog)
    integer(args.rounds, '迭代轮数', 1)
    integer(args.beam_width, '偏好搜索宽度', 2)
    if not 0 < args.beta < math.inf or not 0 <= args.min_margin < 1:
        raise ValueError('偏好强度须为有限正数，最小奖励差须位于 [0,1)')
    if not 0 < args.dpo_weight < math.inf:
        raise ValueError('DPO 权重须为有限正数')
    model = restore(args.checkpoint, catalog)
    reference = restore(args.checkpoint, catalog).requires_grad_(False)
    if not isinstance(model, OneRecV1) or not isinstance(reference, OneRecV1):
        raise ValueError('IPA 实验需要 V1 监督模型')
    reward = restore(args.reward, catalog, REWARD).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    signature = input_fingerprint(model.config, catalog.fingerprint)
    if signature != input_fingerprint(reward.config, catalog.fingerprint):
        raise ValueError('奖励模型与生成模型的输入配置不一致')
    training = load_sessions(args.exposures_file, signature)
    supervised = load_encoded(args.train_file, signature)
    collate_pairs = partial(preference_batch, catalog)
    ntp_loader = training_loader(supervised, args.batch_size, args.seed, collate_fn=training_batch)
    valid = load_encoded(args.validation_file, signature)
    with reserve_output_dir(args.output_dir):
        output = output_for(args, catalog.fingerprint, model, POLICY)
        best = math.inf
        for iteration in range(1, args.rounds + 1):
            # 复制上一轮结束时的参数，轮内所有 epoch 共用同一份冻结快照。
            reference.load_state_dict(model.state_dict())
            pairs = preferences(model, reward, catalog, training, args.beam_width,
                                args.batch_size, args.min_margin)
            write_lines(args.output_dir / f'pairs_{iteration}.txt', pairs)
            loader = training_loader(pairs, args.batch_size, args.seed + iteration, collate_fn=collate_pairs)
            for epoch in range(1, args.epochs + 1):
                metrics = align_epoch(model, reference, loader, ntp_loader,
                                      optimizer, args.beta, args.dpo_weight)
                validation = validate(model, batches(valid, args.batch_size))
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
    add_session_inputs(parser)
    parser.add_argument('--exposures-file', type=Path, default=DATA / REQUESTS_FILE, help='偏好采样使用的全部曝光')
    parser.add_argument('--dpo-weight', type=float, default=1., help='联合损失中 DPO 项的权重')
    parser.add_argument('--beta', type=float, default=0.1, help='偏好损失的缩放系数')
    parser.add_argument('--min-margin', type=float, default=0., help='偏好对的奖励差必须超过此值')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
