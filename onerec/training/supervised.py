"""只用达到奖励阈值的会话监督训练，按验证集 Token 交叉熵选模。"""
import math
from argparse import ArgumentParser, Namespace
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable, Optional, TypedDict

import torch
from torch import Tensor

from common.json_io import read_lines
from common.runtime import reserve_output_dir
from common.samples import INPUT_CONFIG
from common.training import training_loader, validate_training_options
from common.validation import integer
from semantic_ids.vocabulary import Vocabulary

from onerec.data.dataset import batches
from onerec.data.schema import HISTORY, Source
from onerec.features.batching import training_batch
from onerec.modules.base import OneRecBase
from onerec.training.checkpoint import POLICY, output_for
from onerec.training.cli import add_model_dimensions, training_parser
from onerec.v2.model import OneRecV2


# 各训练阶段采用相同的全局梯度范数上限，限制单批异常梯度的影响。
MAX_GRAD_NORM = 1.0


def train(args: Namespace, factory: Callable[..., OneRecBase]) -> None:
    """对达到奖励阈值的会话进行监督训练，按验证交叉熵保存最优模型和摘要。

    :param factory: 已绑定版本专用参数的模型构造函数。
    :param args: 训练与验证文件、模型结构、专家路由及优化参数。
    """
    setup_training(args)
    config_row, = read_lines(args.train_file.parent / INPUT_CONFIG)
    if not math.isfinite(args.balance_weight) or args.balance_weight < 0:
        raise ValueError('负载均衡权重须非负且有限')
    rows = read_lines(args.train_file)
    valid = read_lines(args.validation_file)
    loader = training_loader(rows, args.batch_size, args.seed, collate_fn=training_batch)

    config = dict(**dimensions(config_row, rows, args), experts=args.experts, top_k=args.top_k,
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
                ce = ntp_loss(model, source, inputs, targets)
                balance, shares = model.routing()
                loss = ce + args.balance_weight * balance
                if not torch.isfinite(loss):
                    raise RuntimeError('会话训练损失非有限')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
                if isinstance(model, OneRecV2):
                    model.balance_experts()
                totals.add(len(targets), ce, balance, shares)

            validation = validate(model, batches(valid, args.batch_size))
            output.log_epoch(epoch=epoch, training=totals.mean(), validation=validation)
            if validation['token_ce'] < best:
                best = validation['token_ce']
                summary = dict(epoch=epoch, validation=validation, sessions=len(rows))
                output.save_best(model, **summary)
        output.write_summary(dict(**summary, **output.metadata))


def ntp_loss(model: OneRecBase, source: Source, inputs: Tensor, targets: Tensor) -> Tensor:
    """对有效 SID 码位取平均，忽略商品之间的补齐位。"""
    log_probability = model.log_probability(source, inputs, targets)
    return -log_probability.sum() / targets.ne(Vocabulary.pad).sum()


class EpochMetrics(TypedDict):
    token_ce: float
    balance: float
    usage: list[list[float]]


class EpochTotals:
    """按会话数加权，避免末尾小批次占据与完整批次相同的权重。"""

    def __init__(self) -> None:
        self.count = 0
        self.ce = self.balance = 0.
        self.usage: Optional[Tensor] = None

    def add(self, size: int, ce: Tensor, balance: Tensor, shares: list[list[float]]) -> None:
        self.count += size
        self.ce += float(ce.detach()) * size
        self.balance += float(balance.detach()) * size
        contribution = torch.tensor(shares) * size
        self.usage = contribution if self.usage is None else self.usage + contribution

    def mean(self) -> EpochMetrics:
        if self.usage is None:
            raise ValueError('会话批次不能为空')
        return dict(token_ce=self.ce / self.count, balance=self.balance / self.count,
                    usage=(self.usage / self.count).tolist())


@torch.no_grad()
def validate(model: OneRecBase,
             groups: Iterable[Sequence[Mapping[str, Any]]]) -> EpochMetrics:
    """监督训练和偏好对齐共用同一组验证指标。"""
    model.eval()
    totals = EpochTotals()
    for rows in groups:
        source, inputs, targets = training_batch(rows)
        ce = ntp_loss(model, source, inputs, targets)
        balance, shares = model.routing()
        totals.add(len(rows), ce, balance, shares)
    return totals.mean()


def setup_training(args: Namespace) -> None:
    """各训练入口共用随机种子和线程设置。"""
    validate_training_options(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)


def dimensions(config: dict[str, Any], rows: Sequence[Mapping[str, Any]], args: Namespace) -> dict[str, Any]:
    """沿用准备时的编码维度和历史窗口。"""
    if args.user_id and args.feature_mode == HISTORY:
        raise ValueError('仅历史模式不使用用户身份向量')
    user_ids = sorted({row['user_id'] for row in rows}) if args.user_id else None
    return dict(windows=config['windows'], feature_mode=args.feature_mode, user_ids=user_ids,
                vocab_size=config['vocab_size'], sid_length=config['sid_length'],
                session_size=config['session_size'], max_history=config['max_history'],
                d_model=integer(args.d_model, '隐藏维度', 1))


def supervised_parser(description: str) -> ArgumentParser:
    parser = training_parser(description)
    add_model_dimensions(parser)
    parser.add_argument('--experts', type=int, default=0, help='专家数量，设为 0 时使用 Dense 网络')
    parser.add_argument('--top-k', type=int, default=1, help='MoE 每个位置激活的专家数')
    parser.add_argument('--nhead', type=int, default=2, help='多头注意力的头数')
    parser.add_argument('--num-layers', type=int, default=1, help='网络层数')
    parser.add_argument('--dim-feedforward', type=int, default=64, help='前馈网络中间层维度')
    parser.add_argument('--dropout', type=float, default=0.1, help='训练时随机丢弃的概率')
    return parser


if __name__ == '__main__':
    raise SystemExit('请用 python3 -m onerec.v1.train 或 python3 -m onerec.v2.train 进行监督训练')
