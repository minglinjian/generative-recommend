"""在实际曝光的整条会话上度量奖励预测误差。"""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from onerec.data.dataset import batches, input_fingerprint, load_encoded
from onerec.features.batching import reward_batch
from onerec.reward.model import RewardModel
from semantic_ids.catalog import Catalog

from onerec.training.cli import (
    REWARD_MODEL,
    add_batch_size,
    add_session_inputs,
    add_test_input,
    parser_for,
)
from onerec.training.checkpoint import REWARD, restore


@torch.inference_mode()
def evaluate(
    model: RewardModel,
    rows: Sequence[Mapping[str, Any]],
    batch_size: int,
) -> dict[str, float]:
    """将奖励模型切换到评估模式，比较真实曝光列表的预测奖励与实际奖励。

    :param model: 对完整曝光列表预测会话奖励的模型。
    :param rows: 本次处理的会话样本，历史均截断在曝光之前。
    :param batch_size: 单批最多处理的样本数，须为正整数。
    :return: 按会话平均的绝对误差和平方误差。
    """
    model.eval()
    errors = []
    for group in batches(rows, batch_size):
        source, codes, rewards = reward_batch(group)
        errors.append(model(source, codes) - rewards)
    error = torch.cat(errors)
    return dict(mae=error.abs().mean().item(), mse=error.square().mean().item())


def main() -> None:
    """解析命令行选项，评估奖励模型。"""
    parser = parser_for('评估奖励模型')
    add_test_input(parser)
    add_session_inputs(parser)
    parser.add_argument('--checkpoint', type=Path, default=REWARD_MODEL, help='待评估的奖励模型权重')
    add_batch_size(parser)
    args = parser.parse_args()
    catalog = Catalog.load(args.catalog)
    model = restore(args.checkpoint, catalog, REWARD)
    rows = load_encoded(args.test_file, input_fingerprint(model.config, catalog.fingerprint))
    print(json.dumps(evaluate(model, rows, args.batch_size), indent=2))


if __name__ == '__main__':
    main()
