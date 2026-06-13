"""在实际曝光的整条会话上度量奖励预测误差。"""
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from common.samples import Split
from onerec.data.schema import SessionExample
from onerec.v1.reward.model import RewardModel
from semantic_ids.catalog import Catalog

from onerec.cli import (
    REWARD_MODEL,
    add_batch_size,
    add_session_inputs,
    add_test_input,
    parser_for,
)
from onerec.data.dataset import SessionData, encode_lists
from onerec.experiment import REWARD, batches, restore


@torch.inference_mode()
def evaluate(
    model: RewardModel,
    catalog: Catalog,
    rows: Sequence[SessionExample],
    batch_size: int,
) -> dict[str, float]:
    """将奖励模型切换到评估模式，比较真实曝光列表的预测奖励与实际奖励。

    :param model: 对完整曝光列表预测会话奖励的模型。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param rows: 本次处理的会话样本，历史均截断在曝光之前。
    :param batch_size: 单批最多处理的样本数，须为正整数。
    :return: 按会话平均的绝对误差和平方误差。
    """
    model.eval()
    errors = []
    for group in batches(rows, batch_size):
        predictions = model(*encode_lists(catalog, group, model.config['max_history']))
        errors.append(predictions - torch.tensor([r['reward'] for r in group]))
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
    data = SessionData(test_file=args.test_file, sequences_file=args.sequences_file,
                       catalog_file=args.catalog)
    model = restore(args.checkpoint, data.catalog, REWARD, data)
    rows = data.examples(Split.TEST, model.config['max_history'])
    print(json.dumps(evaluate(model, data.catalog, rows, args.batch_size), indent=2))


if __name__ == '__main__':
    main()
