"""测试时每个请求只使用得分最高的完整列表。"""
import json
from pathlib import Path

import torch

from common.samples import Split
from onerec.model import OneRecBase

from .cli import (
    ALIGNED,
    add_batch_size,
    add_beam_width,
    add_items,
    add_session_inputs,
    add_test_input,
    add_threads,
    parser_for,
)
from .data.dataset import SessionData
from .epoch import run_epoch
from .experiment import batches, restore
from .generation import Generator
from .metrics import metrics


def evaluate(model: OneRecBase, data: SessionData, beam_width: int, batch_size: int) -> dict[str, object]:
    """在测试集上评估 OneRec 的列表质量与逐码位预测能力。

    每个请求只取累计对数概率最高的完整列表计算推荐指标。
    交叉熵另用真实曝光列表计算，衡量模型对真实序列的预测能力。

    :param model: 与数据目录匹配的 OneRec 策略，评估结束后处于评估模式。
    :param data: 已加载测试切分和商品向量的会话数据，向量用于计算多样性。
    :param beam_width: 每个请求在每步解码后最多保留的候选路径数。
    :param batch_size: 每批同时评估的测试请求数，须为正整数。
    :return: 合并后的列表指标、token 交叉熵、负载均衡损失和专家使用率。
    :raises ValueError: 搜索宽度或批量不为正数，或模型词表与目录不匹配。
    """
    generator = Generator(model, data.catalog)
    rows = data.examples(Split.TEST, model.config['max_history'])
    predictions: list[list[int]] = []
    for group in batches(rows, batch_size):
        choices = generator.recommend([r['history'] for r in group], beam_width,
                                    contexts=[r['context'] for r in group])
        predictions.extend(c[0]['items'] for c in choices)
    return dict(**metrics(rows, predictions, data.features, data.size),
                **run_epoch(model, data.catalog, batches(rows, batch_size)))


def main() -> None:
    """解析命令行选项，评估会话生成质量。"""
    parser = parser_for('评估会话生成质量')
    add_test_input(parser)
    add_session_inputs(parser)
    add_items(parser)
    parser.add_argument('--checkpoint', type=Path, default=ALIGNED, help='待评估的生成模型权重')
    add_beam_width(parser)
    add_batch_size(parser)
    add_threads(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = SessionData(test_file=args.test_file, sequences_file=args.sequences_file,
                       catalog_file=args.catalog, items_file=args.items)
    result = evaluate(restore(args.checkpoint, data.catalog, data=data),
                      data, args.beam_width, args.batch_size)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
