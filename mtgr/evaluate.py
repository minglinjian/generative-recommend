"""固定曝光集合的成熟标签评估；不将用户窗口当作排序列表。"""
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict, Union

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common.cli import MTGR, add_sample_files, parser_for
from common.runtime import evaluation_mode
from common.samples import Split
from common.schema import JsonRow, model_inputs
from common.validation import integer
from din.model import DINRanker
from hstu.data.events import ACTIONS
from hstu.ranking.metrics import multitask_metrics
from mtgr.model import MTGRRanker
from mtgr.schema import TokenGroup

from .data.dataset import MODEL_INPUTS, WindowDataset, collate_windows, load_data


class Evaluation(TypedDict):
    loss: float
    valid_counts: list[int]
    model: JsonRow
    baseline: JsonRow


def fit_baseline(dataset: WindowDataset) -> list[float]:
    """仅用训练曝光拟合三目标常量发生率，拉普拉斯平滑避免 0/1 概率。

    :param dataset: 仅限训练切分的数据集，避免将留出数据用于统计。
    """
    positives, counts = torch.zeros(len(ACTIONS)), torch.zeros(len(ACTIONS))
    for position in range(len(dataset)):
        row = dataset[position]
        positives += (row['labels'] * row['mask']).sum(0)
        counts += row['mask'].sum(0)
    if (counts == 0).any():
        raise ValueError('训练集每个目标都需要成熟标签')
    return ((positives + 1) / (counts + 2)).tolist()


def evaluate_model(
    model: Union[MTGRRanker, DINRanker],
    dataset: WindowDataset,
    baseline: Sequence[float],
    batch_size: int = 8,
) -> Evaluation:
    """按曝光统计 AUC/LogLoss，按原 request_id 统计 NDCG；窗口只用于计算复用。

    :param model: 在同一窗口协议下预测候选分数的 MTGR 或 DIN 模型。
    :param dataset: 按用户和时间窗口组织的评估样本。
    :param baseline: 只用训练集成熟标签估计的基线概率。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 有效任务平均损失、标签计数以及模型与基线的排序指标。
    """
    integer(batch_size, '评估批量', 1)
    collected: dict[str, list[Any]] = {key: [] for key in ('probabilities', 'labels', 'mask', 'request_ids', 'item_ids')}
    sums, counts = torch.zeros(len(ACTIONS), dtype=torch.float64), torch.zeros(len(ACTIONS), dtype=torch.float64)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_windows)
    with evaluation_mode(model), torch.inference_mode():
        for batch in loader:
            selected = batch['groups'] == TokenGroup.TARGET
            logits = model(**model_inputs(batch, MODEL_INPUTS))[selected]
            labels, mask = batch['labels'][selected], batch['mask'][selected]
            sums += (F.binary_cross_entropy_with_logits(logits, labels, reduction='none') * mask).double().sum(0)
            counts += mask.sum(0)
            values = dict(probabilities=logits.sigmoid(), labels=labels, mask=mask,
                          request_ids=batch['request_ids'][selected], item_ids=batch['external_items'][selected])
            for key, value in values.items():
                collected[key].extend(value.tolist())
    active = counts > 0
    if not active.any():
        raise ValueError('评估集没有成熟标签')
    metrics = multitask_metrics(**collected)
    collected['probabilities'] = [baseline] * len(collected['labels'])
    return Evaluation(loss=float((sums[active] / counts[active]).mean()),
                      valid_counts=counts.long().tolist(), model=metrics,
                      baseline=multitask_metrics(**collected))


def main() -> None:
    """解析命令行选项，评估 MTGR 固定测试集及训练发生率基线。"""
    from .export import load_ranker
    parser = parser_for('评估 MTGR 固定测试集及训练发生率基线')
    parser.add_argument('--checkpoint', type=Path, default=MTGR / 'model/best.pt', help='要加载的模型权重')
    add_sample_files(parser, MTGR, sequences=True, splits=(Split.TEST,))
    parser.add_argument('--batch-size', type=int, default=8, help='每批处理的样本数')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
    args = parser.parse_args()
    integer(args.threads, '线程数', 1)
    torch.set_num_threads(args.threads)
    model, state = load_ranker(args.checkpoint)
    datasets, index, _ = load_data(
        args.sequences_file.parent, model.config['max_history'], model.config['max_tokens'],
        split_files={Split.TEST: args.test_file}, sequences_file=args.sequences_file)
    if index.item_ids != state['data_manifest']['metadata']['item_ids']:
        raise ValueError('评估商品索引与模型不一致')
    result = evaluate_model(model, datasets[Split.TEST], state['baseline'], args.batch_size)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
