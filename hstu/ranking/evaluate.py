"""固定模型的曝光集评估，复用成熟标签和训练集基线。"""
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.cli import RANKING, add_sample_files, evaluation_files, parser_for
from common.runtime import evaluation_mode
from common.samples import Split
from common.schema import FilePath, ItemId, JsonRow, SplitFiles, model_inputs
from common.validation import integer
from hstu.data.events import ACTIONS, ItemIndex
from hstu.ranking.metrics import multitask_metrics

from .data.dataset import RankingDataset, collate_examples, load_data
from .export import load_ranker
from .model import MODEL_INPUTS, HSTURanker


def collect_predictions(
    model: HSTURanker,
    dataset: RankingDataset,
    batch_size: int = 64,
) -> tuple[list[list[float]], list[list[float]], list[list[bool]], list[int], list[ItemId]]:
    """按候选样本顺序批量推理，返回 (概率, 标签, 掩码, 请求 ID, Item ID)。

    前三项为 [N,3] 的 Python 列表，后两项为长度 N 的外部 ID 列表。
    内部临时切换评估模式并关闭梯度，结束后恢复调用方模型模式。

    :param model: 按候选预测各行为概率所需原始分数的排序器。
    :param dataset: 保留请求编号和外部商品 ID 的候选级数据集。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    """
    integer(batch_size, '评估批量', 1)
    if not len(dataset):
        raise ValueError('评估集合没有曝光候选')
    probabilities, labels, masks, request_ids, item_ids = [], [], [], [], []
    with evaluation_mode(model), torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_examples):
            probabilities.extend(model(**model_inputs(batch, MODEL_INPUTS)).sigmoid().tolist())
            labels.extend(batch['labels'].tolist())
            masks.extend(batch['mask'].tolist())
            request_ids.extend(batch['request_ids'])
            item_ids.extend(batch['item_ids_external'])
    return probabilities, labels, masks, request_ids, item_ids


def fit_baseline(dataset: RankingDataset, index: ItemIndex, strength: float = 10.) -> list[list[float]]:
    """用训练集成熟标签估计每个 Item 的三目标反馈率，返回 [Item 数,3] 概率列表。

    行顺序与 index.item_ids 一致；调用方只能传训练集，不能用验证/测试拟合。
    全局率用 Laplace 平滑，Item 率再按 strength 个先验样本向全局率收缩，
    使曝光少或没有成熟标签的 Item 仍有稳定预测。

    :param dataset: 仅限训练切分的数据集，避免将留出数据用于统计。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param strength: 可选，向全局发生率收缩的先验强度，越大越依赖全局统计。
    """
    positive = np.zeros((len(index.item_ids), len(ACTIONS)))
    counts = np.zeros_like(positive)
    for row in dataset.rows:
        slot = index.encode(row['item_id']) - 1
        mask = row['mask'].numpy()
        positive[slot] += row['labels'].numpy() * mask
        counts[slot] += mask
    global_rate = (positive.sum(0) + 1) / (counts.sum(0) + 2)
    return ((positive + strength * global_rate) / (counts + strength)).tolist()


def evaluate_model(
    model: HSTURanker,
    dataset: RankingDataset,
    index: ItemIndex,
    baseline: list[list[float]],
    weights: Sequence[float],
    batch_size: int = 64,
) -> dict[str, JsonRow]:
    """在相同 dataset 上评估当前模型和已拟合 baseline，返回 model/baseline 两组指标。

    index 将外部 Item ID 对齐基线行；weights 用于综合 NDCG；本函数不更新任何模型参数。

    :param model: 按候选预测各行为概率所需原始分数的排序器。
    :param dataset: 保留请求编号和外部商品 ID 的候选级数据集。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param baseline: 只用训练集成熟标签估计的基线概率。
    :param weights: 按 ACTIONS 排列的任务权重，须非负且总和为正。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    """
    probabilities, labels, masks, requests, items = collect_predictions(model, dataset, batch_size)
    reference = [baseline[index.encode(item) - 1] for item in items]
    return dict(model=multitask_metrics(probabilities, labels, masks, requests, items, weights),
                baseline=multitask_metrics(reference, labels, masks, requests, items, weights))


def evaluate_checkpoint(
    checkpoint: FilePath,
    data_dir: FilePath,
    split: str = Split.TEST,
    batch_size: Optional[int] = None,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> dict[str, JsonRow]:
    """重载固定模型并评估原数据的 validation 或 test 切分，返回模型/基线指标。

    加载评估样本时核对商品索引；batch_size=None 时沿用训练配置，以便复现保存的报告。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param split: 可选，要读取的固定切分名称。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    """
    if split not in (Split.VALIDATION, Split.TEST):
        raise ValueError('独立评估仅支持 validation 或 test')
    model, state = load_ranker(checkpoint)
    batch_size = state['training_config']['batch_size'] if batch_size is None else batch_size
    datasets, index, _ = load_data(data_dir, model.config['max_history'],
                                          split_files=split_files, sequences_file=sequences_file)
    if index.item_ids != state['item_ids']:
        raise ValueError('评估商品索引与模型不一致')
    return evaluate_model(model, datasets[split], index, state['baseline'], state['training_config']['weights'], batch_size)


def main() -> None:
    """解析独立评估命令，将指标输出为 JSON。"""
    parser = parser_for('在固定时间留出集上评估 HSTU 与训练反馈率基线')
    parser.add_argument('--checkpoint', type=Path, default=RANKING / 'model/best.pt',
                        help='HSTU best.pt')
    add_sample_files(parser, RANKING, sequences=True, splits=(Split.VALIDATION, Split.TEST))
    parser.add_argument('--split', choices=[Split.VALIDATION, Split.TEST], default=Split.TEST,
                        help='选择计算指标的切分')
    parser.add_argument('--batch-size', type=int, help='评估批量，默认沿用训练配置')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数')
    args = parser.parse_args()
    integer(args.threads, '线程数', 1)
    torch.set_num_threads(args.threads)
    result = evaluate_checkpoint(args.checkpoint, args.sequences_file.parent, args.split, args.batch_size,
                                 split_files=evaluation_files(args),
                                 sequences_file=args.sequences_file)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
