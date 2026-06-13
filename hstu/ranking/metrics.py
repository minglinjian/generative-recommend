"""曝光集上的多目标指标；不把删失标签或单类 AUC 当作零。"""
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np

from common.schema import ItemId, JsonRow
from hstu.data.events import ACTIONS


def validate_weights(weights: Sequence[float]) -> np.ndarray:
    """校验三目标权重并返回 float64 数组 [3]；权重须有限非负且不全零，不自动归一化。

    :param weights: 按 ACTIONS 排列的任务权重，须非负且总和为正。
    """
    try:
        values = np.asarray(weights, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError('排序权重必须为三个有限非负数') from exc
    if values.shape != (len(ACTIONS),) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError('排序权重必须为三个有限非负数，且至少一个大于零')
    if not np.isfinite(values.sum()):
        raise ValueError('排序权重之和必须有限')
    return values


def binary_auc(probabilities: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """根据正例分数高于负例的比例计算 AUC，同分贡献 0.5；单类标签返回 None。

    输入为等长一维 NumPy 概率与二元标签数组；先排序后按同分组累计，避免两两比较。

    :param probabilities: 与标签逐项对应的预测概率。
    :param labels: 按候选与任务对齐的二元标签。
    """
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(probabilities, kind='stable')
    scores, targets = probabilities[order], labels[order]
    wins, negatives_before, start = 0., 0, 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[end] == scores[start]:
            end += 1
        positive = int(targets[start:end].sum())
        negative = end - start - positive
        # 本组正例胜过之前全部负例，与本组负例并列时各计半次胜出。
        wins += positive * (negatives_before + .5 * negative)
        negatives_before += negative
        start = end
    return wins / (positives * negatives)


def request_ndcg(
    scores: np.ndarray,
    gains: np.ndarray,
    mask: np.ndarray,
    groups: Mapping[int, list[int]],
    item_ids: Sequence[ItemId],
    ks: Sequence[int],
) -> dict[str, Optional[float]]:
    """按请求计算线性收益 NDCG，再对有效请求等权平均。

    scores/gains/mask 为候选级一维 NumPy 数组，groups 映射请求 ID 到行号列表。
    仅统计该请求所有候选都成熟且总收益为正的组；同分按外部 Item ID 排序。
    返回各 ndcg@K 和 evaluated_requests；无有效组时指标为 None。

    :param scores: 与候选行对齐的预测分数，组内按降序排名。
    :param gains: 与候选行对齐的真实相关性收益。
    :param mask: 每行候选的标签是否成熟，组内须全部成熟才计分。
    :param groups: 将每个请求 ID 映射到其候选在数组中的行号。
    :param item_ids: 每个候选的外部商品 ID，同一请求内不得重复。
    :param ks: 需要分别计算指标的正整数截断位置。
    """
    totals = {f'ndcg@{k}': 0. for k in ks}
    count = 0
    for indices in groups.values():
        if not mask[indices].all() or gains[indices].sum() <= 0:
            continue
        predicted = sorted(indices, key=lambda i: (-scores[i], item_ids[i]))
        ideal = sorted(indices, key=lambda i: (-gains[i], item_ids[i]))
        for k in ks:
            dcg = sum(float(gains[i]) / math.log2(rank + 2) for rank, i in enumerate(predicted[:k]))
            idcg = sum(float(gains[i]) / math.log2(rank + 2) for rank, i in enumerate(ideal[:k]))
            totals[f'ndcg@{k}'] += dcg / idcg
        count += 1
    return dict({key: value / count if count else None for key, value in totals.items()}, evaluated_requests=count)


def multitask_metrics(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[float]],
    mask: Sequence[Sequence[bool]],
    request_ids: Sequence[int],
    item_ids: Sequence[ItemId],
    weights: Sequence[float] = (1,) * len(ACTIONS),
    ks: Sequence[int] = (5, 10),
) -> JsonRow:
    """汇总曝光排序的三目标分类指标与请求级排序指标，返回可序列化字典。

    probabilities/labels/mask 为 [N,3] 数组或列表，列顺序是点击、收藏、购买。
    request_ids/item_ids 是长度 N 的外部整数 ID，用于恢复候选分组，不能同请求重复 Item。
    各目标 AUC/LogLoss 只使用成熟标签；综合 NDCG 要求三目标全成熟，
    以 weights 加权的二元标签为收益、加权概率为分数；单类或无有效请求返回 None。

    :param probabilities: 与标签逐项对应的预测概率。
    :param labels: 按候选与任务对齐的二元标签。
    :param mask: 与标签同形的布尔掩码，True 表示观察窗口已结束。
    :param request_ids: 与候选逐行对齐的请求编号，用于组内比较。
    :param item_ids: 每个候选的外部商品 ID，同一请求内不得重复。
    :param weights: 可选，按 ACTIONS 排列的任务权重，须非负且总和为正。
    :param ks: 可选，需要分别计算指标的正整数截断位置。
    """
    probabilities, labels = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=float)
    mask = np.asarray(mask)
    weights = validate_weights(weights)
    if not ks or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError('指标 K 必须为正整数')
    groups = defaultdict(list)
    for i, request in enumerate(request_ids):
        groups[request].append(i)
    result: JsonRow = {}
    for task, action in enumerate(ACTIONS):
        selected = mask[:, task]
        p, y = probabilities[selected, task], labels[selected, task]
        clipped = np.clip(p, 1e-7, 1 - 1e-7)
        result[action] = dict(valid_count=int(selected.sum()), positive_rate=float(y.mean()) if len(y) else None,
                              auc=binary_auc(p, y) if len(y) else None,
                              logloss=float(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean()) if len(y) else None)
        result[action].update(request_ndcg(probabilities[:, task], labels[:, task], selected, groups, item_ids, ks))
    # 默认要求三目标全部成熟；零权重不改变评估样本集合，方便权重对照。
    # 三目标显式加权求和，避免部分 macOS BLAS 对有限小矩阵触发浮点状态警告。
    combined_scores = (probabilities * weights).sum(axis=1)
    combined_gains = (labels * weights).sum(axis=1)
    result['combined'] = request_ndcg(combined_scores, combined_gains, mask.all(1), groups, item_ids, ks)
    result['combined']['weights'] = weights.tolist()
    result['request_count'] = len(groups)
    return result
