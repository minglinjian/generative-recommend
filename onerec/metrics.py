"""推荐列表指标和按会话数加权的训练统计。"""
import math
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Optional, TypedDict

import torch
from torch import Tensor
from torch.nn.functional import normalize

from common.schema import ItemId
from onerec.data.schema import SessionSample


def dcg(scores: Sequence[float]) -> float:
    """对每个位置的相关性按排名取对数折扣，返回折扣累计增益。

    :param scores: 按展示顺序排列的相关性收益，第一个元素对应第一名。
    """
    return sum(score / math.log2(rank + 2) for rank, score in enumerate(scores))


def metrics(
    rows: Sequence[SessionSample],
    predictions: Sequence[Sequence[ItemId]],
    features: Mapping[ItemId, Tensor],
    size: int,
) -> dict[str, float]:
    """将每个生成列表与同次真实曝光逐项对照，汇总排序、覆盖和多样性指标。

    :param rows: 测试集真实曝光列表与逐项相关性，顺序与 predictions 对齐。
    :param predictions: 每个样本按推荐顺序排列的商品 ID 列表。
    :param features: 从外部商品 ID 到连续向量的映射，键集合定义可用商品库。
    :param size: 期望的列表长度，用于截断理想排序并计算完整率。
    :return: 各会话指标的均值，以及全局覆盖率、会话数和列表长度。
    """
    if not rows or len(rows) != len(predictions):
        raise ValueError('测试请求与生成列表数量不匹配')
    covered = set()
    records = []
    for row, items in zip(rows, predictions):
        relevance = dict(zip(row['target'], row['relevance']))
        relevant = {item for item, score in relevance.items() if score > 0}
        hits = [rank for rank, item in enumerate(items, 1) if item in relevant]
        ideal = dcg(sorted(relevance.values(), reverse=True)[:size])
        valid = [item for item in items if item in features]
        covered.update(valid)
        diversity = 0.
        if len(valid) > 1:
            vectors = normalize(torch.stack([features[i] for i in valid]))
            # 单位向量间的平方欧氏距离除以二等于余弦距离。
            diversity = (torch.pdist(vectors).square() / 2).mean().item()
        overlap = len(relevant.intersection(items))
        records.append(dict(recall=overlap / max(1, len(relevant)), precision=overlap / size,
                            ndcg=dcg([relevance.get(i, 0.) for i in items]) / ideal if ideal else 0.,
                            hit_rate=float(bool(hits)), mrr=1 / hits[0] if hits else 0.,
                            position_hit=sum(a == b for a, b in zip(items, row['target'])) / size,
                            valid_sid=len(valid) / max(len(items), 1),
                            duplicate_rate=(len(items) - len(set(items))) / max(len(items), 1),
                            complete=float(len(items) == size), diversity=diversity))
    return dict(k=size, sessions=len(rows), coverage=len(covered) / len(features),
                **{key: mean(r[key] for r in records) for key in records[0]})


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
