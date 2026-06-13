"""单目标 next-item 的 Item 级指标；允许重复消费但不重复返回候选。"""

import math
from collections.abc import Sequence

from common.schema import ItemId


def ranking_metrics(
    predictions: Sequence[Sequence[ItemId]],
    targets: Sequence[ItemId],
    item_ids: Sequence[ItemId],
    ks: Sequence[int] = (5, 10),
) -> dict[str, float]:
    """计算单目标 next-item 的 Recall/NDCG、合法率、平均返回数及全库覆盖率。

    predictions 是每样本已排序的 Item ID 列表，targets 是对应唯一目标，item_ids 为全库。
    返回扁平指标字典；同一推荐列表不能重复 Item，未知预测计入非法比例。
    该口径服务 SID 推荐，不用于 HSTU 三目标曝光排序。

    :param predictions: 每个样本按推荐顺序排列的商品 ID 列表。
    :param targets: 与每条预测列表对应的唯一真实商品 ID。
    :param item_ids: 商品库中的外部商品 ID。
    :param ks: 可选，需要分别计算指标的正整数截断位置。
    """
    if not predictions or len(predictions) != len(targets) or not item_ids:
        raise ValueError('预测与目标必须非空且等长，Item 库不能为空')
    if not ks or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError('指标 K 必须为正整数')
    known = set(item_ids)
    if any(len(set(row)) != len(row) for row in predictions):
        raise ValueError('推荐结果不得包含重复 Item')
    result = {}
    for k in ks:
        hits, gains = 0, 0.
        for row, target in zip(predictions, targets):
            if target in row[:k]:
                hits += 1
                gains += 1 / math.log2(row.index(target) + 2)
        result[f'recall@{k}'] = hits / len(targets)
        result[f'ndcg@{k}'] = gains / len(targets)
    returned = [item for row in predictions for item in row]
    result.update(valid_item_rate=sum(item in known for item in returned) / len(returned) if returned else 0.,
                  mean_returned=len(returned) / len(targets),
                  coverage=len(set(returned) & known) / len(known))
    return result
