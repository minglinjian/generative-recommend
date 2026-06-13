"""仅使用训练前缀的全局热门推荐。"""

from collections import Counter
from collections.abc import Sequence

from common.schema import ItemId, UserHistories
from common.validation import integer

from .data.sequences import validate_sequences


def popular_items(sequences: UserHistories, item_ids: Sequence[ItemId], top_k: int = 10) -> list[ItemId]:
    """仅统计每用户训练前缀的 Item 频次，返回全库热门 Top-K 外部 ID。

    sequences 含完整留出序列，最后两次交互不参与统计；同频次按 Item ID 升序。

    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param item_ids: 商品库中的外部商品 ID。
    :param top_k: 可选，每个请求最多返回的商品数。
    """
    validate_sequences(sequences)
    integer(top_k, 'top_k', 1)
    if not item_ids or len(set(item_ids)) != len(item_ids):
        raise ValueError('top_k 必须为正，Item 库必须非空且唯一')
    known = set(item_ids)
    if any(item not in known for items in sequences.values() for item in items):
        raise ValueError('交互包含 Item 库之外的 ID')
    counts = Counter(item for items in sequences.values() for item in items[:-2])
    return sorted(item_ids, key=lambda item: (-counts[item], item))[:top_k]
