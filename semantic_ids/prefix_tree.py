"""目录内的合法前缀。终止规则由具体生成任务决定。"""
from collections.abc import Sequence

from common.schema import ItemId
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import TokenSequence


class PrefixTree:
    def __init__(self, catalog: Catalog) -> None:
        """索引合法前缀的下一步 token，并为完整编码建立反向商品映射。

        :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
        """
        # 完整路径用于反查商品，前缀用于约束下一步可选的码字，两种查询共用同一套编码。
        children: dict[TokenSequence, set[int]] = {}
        self.token_to_item: dict[TokenSequence, ItemId] = {}
        for item, sid in catalog.item_to_sid.items():
            tokens = catalog.vocabulary.encode(sid)
            self.token_to_item[tokens] = item
            for depth, token in enumerate(tokens):
                children.setdefault(tokens[:depth], set()).add(token)
        self.children: dict[TokenSequence, Sequence[int]] = {
            prefix: sorted(options) for prefix, options in children.items()
        }
