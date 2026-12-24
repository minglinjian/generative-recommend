"""每条搜索路径包含完整列表上下文，商品边界由协议插入且不计分。"""
from collections import Counter
from collections.abc import Sequence

import torch

from common.runtime import evaluation_mode
from common.schema import ItemId
from common.validation import integer
from generation.beam_search import Beam, expand_beams
from onerec.data.dataset import collate_user_features
from onerec.data.schema import Recommendation, UserContext
from onerec.modules.base import OneRecBase
from semantic_ids.catalog import Catalog
from semantic_ids.prefix_tree import PrefixTree
from semantic_ids.vocabulary import TokenSequence, Vocabulary


class Generator:
    def __init__(self, model: OneRecBase, catalog: Catalog) -> None:
        """统计每个合法前缀下的商品数，用于排除重复商品。

        :param model: 已训练的生成模型，词表容量和 SID 长度须与目录一致。
        :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
        """
        self.model = model
        self.catalog = catalog
        self.tree = PrefixTree(catalog)
        self.width = len(catalog.sizes)
        self.size = model.config['session_size']
        self.counts: Counter[TokenSequence] = Counter()
        for tokens in self.tree.token_to_item:
            for depth in range(1, self.width + 1):
                self.counts[tokens[:depth]] += 1

    def items(self, prefix: TokenSequence) -> list[ItemId]:
        """从生成前缀中还原已完整解码的商品，忽略末尾未完成的 SID。

        :param prefix: 已生成的 token 前缀，包含商品起始标记。
        """
        stride = self.width + 1
        return [self.tree.token_to_item[prefix[start + 1:start + stride]]
                for start in range(0, len(prefix) - stride + 1, stride)]

    def allowed(self, excluded: set[ItemId], prefix: TokenSequence) -> list[int]:
        """排除已选及禁用商品，返回仍能通向可用商品的下一步 token。

        :param excluded: 当前请求中禁止再次推荐的商品 ID 集合。
        :param prefix: 已生成的 token 前缀，包含商品起始标记。
        """
        # 提前剪掉所有叶子都已禁用的分支，避免窄束在最后一个码位走入死路。
        blocked: Counter[TokenSequence] = Counter()
        for item in excluded.union(self.items(prefix)):
            tokens = self.catalog.vocabulary.encode(self.catalog.item_to_sid[item])
            for depth in range(1, self.width + 1):
                blocked[tokens[:depth]] += 1
        # BOS 不会出现在普通码字中，最后一个 BOS 后面就是当前商品前缀。
        start = len(prefix) - len(prefix) % (self.width + 1)
        tail = prefix[start + 1:]
        # 只有子树中的商品全部被排除时才剪枝，共用前缀的其他商品仍可生成。
        return [token for token in self.tree.children[tail]
                if blocked[tail + (token,)] < self.counts[tail + (token,)]]

    @torch.inference_mode()
    def recommend(
        self,
        histories: Sequence[Sequence[ItemId]],
        beam_width: int = 5,
        filter_history: bool = False,
        *,
        contexts: Sequence[UserContext],
    ) -> list[list[Recommendation]]:
        """在合法 SID 前缀树上逐件生成不含重复商品的完整列表。

        :param histories: 一批按时间从早到晚排列的商品 ID 序列。
        :param contexts: 与历史逐条对应的用户上下文。
        :param beam_width: 可选，每个请求在每步解码后最多保留的候选路径数。
        :param filter_history: 是否从可选商品中排除给定历史中出现过的商品。
        :return: 每条历史对应一组候选列表，按整条路径的累计对数概率降序排列。
        :raises ValueError: 历史批次为空、搜索宽度无效或过滤后商品不足。
        """
        integer(beam_width, '搜索宽度', 1)
        if not histories:
            raise ValueError('历史批次不能为空')
        if len(contexts) != len(histories):
            raise ValueError('用户上下文与请求数量不符')
        source = collate_user_features(self.catalog, contexts)
        excluded = [set(h) if filter_history else set() for h in histories]
        if any(len(self.catalog.item_ids) - len(group) < self.size for group in excluded):
            raise ValueError('过滤后商品不足以生成完整列表')
        with evaluation_mode(self.model):
            memory, padding = self.model.encode(source)
            beams: list[list[Beam]] = [[((), 0.)] for _ in histories]
            for _ in range(self.size):
                beams = [[(prefix + (Vocabulary.bos,), score) for prefix, score in group]
                         for group in beams]
                for _ in range(self.width):
                    beams = expand_beams(self.model.decode, beams, memory, padding, beam_width,
                                         lambda owner, prefix: self.allowed(excluded[owner], prefix))
        return [[dict(items=self.items(prefix), score=score) for prefix, score in group]
                for group in beams]
