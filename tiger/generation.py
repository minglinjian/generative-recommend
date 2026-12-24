"""按固定 Item 目录约束的批量 beam search；分数不做约束后归一化。"""

from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from common.runtime import evaluation_mode
from common.schema import ItemId
from generation.beam_search import Beam, expand_beams
from semantic_ids.catalog import Catalog
from semantic_ids.prefix_tree import PrefixTree
from tiger.data.schema import Prediction
from tiger.model import GenerativeRecommender


class Generator:
    def __init__(self, model: GenerativeRecommender, catalog: Catalog) -> None:
        """为前缀树的完整商品路径添加结束标记。

        :param model: 已训练的生成模型，词表容量和 SID 长度须与目录一致。
        :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
        """
        self.model, self.catalog = model, catalog
        tree = PrefixTree(catalog)
        self.children = tree.children
        self.token_to_item = tree.token_to_item
        for tokens in self.token_to_item:
            self.children[tokens] = (catalog.vocabulary.eos,)

    @torch.inference_mode()
    def recommend(
        self,
        histories: Sequence[Sequence[ItemId]],
        top_k: int = 10,
        beam_width: int = 20,
    ) -> list[list[Prediction]]:
        """每条历史独立保留 beam_width 条路径，返回按分数降序排列的商品列表。

        :param histories: 一批按时间从早到晚排列的商品 ID 序列。
        :param top_k: 可选，每个请求最多返回的商品数。
        :param beam_width: 可选，每步保留的路径数，不得小于 top_k。
        :return: 与输入历史一一对应的推荐列表，每项含商品 ID、SID 和路径分数。
        :raises ValueError: 历史批次为空、返回数量无效或搜索宽度不足。
        """
        encoded = [self.catalog.encode_history(h, self.model.config['max_history']) for h in histories]
        return self.recommend_encoded(encoded, top_k, beam_width)

    @torch.inference_mode()
    def recommend_encoded(
        self, histories: Sequence[Sequence[int]], top_k: int, beam_width: int,
    ) -> list[list[Prediction]]:
        """离线评估直接使用样本中的 SID 输入。"""
        if (not histories or type(top_k) is not int or type(beam_width) is not int
                or top_k <= 0 or beam_width < top_k):
            raise ValueError('历史批次必须非空，beam_width 必须不小于正整数 top_k')
        device = next(self.model.parameters()).device
        sources = [torch.tensor(history, dtype=torch.long) for history in histories]
        source = pad_sequence(sources, batch_first=True, padding_value=self.catalog.vocabulary.pad).to(device)
        with evaluation_mode(self.model):
            # 同一批历史只编码一次，后续每轮扩展候选前缀时复用上下文。
            memory, padding = self.model.encode(source)
            beams: list[list[Beam]] = [[((self.catalog.vocabulary.bos,), 0.)] for _ in histories]
            # 最后一步为 EOS，其概率同样影响完整候选排序。
            for _ in range(len(self.catalog.sizes) + 1):
                beams = expand_beams(self.model.decode, beams, memory, padding, beam_width,
                                     lambda owner, prefix: self.children[prefix[1:]])
        return [self._rank_items(candidates, top_k) for candidates in beams]

    def _rank_items(self, candidates: Sequence[Beam], top_k: int) -> list[Prediction]:
        """去掉路径首尾标记，按分数降序返回指定数量的商品，同分时优先较小的 ID。

        :param candidates: 已完成的解码路径及其累计对数概率，含起止标记。
        :param top_k: 每个请求最多返回的商品数。
        """
        rows: list[Prediction] = []
        for tokens, score in candidates:
            # 目录只存 SID，解码末尾的 EOS 仅参与计分。
            item = self.token_to_item[tokens[1:-1]]
            rows.append(dict(item_id=item, sid=list(self.catalog.item_to_sid[item]), score=score))
        rows.sort(key=lambda row: (-row['score'], row['item_id']))
        return rows[:top_k]
