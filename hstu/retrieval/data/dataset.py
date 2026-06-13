"""固定点击样本的加载、历史编码与批次组装。"""
from collections.abc import Sequence
from typing import Optional, Union, cast, overload

import torch
from torch.utils.data import Dataset

from common.schema import FilePath, Manifest, SplitFiles
from common.validation import integer
from hstu.data import RETRIEVAL_TASK
from hstu.data.events import ItemIndex
from hstu.data.schema import (
    ClickExample,
    EncodedEvents,
    Event,
    EventBatch,
    RetrievalBatch,
    RetrievalRow,
)
from hstu.data.sequences import load_examples
from hstu.inputs import ACTION_IDS, PAD, START, collate_examples


def encode_history(history: Sequence[Event], index: ItemIndex, max_history: int) -> EncodedEvents:
    """空历史仍提供一个 START 动作，商品位使用 PAD，避免产生零长度序列。

    :param history: 目标点击前的有序事件，允许为空。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param max_history: 最多保留的最近历史事件数，不含当前候选。
    """
    integer(max_history, '历史长度', 1)
    history = history[-max_history:]
    return dict(item_ids=torch.tensor([index.encode(e['item_id']) for e in history] or [PAD]),
                actions=torch.tensor([ACTION_IDS[e['action']] for e in history] or [START]),
                timestamps=torch.tensor([e['timestamp'] for e in history] or [0]))


@overload
def collate(rows: Sequence[RetrievalRow]) -> RetrievalBatch: ...


@overload
def collate(rows: Sequence[EncodedEvents]) -> EventBatch: ...


def collate(rows: Sequence[EncodedEvents]) -> EventBatch:
    """右侧补齐各条历史，并在有监督时合并目标类别。

    :param rows: 尚未补齐的召回样本，推理时可省略目标类别。
    :return: 含真实长度的输入批次，训练批次另含 targets。
    """
    batch = collate_examples(rows)
    if 'target' in rows[0]:
        targets = torch.tensor([r['target'] for r in cast(Sequence[RetrievalRow], rows)])
        return RetrievalBatch(**batch, targets=targets)
    return batch


class RetrievalDataset(Dataset):
    """保存目标引用，按需截取和编码；不缓存每个目标的重复历史张量。"""
    def __init__(self, examples: Sequence[ClickExample], index: ItemIndex, max_history: int) -> None:
        """绑定点击样本和商品表，推迟到取样时编码历史。

        :param examples: 含严格历史与下一次点击商品的样本视图。
        :param index: 将外部商品 ID 映射到模型内部索引的商品表。
        :param max_history: 最多保留的最近历史事件数，不含当前候选。
        """
        self.examples, self.index, self.max_history = examples, index, max_history

    def __len__(self) -> int:
        """返回目标点击次数，同一用户的多次点击分别计数。"""
        return len(self.examples)

    @overload
    def __getitem__(self, position: int) -> RetrievalRow: ...

    @overload
    def __getitem__(self, position: slice) -> list[RetrievalRow]: ...

    def __getitem__(self, position: Union[int, slice]) -> Union[RetrievalRow, list[RetrievalRow]]:
        """编码目标点击之前的历史，将目标映射到从零开始的商品类别。

        :param position: 单个样本下标或要展开的切片。
        :return: 单条召回样本，传入切片时返回样本列表。
        """
        if isinstance(position, slice):
            return [self[i] for i in range(*position.indices(len(self)))]
        row = self.examples[position]
        encoded = encode_history(row['history'], self.index, self.max_history)
        # 输入商品索引为补齐预留 0，输出分类只包含真实商品，类别从 0 开始。
        target = self.index.encode(row['target']) - 1
        return RetrievalRow(**encoded, target=target, user_id=row['user_id'])


def load_data(
    directory: FilePath,
    max_history: int = 20,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> tuple[dict[str, RetrievalDataset], ItemIndex, Manifest]:
    """加载完整序列与固定点击引用，按调用方历史长度创建惰性 Dataset。

    :param directory: 保存样本清单及关联文件的目录。
    :param max_history: 可选，最多保留的最近历史事件数，不含当前候选。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 按切分组织的点击数据集、商品索引和准备清单。
    """
    examples, index, manifest = load_examples(
        directory, RETRIEVAL_TASK, max_history, split_files=split_files, sequences_file=sequences_file)
    return {s: RetrievalDataset(rows, index, max_history) for s, rows in examples.items()}, index, manifest
