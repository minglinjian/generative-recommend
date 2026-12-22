"""固定点击样本的加载、历史编码与批次组装。"""
from collections.abc import Sequence
from typing import Optional, Union, cast, overload

import torch
from torch.utils.data import Dataset

from common.schema import FilePath, JsonRow, SplitFiles
from common.validation import integer
from hstu.data.events import ItemIndex
from hstu.data.schema import (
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
    """直接读取已编码的点击样本。"""
    def __init__(self, examples: Sequence[JsonRow]) -> None:
        self.examples = examples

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
        return RetrievalRow(item_ids=torch.tensor(row['item_ids']), actions=torch.tensor(row['actions']),
                            timestamps=torch.tensor(row['timestamps']), target=row['target'], user_id=row['user_id'])


def load_data(
    directory: FilePath,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, RetrievalDataset], ItemIndex, JsonRow]:
    """加载包含历史和目标的点击样本。

    :param directory: 保存输入配置及关联文件的目录。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 按切分组织的点击数据集、商品索引和输入配置。
    """
    examples, index, config = load_examples(directory, split_files)
    datasets = {split: RetrievalDataset(rows) for split, rows in examples.items()}
    return datasets, index, config
