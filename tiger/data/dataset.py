"""读取已经编码并右移的 SID 样本。"""
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, cast

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from common.samples import load_inputs
from common.schema import FilePath, JsonRow, SplitFiles
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary
from tiger.data.schema import SequenceTensors, TargetExample


class SequenceDataset(Dataset):
    def __init__(self, examples: Sequence[TargetExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, position: int) -> SequenceTensors:
        row = self.examples[position]
        return torch.tensor(row['source']), torch.tensor(row['inputs']), torch.tensor(row['labels'])


def collate_examples(rows: Sequence[SequenceTensors]) -> SequenceTensors:
    """按列补齐为三组 int64 张量，历史 [B,S]、解码输入和监督目标 [B,T]。

    :param rows: 由历史、右移解码输入和监督目标组成的张量三元组序列。
    """
    padded = tuple(
        pad_sequence(list(part), batch_first=True, padding_value=Vocabulary.pad)
        for part in zip(*rows)
    )
    return cast(SequenceTensors, padded)


def load_data(
    directory: FilePath,
    *,
    split_files: Optional[SplitFiles] = None,
    catalog_file: Optional[FilePath] = None,
) -> tuple[dict[str, list[TargetExample]], Catalog, JsonRow]:
    """验证选模需要语义目录约束生成并还原商品 ID。"""
    rows, config = load_inputs(directory, split_files)
    catalog = Catalog.load(catalog_file or Path(directory) / 'catalog.json')
    return cast(dict[str, list[TargetExample]], rows), catalog, config
