"""从固定目标位置动态截取 Item 历史，按需编码为 SID token。"""
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union, cast, overload

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from common.schema import FilePath, Manifest, SplitFiles
from common.sequences import IndexedExamples, load_sequence_samples
from common.validation import integer
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary
from tiger.data.schema import (
    HistoryTarget,
    SequenceTensors,
    TargetExample,
    TargetReference,
)


class SequenceDataset(Dataset):
    """保留样本视图，仅在取样时生成 SID 张量。"""
    def __init__(self, examples: Sequence[HistoryTarget], catalog: Catalog, max_history: int = 20) -> None:
        """绑定历史与目标商品对，按需将它们编码为训练张量。

        :param examples: 按历史和下一件目标商品配对的样本序列。
        :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
        :param max_history: 可选，每个请求最多保留的最近历史商品数。
        """
        if not examples or type(max_history) is not int or max_history <= 0:
            raise ValueError('样本必须非空，最大历史长度必须为正整数')
        self.examples, self.catalog, self.max_history = examples, catalog, max_history

    def __len__(self) -> int:
        """返回历史与下一商品配对的样本数。"""
        return len(self.examples)

    def __getitem__(self, position: int) -> SequenceTensors:
        """将指定样本转换为历史、以 BOS 开头的解码输入和以 EOS 结尾的监督目标。

        :param position: 样本在数据集中的位置。
        """
        history, target = self.examples[position]
        vocab = self.catalog.vocabulary
        source = self.catalog.encode_history(history, self.max_history)
        codes = list(vocab.encode(self.catalog.item_to_sid[target]))
        return (torch.tensor(source), torch.tensor([vocab.bos] + codes),
                torch.tensor(codes + [vocab.eos]))


class SequencePairs(Sequence[HistoryTarget]):
    """将动态样本适配为 (history, target)，训练和评估共用同一截取规则。"""
    def __init__(self, examples: Sequence[TargetExample]) -> None:
        """将带历史的目标记录适配为训练和评估共用的二元组序列。

        :param examples: 已按目标位置展开历史的样本视图。
        """
        self.examples = examples

    def __len__(self) -> int:
        """返回可访问的下一商品目标数。"""
        return len(self.examples)

    @overload
    def __getitem__(self, position: int) -> HistoryTarget: ...

    @overload
    def __getitem__(self, position: slice) -> list[HistoryTarget]: ...

    def __getitem__(self, position: Union[int, slice]) -> Union[HistoryTarget, list[HistoryTarget]]:
        """返回指定位置的历史和目标商品，切片访问时返回二元组列表。

        :param position: 单个样本下标或要展开的切片。
        """
        if isinstance(position, slice):
            return [self[i] for i in range(*position.indices(len(self)))]
        row = self.examples[position]
        return row['history'], row['target']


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
    max_history: int = 20,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
    catalog_file: Optional[FilePath] = None,
) -> tuple[dict[str, SequencePairs], Catalog, Manifest]:
    """加载完整序列和固定目标位置；历史长度由训练或 checkpoint 提供。

    :param directory: 保存样本清单及关联文件的目录。
    :param max_history: 可选，每个请求最多保留的最近历史商品数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :param catalog_file: 可选，与样本匹配的商品语义目录文件。
    :return: 各切分的历史目标对视图、商品语义目录及准备清单。
    """
    integer(max_history, '历史长度', 1)
    splits, sequences, manifest = load_sequence_samples(
        directory, 'sid_next_item', split_files=split_files, sequences_file=sequences_file)
    catalog = Catalog.load(catalog_file or Path(directory) / 'catalog.json')
    meta = manifest['metadata']
    if meta['catalog_fingerprint'] != catalog.fingerprint:
        raise ValueError('准备样本与 SID 目录指纹不一致')
    examples = {}
    for split, references in cast(dict[str, list[TargetReference]], splits).items():
        view = IndexedExamples[TargetExample](references, sequences, max_history)
        examples[split] = SequencePairs(view)
    return examples, catalog, manifest
