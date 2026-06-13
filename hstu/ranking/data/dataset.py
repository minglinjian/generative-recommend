"""将准备好的请求样本转换为候选张量。"""
from collections.abc import Sequence
from typing import Optional, TypedDict, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from common.schema import FilePath, Manifest, SplitFiles
from common.sequences import IndexedExamples
from common.validation import integer
from hstu.data import RANKING_TASK
from hstu.data.events import ItemIndex
from hstu.data.schema import CandidateRow, RankingExample, RankingReference
from hstu.data.sequences import load_examples
from hstu.inputs import collate_examples as collate_examples
from hstu.inputs import encode_candidate


class CandidateReference(TypedDict):
    position: int
    labels: Tensor
    mask: Tensor
    request_id: int
    item_id: int


class RankingDataset(Dataset):
    """把请求级样本展平成候选级训练样本；同一请求的候选不拼进同一序列。"""
    def __init__(self, examples: Sequence[RankingExample], index: ItemIndex, max_history: int) -> None:
        """接收准备阶段落盘的请求及 ItemIndex，只展开候选引用，访问时才构建序列。

        内存只保存候选位置、[3] 标签/掩码和外部 ID；历史张量在取样时生成。

        :param examples: 按请求组织的排序样本，支持惰性历史视图。
        :param index: 将外部商品 ID 映射到模型内部索引的商品表。
        :param max_history: 最多保留的最近历史事件数，不含当前候选。
        """
        integer(max_history, '历史长度', 1)
        self.examples, self.index, self.max_history = examples, index, max_history
        self.rows: list[CandidateReference] = []
        requests = (cast(Sequence[RankingReference], examples.references)
                    if isinstance(examples, IndexedExamples) else examples)
        for position, request in enumerate(requests):
            for i, item in enumerate(request['candidates']):
                row = CandidateReference(
                    position=position,
                    labels=torch.tensor(request['labels'][i], dtype=torch.float32),
                    mask=torch.tensor(request['mask'][i], dtype=torch.bool),
                    request_id=request['request_id'],
                    item_id=item,
                )
                self.rows.append(row)

    def __len__(self) -> int:
        """返回展开后的候选样本数，供 DataLoader 确定迭代范围。"""
        return len(self.rows)

    def __getitem__(self, index: int) -> CandidateRow:
        """按位置返回一个候选样本字典；张量尚未补齐批次长度。

        :param index: 展平后的候选下标，不是商品 ID。
        """
        row = self.rows[index]
        request = self.examples[row['position']]
        encoded = encode_candidate(request['history'], row['item_id'], request['timestamp'],
                                   self.index, self.max_history)
        return CandidateRow(**encoded, labels=row['labels'], mask=row['mask'],
                    request_id=row['request_id'], item_id=row['item_id'])


def load_data(
    directory: FilePath,
    max_history: int = 20,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> tuple[dict[str, RankingDataset], ItemIndex, Manifest]:
    """读取固定请求引用；历史按训练参数在 __getitem__ 时截取并编码。

    :param directory: 保存样本清单及关联文件的目录。
    :param max_history: 可选，最多保留的最近历史事件数，不含当前候选。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 按切分组织的候选数据集、商品索引和准备清单。
    """
    examples, index, manifest = load_examples(
        directory, RANKING_TASK, max_history, split_files=split_files, sequences_file=sequences_file)
    datasets = {s: RankingDataset(rows, index, max_history) for s, rows in examples.items()}
    return datasets, index, manifest
