"""将准备好的请求样本转换为候选张量。"""
from collections.abc import Sequence
from typing import Optional

import torch
from torch.utils.data import Dataset

from common.schema import FilePath, JsonRow, SplitFiles
from hstu.data.events import ItemIndex
from hstu.data.schema import CandidateRow
from hstu.data.sequences import load_examples
from hstu.inputs import collate_examples as collate_examples


class RankingDataset(Dataset):
    """每行对应一个候选，保留请求编号用于分组评估。"""
    def __init__(self, examples: Sequence[JsonRow]) -> None:
        self.rows = examples

    def __len__(self) -> int:
        """返回展开后的候选样本数，供 DataLoader 确定迭代范围。"""
        return len(self.rows)

    def __getitem__(self, index: int) -> CandidateRow:
        """按位置返回一个候选样本字典；张量尚未补齐批次长度。

        :param index: 展平后的候选下标，不是商品 ID。
        """
        row = self.rows[index]
        return CandidateRow(item_ids=torch.tensor(row['item_ids']), actions=torch.tensor(row['actions']),
                            timestamps=torch.tensor(row['timestamps']), labels=torch.tensor(row['labels'], dtype=torch.float32),
                            mask=torch.tensor(row['mask']), request_id=row['request_id'], item_id=row['item_id'])


def load_data(
    directory: FilePath,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, RankingDataset], ItemIndex, JsonRow]:
    """读取候选级样本，将已编码的历史转为张量。

    :param directory: 保存输入配置及关联文件的目录。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 按切分组织的候选数据集、商品索引和输入配置。
    """
    examples, index, config = load_examples(directory, split_files)
    datasets = {split: RankingDataset(rows) for split, rows in examples.items()}
    return datasets, index, config
