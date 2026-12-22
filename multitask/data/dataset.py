"""读取多任务样本。"""
from typing import Optional, cast

import torch
from torch.utils.data import TensorDataset

from common.samples import load_inputs
from common.schema import FilePath, JsonRow, SplitFiles

from .schema import TaskSample


def load_data(
    directory: FilePath,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, TensorDataset], JsonRow]:
    """按切分把特征和目标转换为浮点张量。

    :param directory: 保存输入配置及关联文件的目录。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 按切分名组织的数据集和输入配置，每个样本为特征、目标二元组。
    """
    splits, config = load_inputs(directory, split_files)
    datasets = {}
    for split, rows in cast(dict[str, list[TaskSample]], splits).items():
        x = torch.tensor([row['features'] for row in rows], dtype=torch.float32)
        y = torch.tensor([row['targets'] for row in rows], dtype=torch.float32)
        datasets[split] = TensorDataset(x, y)
    return datasets, config
