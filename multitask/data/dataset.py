"""读取多任务样本。"""
from typing import cast

import torch
from torch.utils.data import TensorDataset

from common.samples import load_inputs
from common.schema import FilePath, JsonRow, SplitFiles

from .schema import TaskSample


def load_data(
    directory: FilePath,
    *,
    split_files: SplitFiles,
) -> tuple[dict[str, TensorDataset], JsonRow]:
    """按切分把特征和目标转换为浮点张量。

    :param directory: 保存输入配置及关联文件的目录。
    :param split_files: 按切分名称指定的样本文件路径。
    :return: 按切分名组织的数据集和输入配置，每个样本为特征、目标二元组。
    """
    splits, config = load_inputs(directory, split_files)
    datasets = {}
    for split, rows in cast(dict[str, list[TaskSample]], splits).items():
        x = torch.tensor([row['features'] for row in rows], dtype=torch.float32)
        y = torch.tensor([row['targets'] for row in rows], dtype=torch.float32)
        datasets[split] = TensorDataset(x, y)
    return datasets, config
