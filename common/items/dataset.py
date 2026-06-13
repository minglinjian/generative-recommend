"""读取已准备的商品向量 TXT，按切分构建张量。"""
from collections.abc import Sequence
from typing import Optional, cast

import torch

from common.schema import FilePath, ItemRow, ItemTensors, Manifest, SplitFiles


def load_items(path: FilePath) -> ItemTensors:
    """读取一行一个 item_id/embedding 的 TXT，按商品 ID 和向量的原始顺序构造张量。

    :param path: 要读取的文件路径。
    :return: 商品 ID 向量与按行对齐的浮点特征矩阵。
    """
    from common.json_io import read_lines
    return items_from_rows(cast(list[ItemRow], read_lines(path)))


def items_from_rows(rows: Sequence[ItemRow]) -> ItemTensors:
    """把可读商品行转为 ID 与 float32 向量。

    :param rows: 每条包含唯一商品 ID 和等长嵌入向量的记录。
    """
    ids = [row['item_id'] for row in rows]
    x = torch.tensor([row['embedding'] for row in rows], dtype=torch.float32)
    return dict(embeddings=x, item_ids=torch.tensor(ids))


def load_prepared_items(
    directory: FilePath,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, ItemTensors], Manifest]:
    """量化算法共享样本协议，按切分分别构建商品张量。

    :param directory: 保存样本清单及关联文件的目录。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 按切分名组织的商品张量与原始清单。
    """
    from common.samples import load_samples
    splits, manifest = load_samples(directory, 'item_quantization', split_files=split_files)
    parts = {s: items_from_rows(cast(list[ItemRow], rows)) for s, rows in splits.items()}
    return parts, manifest
