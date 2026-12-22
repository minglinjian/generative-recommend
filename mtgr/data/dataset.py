"""每个样本为一个用户窗口；共享静态历史与实时事件，保留候选的请求身份。"""
from collections.abc import Mapping, Sequence
from typing import Optional, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from common.schema import FilePath, JsonRow, SplitFiles
from hstu.data.events import ItemIndex
from hstu.data.sequences import load_examples
from mtgr.schema import (
    WindowInputs,
    WindowSample,
    WindowTensors,
    WindowToken,
)

MODEL_INPUTS = tuple(WindowInputs.__annotations__)


class WindowDataset(Dataset):
    """每行是已编码的完整用户窗口。"""
    def __init__(self, windows: list[WindowSample], max_tokens: Optional[int] = None) -> None:
        self.windows = windows
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, position: int) -> WindowTensors:
        tokens = self.windows[position]['tokens']
        if self.max_tokens is not None and len(tokens) > self.max_tokens:
            raise ValueError('用户窗口超过 max_tokens，请减小准备窗口或增大模型 Token 上限')
        return _tensorize_window(tokens)


def _tensorize_window(tokens: Sequence[WindowToken]) -> WindowTensors:
    """将逐个 Token 的记录转为按字段存储的张量，首维为窗口长度。

    :param tokens: 同一窗口内按语义组构造的 Token 记录。
    """
    records: Sequence[Mapping[str, object]] = tokens
    tensors = {}
    for field in tokens[0]:
        if field == 'mask':
            dtype = torch.bool
        elif field in ('numerics', 'labels'):
            dtype = torch.float32
        else:
            dtype = torch.long
        values = [token[field] for token in records]
        tensors[field] = torch.tensor(values, dtype=dtype)
    return cast(WindowTensors, tensors)


def collate_windows(rows: Sequence[WindowTensors]) -> WindowTensors:
    """按字段右侧补零，得到 [批量, 批内最大窗口长度, ...]，保留特征和任务维度。

    补齐位置的 groups 为 0，训练时只选择 TARGET，再按 mask 筛选成熟标签。

    :param rows: 未补齐的用户窗口，字段与窗口张量协议一致。
    """
    records = cast(Sequence[Mapping[str, Tensor]], rows)
    batch = {}
    for field in rows[0]:
        sequences = [row[field] for row in records]
        batch[field] = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=0,
        )
    return cast(WindowTensors, batch)


def load_data(
    directory: FilePath,
    max_tokens: int = 512,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, WindowDataset], ItemIndex, JsonRow]:
    """按准备好的用户窗口组织各切分的请求和历史。

    :param directory: 保存输入配置及关联文件的目录。
    :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 窗口数据集映射、商品索引和模型输入配置。
    """
    examples, index, config = load_examples(directory, split_files)
    datasets = {split: WindowDataset(cast(list[WindowSample], rows), max_tokens)
                for split, rows in examples.items()}
    return datasets, index, config
