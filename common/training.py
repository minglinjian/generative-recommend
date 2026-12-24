"""离线训练共享的参数检查、批次采样和产物写入。选模指标和保存时机由各训练入口决定。"""
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union, cast

import torch
from torch.nn import Module
from torch.utils.data import DataLoader, Dataset

from common.runtime import write_json
from common.validation import integer


def validate_training_options(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    threads: int,
) -> None:
    """训练开始前检查运行参数，模型与数据协议由各模块负责。

    :param epochs: 完整遍历训练集的轮数。
    :param batch_size: 单批最多处理的样本数，须为正整数。
    :param learning_rate: 优化器每步更新参数的学习率。
    :param seed: 控制随机初始化或抽样顺序的种子。
    :param threads: CPU 计算使用的线程数。
    """
    integer(epochs, '训练轮数', 1)
    integer(batch_size, '批量大小', 1)
    integer(threads, '线程数', 1)
    integer(seed, '随机种子', 0)
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('学习率须为有限正数')


def setup_training(epochs: int, batch_size: int, learning_rate: float, seed: int, threads: int) -> None:
    """校验训练参数，再设置 PyTorch 的线程数和随机种子。"""
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)


def training_loader(
    dataset: Union[Dataset, Sequence[Any]],
    batch_size: int,
    seed: int,
    collate_fn: Optional[Callable[..., Any]] = None,
) -> DataLoader:
    """洗牌使用独立随机数流，模型初始化或策略采样不会改变批次顺序。

    :param dataset: 按位置读取样本的数据集。
    :param batch_size: 单批最多处理的样本数，须为正整数。
    :param seed: 控制随机初始化或抽样顺序的种子。
    :param collate_fn: 将单条样本合并为批次的函数，省略时使用 PyTorch 默认组批规则。
    :return: 每轮按独立随机数流洗牌的数据加载器。
    """
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(cast(Dataset, dataset), batch_size=batch_size, shuffle=True,
                      generator=generator, collate_fn=collate_fn)


class TrainingOutput:
    """在已由 reserve_output_dir 独占的目录内记录一次实验。"""

    def __init__(self, directory: Path, **metadata: object) -> None:
        """绑定本次实验的输出目录和各轮共用的元数据。

        :param directory: 已由本次实验独占的输出目录。
        :param metadata: 每次保存权重时共同写入的关键字字段。
        """
        self.directory = directory
        self.best_path = directory / 'best.pt'
        self.metadata = metadata

    def log_epoch(self, **record: object) -> None:
        """每轮写完即关闭文件，中途失败时仍可读取已完成的轮次。

        :param record: 本轮要追加到训练日志的关键字字段。
        """
        with (self.directory / 'history.jsonl').open('a', encoding='utf-8') as history:
            history.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    def save_best(self, model: Module, **epoch_state: object) -> None:
        """固定的实验配置与本轮状态一同保存，权重转到 CPU 以便跨设备加载。

        :param model: 要保存当前参数和缓冲区的模型。
        :param epoch_state: 与最优模型一起保存的轮次、指标等关键字字段。
        """
        # 保存时切断计算图并把参数移到 CPU，使权重文件可以在不同设备上加载。
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        checkpoint = dict(self.metadata, model_state=weights, **epoch_state)
        torch.save(checkpoint, self.best_path)

    def write_summary(self, summary: Mapping[str, object]) -> None:
        """将最终实验摘要写入 summary.json，覆盖同名文件。

        :param summary: 要写入实验摘要的配置与最终指标。
        """
        write_json(self.directory / 'summary.json', summary)
