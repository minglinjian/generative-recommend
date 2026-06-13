"""训练和推理共享的设备选择与报告写入。"""

import json
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import Module

from common.schema import Checkpoint, FilePath


@contextmanager
def evaluation_mode(model: Module) -> Iterator[None]:
    """临时使用评估模式，保留调用方可能设置的混合子模块模式。

    :param model: 暂时切换到评估模式的模型，退出时恢复各子模块原有模式。
    """
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


@contextmanager
def reserve_output_dir(directory: Path) -> Iterator[None]:
    """原子占用输出目录，阻止并发实验将数据、权重和报告混写。

    :param directory: 需要独占的目录，须不存在或为空。
    """
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / '.output.lock'
    try:
        with marker.open('x', encoding='utf-8'):
            pass
    except FileExistsError as exc:
        raise ValueError("输出目录正被其他任务占用，请使用新目录") from exc
    try:
        if any(path != marker for path in directory.iterdir()):
            raise ValueError("输出目录非空，请使用新目录")
        yield
    finally:
        marker.unlink()


def resolve_device(name: str) -> torch.device:
    """校验设备名称与可用性，返回可供张量和模型使用的设备。

    :param name: 设备名称，可选 cpu、cuda 或 mps。
    :raises ValueError: 设备名称不受支持或当前环境无法使用该设备。
    """
    if name not in ('cpu', 'cuda', 'mps'):
        raise ValueError("设备必须为 cpu、cuda 或 mps")
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError("当前环境无法使用 CUDA")
    if name == 'mps' and not torch.backends.mps.is_available():
        raise ValueError("当前环境无法使用 MPS")
    return torch.device(name)


def write_json(path: Path, value: object) -> None:
    """将数据以缩进格式写入 UTF-8 JSON 文件，覆盖已有内容并拒绝非有限数值。

    :param path: 父目录已存在的目标文件路径。
    :param value: 可序列化且不含非有限浮点数的报告内容。
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_checkpoint(path: FilePath) -> Checkpoint:
    """仅加载 CPU 权重字典；损坏文件和非字典内容统一报告 ValueError。

    :param path: 要读取的文件路径。
    """
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except (EOFError, IndexError, pickle.UnpicklingError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError('无法读取 checkpoint，文件损坏或格式不受支持') from exc
    if not isinstance(state, dict):
        raise ValueError('checkpoint 必须为权重和配置字典')
    return state
