"""统一的可读样本产物：三份 JSON Lines TXT 与版本、参数、内容指纹。"""
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, cast

from common.json_io import fingerprint, read_lines, write_lines
from common.runtime import reserve_output_dir
from common.schema import FilePath, JsonRow, Manifest, SplitFiles


INPUT_CONFIG = 'config.txt'


class Split:
    """切分名直接用作文件名和清单键，保持原生字符串及固定遍历顺序。"""
    TRAIN = 'train'
    VALIDATION = 'validation'
    TEST = 'test'
    FIT = (TRAIN, VALIDATION)
    ALL = (*FIT, TEST)


def save_samples(
    directory: FilePath,
    task: str,
    splits: Mapping[str, Sequence[Mapping[str, object]]],
    metadata: Mapping[str, Any],
    write_assets: Optional[Callable[[Path], None]] = None,
    *, input_config: Optional[Mapping[str, object]] = None,
) -> Manifest:
    """准备阶段独占写入；write_assets 在锁内写附属目录/商品库，meta 最后写入。

    :param directory: 保存样本清单及关联文件的目录。
    :param task: 数据或权重所属的任务标识。
    :param splits: 按切分名称组织的样本记录。
    :param metadata: 写入清单的任务配置、数据来源与关联指纹。
    :param input_config: 模型需要的词表或特征参数，与离线检查清单分开保存。
    :param write_assets: 可选，在输出目录锁内写入关联文件的回调，接收目录路径。
    :return: 含任务版本、各切分条数和内容指纹的清单。
    """
    if set(splits) != set(Split.ALL) or any(not splits[s] for s in Split.ALL):
        raise ValueError('必须提供非空 train、validation、test 样本')
    manifest: Manifest = dict(
        version=1,
        task=task,
        metadata=metadata,
        counts={s: len(splits[s]) for s in Split.ALL},
        fingerprints={s: fingerprint(splits[s]) for s in Split.ALL},
    )
    directory = Path(directory)
    with reserve_output_dir(directory):
        for split in Split.ALL:
            write_lines(directory / f'{split}.txt', splits[split])
        if input_config is not None:
            write_lines(directory / INPUT_CONFIG, [input_config])
        if write_assets is not None:
            write_assets(directory)
        write_lines(directory / 'meta.txt', [manifest])
    return manifest


def load_samples(
    directory: FilePath,
    task: str,
    *,
    split_files: Optional[SplitFiles] = None,
) -> tuple[dict[str, list[JsonRow]], Manifest]:
    """读取指定切分。省略文件映射时读取目录下的全部切分。

    :param directory: 保存样本清单及关联文件的目录。
    :param task: 数据或权重所属的任务标识。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :return: 各切分的原始记录列表及原始清单。
    """
    directory = Path(directory)
    manifest, = read_lines(directory / 'meta.txt')
    if manifest['version'] != 1 or manifest['task'] != task:
        raise ValueError('样本任务或版本不匹配')
    files = split_files if split_files is not None else {s: directory / f'{s}.txt' for s in Split.ALL}
    return {split: read_lines(path) for split, path in files.items()}, cast(Manifest, manifest)


def training_files(directory: FilePath, files: Optional[SplitFiles]) -> SplitFiles:
    """训练和选模只打开这两个切分，独立评估另行指定文件。"""
    return {s: files[s] if files is not None else Path(directory) / f'{s}.txt' for s in Split.FIT}


def load_inputs(directory: FilePath, files: Optional[SplitFiles]) -> tuple[dict[str, list[JsonRow]], JsonRow]:
    """读取模型输入及其配置，不加载离线清单。"""
    paths = files if files is not None else {s: Path(directory) / f'{s}.txt' for s in Split.ALL}
    config, = read_lines(Path(directory) / INPUT_CONFIG)
    return {name: read_lines(path) for name, path in paths.items()}, config
