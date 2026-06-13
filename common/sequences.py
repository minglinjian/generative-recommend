"""完整序列只存一次；目标索引固定，历史窗口在读取时生成。"""
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, TypeVar, Union, cast, overload

from common.json_io import fingerprint, read_lines, write_lines
from common.samples import load_samples, save_samples
from common.schema import FilePath, HistoryReference, JsonRow, Manifest, SplitFiles
from common.validation import integer

T = TypeVar('T')
Example = TypeVar('Example', bound=Mapping[str, object])


STORAGE = 'indexed_sequences_v1'


def slice_history(sequence: list[T], history_end: int, max_history: int) -> list[T]:
    """截取半开区间 [max(0, end-max_history), end)，不包含 end 位置。

    时间序列调用方须先确定严格早于目标时刻的 end；此函数只按位置切片。
    可直接用于测试，返回可序列化列表，不修改原序列。

    :param sequence: 按时间排列的单个用户的完整序列。
    :param history_end: 历史窗口的右边界，取值为此前的元素数，不包含该位置。
    :param max_history: 最多截取的历史元素数，以原序列中的记录为单位。
    """
    integer(max_history, '历史长度', 1)
    return sequence[max(0, history_end - max_history):history_end]


def build_sample(
    reference: HistoryReference,
    sequences: Mapping[int, list[T]],
    max_history: int,
) -> JsonRow:
    """将固定目标引用展开为含 history 的调试样本；Dataset 与导出共用。

    :param reference: 记录用户 ID、历史右边界和固定目标的样本引用。
    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param max_history: 最多截取的历史元素数，以原序列中的记录为单位。
    """
    return dict(reference, history=slice_history(
        sequences[reference['user_id']], reference['history_end'], max_history))


class IndexedExamples(Sequence[Example]):
    """只持有序列和目标引用，访问单条记录时才创建历史窗口。

    Example 表示各任务在引用上增加 history 后的记录类型。
    """
    def __init__(
        self,
        references: Sequence[HistoryReference],
        sequences: Mapping[int, list[T]],
        max_history: int,
    ) -> None:
        """保存目标引用和用户序列，访问单条样本时再截取历史。

        :param references: 按样本顺序排列的目标引用，尚未展开历史。
        :param sequences: 从用户 ID 到完整有序序列的映射。
        :param max_history: 最多截取的历史元素数，以原序列中的记录为单位。
        """
        integer(max_history, '历史长度', 1)
        self.references, self.sequences, self.max_history = references, sequences, max_history

    def __len__(self) -> int:
        """返回固定目标引用的数量。"""
        return len(self.references)

    @overload
    def __getitem__(self, position: int) -> Example: ...

    @overload
    def __getitem__(self, position: slice) -> list[Example]: ...

    def __getitem__(self, position: Union[int, slice]) -> Union[Example, list[Example]]:
        """展开指定目标的历史，切片访问时按原顺序返回样本列表。

        :param position: 单个样本下标或要展开的切片。
        """
        if isinstance(position, slice):
            return [self[i] for i in range(*position.indices(len(self)))]
        return cast(Example, build_sample(self.references[position], self.sequences, self.max_history))


def export_samples(examples: Sequence[Mapping[str, object]], path: FilePath, limit: Optional[int] = None) -> int:
    """将动态样本导出为 JSON Lines TXT；默认全量，可限制条数，拒绝覆盖文件。

    examples 为 IndexedExamples（如 dataset.examples）；不写训练清单，文件仅用于调试。

    :param examples: 可按位置访问的已展开样本视图。
    :param path: 导出文件路径，必须尚不存在。
    :param limit: 最多导出的样本数，省略时导出全部。
    """
    if limit is not None:
        integer(limit, '导出条数', 1)
    count = len(examples) if limit is None else min(limit, len(examples))
    write_lines(path, (examples[i] for i in range(count)))
    return count


def save_sequence_samples(
    directory: FilePath,
    task: str,
    splits: Mapping[str, Sequence[HistoryReference]],
    sequences: Mapping[int, list[T]],
    metadata: Mapping[str, Any],
    write_assets: Optional[Callable[[Path], None]] = None,
) -> Manifest:
    """在同一输出锁内保存序列、三路目标引用和绑定两者的清单。

    :param directory: 保存样本清单及关联文件的目录。
    :param task: 数据或权重所属的任务标识。
    :param splits: 按切分名称组织的样本记录。
    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param metadata: 写入清单的任务配置、数据来源与关联指纹。
    :param write_assets: 可选，在输出目录锁内写入关联文件的回调，接收目录路径。
    :return: 同时绑定完整序列和固定目标引用的清单。
    """
    rows = [dict(user_id=user, sequence=sequence) for user, sequence in sorted(sequences.items())]
    metadata = dict(metadata, storage=STORAGE, sequences_count=len(rows),
                    sequences_fingerprint=fingerprint(rows))

    def assets(path: Path) -> None:
        """在准备目录中写入完整用户序列，并执行调用方提供的附加写入操作。

        :param path: 已由样本写入流程独占的目标目录。
        """
        write_lines(path / 'sequences.txt', rows)
        if write_assets is not None:
            write_assets(path)

    return save_samples(directory, task, splits, metadata, write_assets=assets)


def load_sequence_samples(
    directory: FilePath,
    task: str,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> tuple[dict[str, list[JsonRow]], dict[int, list[Any]], Manifest]:
    """读取完整序列，按用户 ID 建立索引，目标引用保持原始顺序。

    :param directory: 保存样本清单及关联文件的目录。
    :param task: 数据或权重所属的任务标识。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 分切分的目标引用、按用户索引的完整序列和清单。
    """
    splits, manifest = load_samples(directory, task, split_files=split_files)
    meta = manifest['metadata']
    if meta.get('storage') != STORAGE:
        raise ValueError('需要完整序列与目标索引格式，请重新准备数据')
    rows = read_lines(sequences_file or Path(directory) / 'sequences.txt')
    sequences = {row['user_id']: row['sequence'] for row in rows}
    return splits, sequences, manifest
