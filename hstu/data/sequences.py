"""排序与召回共用的历史序列和目标引用加载。"""
from typing import Optional, Union, cast

from common.schema import FilePath, Manifest, SplitFiles
from common.sequences import IndexedExamples, load_sequence_samples
from common.validation import integer
from hstu.data.events import ItemIndex
from hstu.data.schema import ClickReference, RankingReference


def load_examples(
    directory: FilePath,
    task: str,
    max_history: int,
    *,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> tuple[dict[str, IndexedExamples], ItemIndex, Manifest]:
    """读取已准备的序列和目标索引；按需截取历史。

    :param directory: 保存样本清单及关联文件的目录。
    :param task: 数据或权重所属的任务标识。
    :param max_history: 最多保留的最近历史事件数，不含当前候选。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 各切分的惰性样本视图、商品索引和准备清单。
    """
    integer(max_history, '历史长度', 1)
    splits, sequences, manifest = load_sequence_samples(
        directory, task, split_files=split_files, sequences_file=sequences_file)
    meta = manifest['metadata']
    index = ItemIndex(meta['item_ids'])
    references = cast(dict[str, list[Union[ClickReference, RankingReference]]], splits)
    return {split: IndexedExamples(rows, sequences, max_history) for split, rows in references.items()}, index, manifest
