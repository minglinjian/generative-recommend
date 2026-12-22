"""准备阶段按目标时间截取历史，训练只读取独立样本。"""
from argparse import ArgumentParser
from collections.abc import Mapping
from typing import TypeVar

from common.schema import HistoryReference, JsonRow
from common.validation import integer

T = TypeVar('T')
STORAGE = 'prepared_examples_v2'
DEFAULT_HISTORY = 20


def add_history_limit(parser: ArgumentParser) -> None:
    parser.add_argument('--max-history', type=int, default=DEFAULT_HISTORY,
                        help='每条样本最多保存的最近历史数，MTGR 仅限制静态历史')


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
    """将固定目标引用展开为含 history 的离线样本。

    :param reference: 记录用户 ID、历史右边界和固定目标的样本引用。
    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param max_history: 最多截取的历史元素数，以原序列中的记录为单位。
    """
    return dict(reference, history=slice_history(
        sequences[reference['user_id']], reference['history_end'], max_history))
