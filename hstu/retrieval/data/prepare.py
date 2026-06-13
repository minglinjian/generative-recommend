"""下一次点击准备：目标按点击时间切分，历史不含同秒事件。"""
import bisect
from typing import Optional

from common.cli import HSTU_EVENTS, parser_for
from common.samples import Split
from common.schema import FilePath, Manifest
from common.sequences import IndexedExamples, save_sequence_samples
from hstu.data import RETRIEVAL_TASK
from hstu.data.checks import validate_references
from hstu.data.cli import add_event_files
from hstu.data.events import EventLog
from hstu.data.schema import ClickExample, ClickReference


def click_references(log: EventLog, split: str) -> list[ClickReference]:
    """固定每个点击的位置和严格历史截止位置，同秒点击共享历史边界。

    :param log: 已关联曝光与反馈并建立用户历史索引的事件日志。
    :param split: 要读取的固定切分名称。
    """
    bounds = {
        Split.TRAIN: (0, log.meta['train_end']),
        Split.VALIDATION: (log.meta['train_end'], log.meta['validation_end']),
        Split.TEST: (log.meta['validation_end'], log.meta['observed_until'] + 1),
    }
    if split not in bounds:
        raise ValueError('切分必须为 train、validation 或 test')
    begin, end = bounds[split]
    rows: list[ClickReference] = []
    for user, events in sorted(log.histories.items()):
        for position, event in enumerate(events):
            if event['action'] != 'click' or not begin <= event['timestamp'] < end:
                continue
            stop = bisect.bisect_left(log.history_times[user], event['timestamp'])
            rows.append(dict(user_id=user, timestamp=event['timestamp'], request_id=event['request_id'],
                             position=position, history_end=stop, target=event['item_id']))
    return rows


def click_examples(log: EventLog, split: str, max_history: int) -> list[ClickExample]:
    """按指定历史长度展开点击样本，供测试和调试调用。

    :param log: 已关联曝光与反馈并建立用户历史索引的事件日志。
    :param split: 要读取的固定切分名称。
    :param max_history: 最多保留的最近历史事件数，不含当前候选。
    """
    return list(IndexedExamples(click_references(log, split), log.histories, max_history))


def prepare(
    source_dir: Optional[FilePath],
    output_dir: FilePath,
    *,
    items: Optional[FilePath] = None,
    requests: Optional[FilePath] = None,
    feedback: Optional[FilePath] = None,
    meta_file: Optional[FilePath] = None,
) -> Manifest:
    """保存完整用户事件序列及按点击时间划分的目标引用。

    :param source_dir: 原始曝光日志目录，逐项提供文件路径时可省略。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param items: 可选，商品文件路径。
    :param requests: 可选，记录候选商品和曝光时间的请求日志路径。
    :param feedback: 可选，记录曝光后行为及时间的反馈日志路径。
    :param meta_file: 可选，记录观察窗口与切分边界的清单路径。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    log = EventLog.load(source_dir, items=items, requests=requests, feedback=feedback, meta_file=meta_file)
    splits = {s: click_references(log, s) for s in Split.ALL}
    validate_references(splits, log, retrieval=True)
    return save_sequence_samples(output_dir, RETRIEVAL_TASK, splits, log.histories,
                        dict(item_ids=log.index.item_ids, event_meta=log.meta,
                             source_fingerprint=log.fingerprint, split_rule='click_time_strict_history'))


def main() -> None:
    """解析命令行选项，准备 HSTU 下一次点击 TXT 样本。"""
    parser = parser_for('准备 HSTU 下一次点击 TXT 样本')
    add_event_files(parser, HSTU_EVENTS)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    prepare(source_dir=None, **vars(parser.parse_args()))


if __name__ == '__main__':
    main()
