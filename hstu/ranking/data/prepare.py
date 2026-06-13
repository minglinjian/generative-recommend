"""曝光排序准备：固定请求归属与成熟标签，完整用户序列单独存储。"""
from typing import Optional

from common.cli import HSTU_EVENTS, parser_for
from common.samples import Split
from common.schema import FilePath, Manifest
from common.sequences import save_sequence_samples
from hstu.data import RANKING_TASK
from hstu.data.checks import validate_references
from hstu.data.cli import add_event_files
from hstu.data.events import EventLog


def prepare(
    source_dir: Optional[FilePath],
    output_dir: FilePath,
    *,
    items: Optional[FilePath] = None,
    requests: Optional[FilePath] = None,
    feedback: Optional[FilePath] = None,
    meta_file: Optional[FilePath] = None,
) -> Manifest:
    """从原始曝光反馈保存完整序列和三路请求引用。

    :param source_dir: 原始曝光日志目录，逐项提供文件路径时可省略。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param items: 可选，商品文件路径。
    :param requests: 可选，记录候选商品和曝光时间的请求日志路径。
    :param feedback: 可选，记录曝光后行为及时间的反馈日志路径。
    :param meta_file: 可选，记录观察窗口与切分边界的清单路径。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    log = EventLog.load(source_dir, items=items, requests=requests, feedback=feedback, meta_file=meta_file)
    splits = {s: log.references(s) for s in Split.ALL}
    validate_references(splits, log, retrieval=False)
    return save_sequence_samples(output_dir, RANKING_TASK, splits, log.histories,
                        dict(item_ids=log.index.item_ids, event_meta=log.meta,
                             source_fingerprint=log.fingerprint, split_rule='request_time_with_mature_labels'))


def main() -> None:
    """解析命令行选项，准备 HSTU 排序 TXT 样本。"""
    parser = parser_for('准备 HSTU 排序 TXT 样本')
    add_event_files(parser, HSTU_EVENTS)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    prepare(source_dir=None, **vars(parser.parse_args()))


if __name__ == '__main__':
    main()
