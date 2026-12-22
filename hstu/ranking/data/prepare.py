"""曝光排序准备：固定请求归属与成熟标签，每个候选一条样本。"""
from typing import Optional

from common.cli import HSTU_EVENTS, parser_for
from common.samples import Split, save_samples
from common.schema import FilePath, Manifest
from common.sequences import DEFAULT_HISTORY, STORAGE, add_history_limit, slice_history
from hstu.data import RANKING_TASK
from hstu.data.checks import validate_references
from hstu.data.cli import add_event_files
from hstu.data.events import EventLog
from hstu.inputs import encode_candidate
from hstu.ranking.evaluate import fit_baseline
from .dataset import RankingDataset


def prepare(
    source_dir: Optional[FilePath],
    output_dir: FilePath,
    *,
    items: Optional[FilePath] = None,
    requests: Optional[FilePath] = None,
    feedback: Optional[FilePath] = None,
    meta_file: Optional[FilePath] = None,
    max_history: int = DEFAULT_HISTORY,
) -> Manifest:
    """从原始曝光反馈生成候选级排序样本。

    :param source_dir: 原始曝光日志目录，逐项提供文件路径时可省略。
    :param max_history: 每条样本保存的最近历史上限。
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
    examples = {}
    for split, requests_in_split in splits.items():
        candidates = []
        for request in requests_in_split:
            history = slice_history(log.histories[request['user_id']], request['history_end'], max_history)
            for i, item in enumerate(request['candidates']):
                # 未成熟的曝光仍可成为后续历史，但不能单独产生训练梯度。
                if split == Split.TRAIN and not any(request['mask'][i]):
                    continue
                encoded = encode_candidate(history, item, request['timestamp'], log.index, max_history)
                candidates.append(dict(item_ids=encoded['item_ids'].tolist(), actions=encoded['actions'].tolist(),
                                       timestamps=encoded['timestamps'].tolist(), request_id=request['request_id'],
                                       item_id=item, labels=request['labels'][i], mask=request['mask'][i]))
        examples[split] = candidates
    baseline = fit_baseline(RankingDataset(examples[Split.TRAIN]), log.index)
    return save_samples(output_dir, RANKING_TASK, examples,
                        dict(storage=STORAGE, max_history=max_history,
                             item_ids=log.index.item_ids, event_meta=log.meta,
                             source_fingerprint=log.fingerprint, split_rule='request_time_with_mature_labels'),
                        input_config=dict(item_ids=log.index.item_ids, max_history=max_history, baseline=baseline))


def main() -> None:
    """解析命令行选项，准备 HSTU 排序 TXT 样本。"""
    parser = parser_for('准备 HSTU 排序 TXT 样本')
    add_event_files(parser, HSTU_EVENTS)
    add_history_limit(parser)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    prepare(source_dir=None, **vars(parser.parse_args()))


if __name__ == '__main__':
    main()
