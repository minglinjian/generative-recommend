"""曝光排序准备：固定请求归属与成熟标签，每个候选一条样本。"""

import numpy as np

from common.cli import HSTU_EVENTS, parser_for
from common.samples import Split, save_samples
from common.schema import FilePath, Manifest
from common.sequences import DEFAULT_HISTORY, STORAGE, add_history_limit, slice_history
from hstu.data import RANKING_TASK
from hstu.data.checks import validate_references
from hstu.data.cli import add_event_files
from common.ranking import ACTIONS
from hstu.data.events import EventLog, ItemIndex
from hstu.inputs import encode_candidate
from .dataset import RankingDataset


def fit_baseline(dataset: RankingDataset, index: ItemIndex, strength: float = 10.) -> list[list[float]]:
    """用训练集成熟标签估计每个 Item 的三目标反馈率，返回 [Item 数,3] 概率列表。

    行顺序与 index.item_ids 一致；调用方只能传训练集，不能用验证/测试拟合。
    全局率用 Laplace 平滑，Item 率再按 strength 个先验样本向全局率收缩，
    使曝光少或没有成熟标签的 Item 仍有稳定预测。

    :param dataset: 仅限训练切分的数据集，避免将留出数据用于统计。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param strength: 可选，向全局发生率收缩的先验强度，越大越依赖全局统计。
    """
    positive = np.zeros((len(index.item_ids), len(ACTIONS)))
    counts = np.zeros_like(positive)
    for row in dataset.rows:
        slot = index.encode(row['item_id']) - 1
        mask = np.asarray(row['mask'])
        positive[slot] += np.asarray(row['labels']) * mask
        counts[slot] += mask
    global_rate = (positive.sum(0) + 1) / (counts.sum(0) + 2)
    return ((positive + strength * global_rate) / (counts + strength)).tolist()


def prepare(
    output_dir: FilePath,
    *,
    items: FilePath,
    requests: FilePath,
    feedback: FilePath,
    meta_file: FilePath,
    max_history: int = DEFAULT_HISTORY,
) -> Manifest:
    """从原始曝光反馈生成候选级排序样本。

    :param max_history: 每条样本保存的最近历史上限。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param items: 商品文件路径。
    :param requests: 记录候选商品和曝光时间的请求日志路径。
    :param feedback: 记录曝光后行为及时间的反馈日志路径。
    :param meta_file: 记录观察窗口与切分边界的清单路径。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    log = EventLog.load(items=items, requests=requests, feedback=feedback, meta_file=meta_file)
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
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
