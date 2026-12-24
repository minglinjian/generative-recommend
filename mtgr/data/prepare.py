"""按曝光时点计算特征，分切分保存完整用户窗口。"""
import bisect
import math
from collections.abc import Sequence
from typing import Union, cast

import torch

from common.cli import MTGR, parser_for
from common.json_io import fingerprint, read_lines
from common.samples import Split, save_samples
from common.schema import FilePath, Manifest
from common.sequences import DEFAULT_HISTORY, STORAGE, add_history_limit
from common.validation import integer
from hstu.data.checks import validate_references
from hstu.data.cli import add_event_files
from common.ranking import ACTIONS
from hstu.data.events import EventLog
from hstu.data.schema import Event
from .windows import WindowBuilder
from .dataset import WindowDataset
from mtgr.features import fit_features
from mtgr.schema import (
    TASK,
    FeatureSchema,
    NumericFeatures,
    Product,
    WindowReference,
    WindowRequest,
)

DAY = 86400


def validate_items(items: Sequence[Product]) -> None:
    """当前商品属性为不可变快照；时变价格/类别需上游按历史时点适配。

    :param items: 含类别编号与原始价格的商品属性记录。
    """
    for row in items:
        integer(row['category'], '商品类别', 0)
        price = row['price']
        if type(price) not in (int, float) or not math.isfinite(price) or price <= 0:
            raise ValueError('商品 price 必须为有限正数')


def target_features(history: Sequence[Event], item: int, timestamp: int, price: float) -> list[float]:
    """从严格早于曝光的事件生成上下文及交叉统计，不使用本次标签。

    五维依次为 UTC 日内时间 sin/cos、用户商品曝光/点击次数 log1p、价格 log1p。

    :param history: 请求前严格可见的全部历史事件。
    :param item: 商品的外部 ID。
    :param timestamp: 当前请求或事件发生的时间，单位为秒。
    :param price: 商品原始价格，取对数前须为正数。
    """
    angle = 2 * math.pi * (timestamp % DAY) / DAY
    exposure = sum(event['item_id'] == item and event['action'] == 'exposure' for event in history)
    clicks = sum(event['item_id'] == item and event['action'] == 'click' for event in history)
    return list(NumericFeatures(time_sin=math.sin(angle), time_cos=math.cos(angle),
                          exposure_count=math.log1p(exposure), click_count=math.log1p(clicks),
                          price=math.log1p(price)))


def validate_request_features(row: Union[WindowReference, WindowRequest]) -> None:
    """候选按位置取特征，准备时先验证数量和维度，避免训练时才发现错位。

    :param row: 含用户统计、候选商品及逐项数值特征的请求。
    """
    request_id = row['request_id']
    profile = row['profile']
    features = row['features']
    if not isinstance(profile, list) or len(profile) != len(FeatureSchema.PROFILE_FIELDS):
        raise ValueError(f'请求 {request_id} 的用户统计维度与特征协议不一致')
    if not isinstance(features, list) or len(features) != len(row['candidates']):
        raise ValueError(f'请求 {request_id} 的候选特征数量与候选商品数量不一致')
    for position, feature in enumerate(features):
        if not isinstance(feature, list) or len(feature) != FeatureSchema.NUMERIC_DIM:
            raise ValueError(f'请求 {request_id} 的候选下标 {position} 数值特征维度与协议不一致')

    # JSON 数值可能在 Python 中有限，转成训练使用的 float32 时却溢出。
    limit = torch.finfo(torch.float32).max
    for vector in [profile, *features]:
        for value in vector:
            # 严格区分数字和布尔值，避免 True 被当作 1。
            if type(value) not in (int, float) or not -limit <= value <= limit:
                raise ValueError(f'请求 {request_id} 的特征必须为 float32 范围内的有限数值')


def fit_baseline(dataset: WindowDataset) -> list[float]:
    """仅用训练曝光拟合三目标常量发生率，拉普拉斯平滑避免 0/1 概率。

    :param dataset: 仅限训练切分的数据集，避免将留出数据用于统计。
    """
    positives, counts = torch.zeros(len(ACTIONS)), torch.zeros(len(ACTIONS))
    for position in range(len(dataset)):
        row = dataset[position]
        positives += (row['labels'] * row['mask']).sum(0)
        counts += row['mask'].sum(0)
    if (counts == 0).any():
        raise ValueError('训练集每个目标都需要成熟标签')
    return ((positives + 1) / (counts + 2)).tolist()


def prepare(
    output_dir: FilePath,
    window_seconds: int = DAY,
    *,
    items: FilePath,
    requests: FilePath,
    feedback: FilePath,
    meta_file: FilePath,
    max_history: int = DEFAULT_HISTORY,
) -> Manifest:
    """导入 HSTU 兼容日志；items 额外需要 category/price，按 UTC 窗口聚合。

    分割边界可位于窗口内部：窗口起点仍相同，但绝不跨切分聚合目标。
    静态用户统计只使用窗口起点前事件，变化中的信息由实时 Token 提供。

    :param max_history: 每个窗口保存的静态历史上限。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param window_seconds: 可选，按用户聚合请求的固定时间窗口长度，单位为秒。
    :param items: 商品文件路径。
    :param requests: 记录候选商品和曝光时间的请求日志路径。
    :param feedback: 记录曝光后行为及时间的反馈日志路径。
    :param meta_file: 记录观察窗口与切分边界的清单路径。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    integer(window_seconds, '聚合窗口秒数', 1)
    log = EventLog.load(items=items, requests=requests, feedback=feedback, meta_file=meta_file)
    products = cast(list[Product], read_lines(items))
    validate_items(products)
    catalog = {row['item_id']: row for row in products}
    splits = {}
    for split in Split.ALL:
        references = cast(list[WindowReference], log.references(split))
        for row in references:
            start = row['timestamp'] // window_seconds * window_seconds
            events = log.histories[row['user_id']]
            static_end = bisect.bisect_left(log.history_times[row['user_id']], start)
            row['window_start'] = start
            row['profile'] = [math.log1p(sum(e['action'] == action for e in events[:static_end]))
                              for action in FeatureSchema.PROFILE_FIELDS]
            row['features'] = [target_features(events[:row['history_end']], item, row['timestamp'], catalog[item]['price'])
                               for item in row['candidates']]
            validate_request_features(row)
        splits[split] = references
    validate_references(splits, log, retrieval=False)
    windows = {split: WindowBuilder(rows, log.histories, log.index, products, max_history).build()
               for split, rows in splits.items()}
    training = WindowDataset(windows[Split.TRAIN])
    config = dict(item_ids=log.index.item_ids, items=products, max_history=max_history,
                  window_seconds=window_seconds, feature_version=FeatureSchema.VERSION,
                  item_fingerprint=fingerprint(products), feature_state=fit_features(training),
                  baseline=fit_baseline(training))
    return save_samples(output_dir, TASK, windows,
                        dict(storage=STORAGE, max_history=max_history, event_meta=log.meta,
                             item_ids=log.index.item_ids, items=products,
                             source_fingerprint=log.fingerprint, window_seconds=window_seconds,
                             feature_version=FeatureSchema.VERSION, item_fingerprint=fingerprint(products)),
                        input_config=config)


def main() -> None:
    """解析命令行选项，准备 MTGR 用户窗口数据和曝光时点特征。"""
    parser = parser_for('准备 MTGR 用户窗口数据和曝光时点特征')
    add_event_files(parser, MTGR / 'events')
    add_history_limit(parser)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--window-seconds', type=int, default=DAY, help='聚合用户请求的窗口长度（秒）')
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
