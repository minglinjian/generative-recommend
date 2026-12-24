"""独立于模型的多行为曝光模拟：偏好、短期兴趣、随机探索和延迟反馈。"""
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import numpy as np

from common.cli import parser_for
from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.schema import FilePath
from common.validation import integer
from common.ranking import ACTIONS
from hstu.data.events import DEFAULT_WINDOWS
from hstu.data.schema import EventMetadata, Exposure, LoggedEvent

DAY = 86400


def generate(
    output_dir: FilePath,
    n_users: int = 32,
    n_items: int = 64,
    days: int = 60,
    candidates: int = 4,
    seed: int = 42,
    windows: Optional[Mapping[str, int]] = None,
) -> EventMetadata:
    """构造多用户曝光与延迟反馈，写入四份 TXT 并返回元信息字典。

    n_users/n_items/days/candidates 控制规模，每天每用户一个请求，候选全部曝光。
    seed 固定模拟随机性；windows 是三目标观察秒数，None 使用默认窗口。
    隐含偏好决定各行为概率，行为独立采样，超过日志结束时刻的反馈不写入。
    output_dir 必须为空；生成规则不读取 SID 或 HSTU 参数，仅用于工程验证。

    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param n_users: 可选，模拟用户数。
    :param n_items: 可选，模拟商品库的商品数量。
    :param days: 可选，模拟曝光的天数。
    :param candidates: 可选，每次请求同时曝光的不同商品数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param windows: 可选，从反馈行为到观察窗口秒数的映射。
    """
    for name, value in [('用户数', n_users), ('Item 数', n_items), ('天数', days), ('候选数', candidates)]:
        integer(value, name, 1)
    integer(seed, '种子', 0)
    if candidates > n_items or days < 40:
        raise ValueError('候选数不能超过 Item 数，模拟天数至少为 40')
    windows = dict(DEFAULT_WINDOWS if windows is None else windows)
    if set(windows) != set(ACTIONS):
        raise ValueError('必须配置三种目标窗口')
    for action in ACTIONS:
        integer(windows[action], '观察窗口', 1)
    if max(windows.values()) >= int(days * .2) * DAY:
        raise ValueError('测试时间段必须长于最大观察窗口')
    rng = np.random.default_rng(seed)
    categories = min(6, n_items)
    item_categories = rng.integers(0, categories, size=n_items)
    appeal = rng.normal(0, .6, n_items)
    preferences = rng.normal(0, 1, (n_users, categories))
    base = 1700000000
    end = base + days * DAY
    meta: EventMetadata = dict(
        version=1,
        windows=windows,
        train_end=base + int(days * 0.6) * DAY,
        validation_end=base + int(days * 0.8) * DAY,
        observed_until=end,
        generator=dict(seed=seed, n_users=n_users, n_items=n_items, days=days, candidates=candidates),
    )
    requests: list[Exposure] = []
    feedback: list[LoggedEvent] = []
    for day in range(days):
        for user in range(n_users):
            timestamp = base + day * DAY + int(rng.integers(0, DAY // 2))
            # 候选全体曝光且均匀抽取，避免将未曝光样本当作负例。
            chosen = rng.choice(n_items, size=candidates, replace=False).tolist()
            rid = len(requests)
            requests.append(dict(request_id=rid, user_id=user, timestamp=timestamp, candidates=chosen))
            short_interest = (user + day // 5) % categories
            for item in chosen:
                interest = preferences[user, item_categories[item]] + appeal[item]
                interest += .8 * (item_categories[item] == short_interest) + float(rng.normal(0, .25))
                for action, offset in zip(ACTIONS, (-.6, -1.8, -2.3)):
                    probability = 1 / (1 + math.exp(-(interest + offset)))
                    if rng.random() < probability:
                        delay = int(rng.integers(1, windows[action] + 1))
                        if timestamp + delay <= end:
                            feedback.append(dict(request_id=rid, item_id=item, action=action, timestamp=timestamp + delay))
    feedback.sort(key=lambda row: (row['timestamp'], row['request_id'], row['item_id'], row['action']))
    with reserve_output_dir(Path(output_dir)):
        write_lines(Path(output_dir) / 'items.txt', [dict(item_id=i, category=int(item_categories[i])) for i in range(n_items)])
        write_lines(Path(output_dir) / 'requests.txt', requests)
        write_lines(Path(output_dir) / 'feedback.txt', feedback)
        write_lines(Path(output_dir) / 'meta.txt', [meta])
    return meta


def main() -> None:
    """解析模拟数据规模与观察窗口，调用 generate，将新 TXT 数据写入指定空目录。"""
    parser = parser_for('生成可读 TXT 曝光与点击/收藏/购买反馈')
    parser.add_argument('--output-dir', required=True, help='新的数据目录')
    parser.add_argument('--n-users', type=int, default=32, help='用户数')
    parser.add_argument('--n-items', type=int, default=64, help='Item 数')
    parser.add_argument('--days', type=int, default=60, help='模拟天数，至少 40')
    parser.add_argument('--candidates', type=int, default=4, help='每次曝光候选数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--windows', type=int, nargs=len(ACTIONS), metavar=('点击秒', '收藏秒', '购买秒'),
                        help='三目标观察窗口，默认 3600、86400、604800')
    args = vars(parser.parse_args())
    if args['windows'] is not None:
        args['windows'] = dict(zip(ACTIONS, args['windows']))
    generate(**args)
    print('TXT 数据生成完成')


if __name__ == '__main__':
    main()
