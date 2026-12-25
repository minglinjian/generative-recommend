"""随机曝光与延迟反馈，供排序和召回流程验证。"""
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Optional

from common.cli import parser_for
from common.json_io import write_lines
from common.runtime import reserve_output_dir
from common.schema import FilePath
from common.validation import integer
from common.ranking import ACTIONS
from hstu.data.events import DEFAULT_WINDOWS
from hstu.data.schema import EventMetadata, Exposure, LoggedEvent

DAY = 86400
ORIGIN = 1699920000  # UTC 零点，确保日内请求落入同一个自然日。
# 三种行为独立采样，保留点击多、购买少的差异。
RATES = dict(click=0.4, favorite=0.2, purchase=0.1)


def make_items(n_items: int) -> list[dict[str, int]]:
    """按商品编号轮流分配六个模拟类别。"""
    integer(n_items, 'Item 数', 1)
    return [dict(item_id=i, category=i % 6) for i in range(n_items)]


def generate(
    output_dir: FilePath,
    n_users: int = 32,
    n_items: int = 64,
    days: int = 60,
    candidates: int = 4,
    seed: int = 42,
    windows: Optional[Mapping[str, int]] = None,
) -> EventMetadata:
    """每天每用户一次请求，候选全部曝光，反馈延迟不超过各自的观察窗口。"""
    integer(days, '天数', 40)
    windows = DEFAULT_WINDOWS if windows is None else windows
    return generate_log(output_dir, make_items(n_items), n_users, days, candidates, seed, windows,
                        requests_per_day=1)


def generate_log(
    output_dir: FilePath,
    items: Sequence[Mapping[str, object]],
    n_users: int,
    days: int,
    candidates: int,
    seed: int,
    windows: Mapping[str, int],
    requests_per_day: int,
) -> EventMetadata:
    """在等长时段内各曝光一次，按实际时间写入日志，截断观察期后的反馈。"""
    n_items = len(items)
    for name, value in [('用户数', n_users), ('候选数', candidates)]:
        integer(value, name, 1)
    integer(seed, '种子', 0)
    if candidates > n_items:
        raise ValueError('候选数不能超过 Item 数')
    if set(windows) != set(ACTIONS):
        raise ValueError('必须配置三种目标窗口')
    for action in ACTIONS:
        integer(windows[action], '观察窗口', 1)
    steps = days * requests_per_day
    interval = DAY // requests_per_day
    if max(windows.values()) >= (steps // 5) * interval:
        raise ValueError('测试时间段必须长于最大观察窗口')
    rng = Random(seed)
    end = ORIGIN + days * DAY
    meta: EventMetadata = dict(
        version=1,
        windows=dict(windows),
        train_end=ORIGIN + int(steps * 0.6) * interval,
        validation_end=ORIGIN + int(steps * 0.8) * interval,
        observed_until=end,
        generator=dict(seed=seed, n_users=n_users, n_items=n_items, days=days, candidates=candidates,
                       requests_per_day=requests_per_day, clock_origin=ORIGIN),
    )
    requests: list[Exposure] = []
    feedback: list[LoggedEvent] = []
    for step in range(steps):
        timestamp = ORIGIN + step * interval
        for user in range(n_users):
            chosen = rng.sample(range(n_items), candidates)
            rid = len(requests)
            requests.append(dict(request_id=rid, user_id=user, timestamp=timestamp, candidates=chosen))
            for item in chosen:
                for action in ACTIONS:
                    if rng.random() < RATES[action]:
                        observed = timestamp + rng.randint(1, windows[action])
                        if observed <= end:
                            feedback.append(dict(request_id=rid, item_id=item, action=action, timestamp=observed))
    feedback.sort(key=lambda row: (row['timestamp'], row['request_id'], row['item_id'], row['action']))
    with reserve_output_dir(Path(output_dir)):
        write_lines(Path(output_dir) / 'items.txt', items)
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
