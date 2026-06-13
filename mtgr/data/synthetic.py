"""复用曝光模拟器，并增加日内请求以验证跨请求共享及实时因果关系。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from common.cli import parser_for
from common.json_io import read_lines, write_lines
from common.runtime import reserve_output_dir
from common.schema import FilePath
from common.validation import integer
from hstu.data.schema import EventMetadata
from hstu.data.synthetic import generate as generate_events


def generate(
    output_dir: FilePath,
    n_users: int = 8,
    n_items: int = 32,
    days: int = 60,
    seed: int = 42,
) -> EventMetadata:
    """生成同一业务时钟下的曝光/延迟反馈；每用户每天两次请求。

    将基础模拟的时间轴压缩两倍，观察窗口同比缩短，保持反馈成熟语义。
    category 是固定商品属性；price 为确定性模拟价格，不包含反馈信息。

    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param n_users: 可选，模拟用户数。
    :param n_items: 可选，模拟商品库的商品数量。
    :param days: 可选，模拟曝光的天数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    """
    integer(days, '天数', 20)
    with TemporaryDirectory(prefix='mtgr-', dir='/tmp') as temporary:
        source = Path(temporary) / 'events'
        generate_events(source, n_users=n_users, n_items=n_items, days=days * 2, seed=seed)
        rows = {name: read_lines(source / f'{name}.txt')
                for name in ('items', 'requests', 'feedback', 'meta')}
    meta = rows['meta'][0]
    origin = 1700000000
    for name in ('requests', 'feedback'):
        for row in rows[name]:
            row['timestamp'] = origin + (row['timestamp'] - origin) // 2
    for key in ('train_end', 'validation_end', 'observed_until'):
        meta[key] = origin + (meta[key] - origin) // 2
    meta['windows'] = {key: value // 2 for key, value in meta['windows'].items()}
    meta['generator'] = dict(seed=seed, n_users=n_users, n_items=n_items, days=days,
                             requests_per_day=2, clock_origin=origin)
    for item in rows['items']:
        item['price'] = float(10 + item['category'] * 5 + item['item_id'] % 7)
    with reserve_output_dir(Path(output_dir)):
        for name, values in rows.items():
            write_lines(Path(output_dir) / f'{name}.txt', values)
    return cast(EventMetadata, meta)


def main() -> None:
    """解析命令行选项，生成 MTGR 多属性、日内多请求曝光日志。"""
    parser = parser_for('生成 MTGR 多属性、日内多请求曝光日志')
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--n-users', type=int, default=8, help='模拟用户数')
    parser.add_argument('--n-items', type=int, default=32, help='模拟商品数')
    parser.add_argument('--days', type=int, default=60, help='模拟天数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    generate(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
