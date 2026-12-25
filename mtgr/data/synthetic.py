"""复用曝光模拟器，并增加日内请求以验证跨请求共享及实时因果关系。"""
from common.cli import parser_for
from common.schema import FilePath
from common.validation import integer
from hstu.data.schema import EventMetadata
from hstu.data.events import DEFAULT_WINDOWS
from hstu.data.synthetic import generate_log, make_items


def generate(
    output_dir: FilePath,
    n_users: int = 8,
    n_items: int = 32,
    days: int = 60,
    seed: int = 42,
) -> EventMetadata:
    """每天两次曝光，观察窗口按半天折算，商品价格与反馈无关。"""
    integer(days, '天数', 20)
    windows = {action: seconds // 2 for action, seconds in DEFAULT_WINDOWS.items()}
    items = [dict(item, price=float(10 + item['item_id'])) for item in make_items(n_items)]
    return generate_log(output_dir, items, n_users, days, candidates=4, seed=seed, windows=windows,
                        requests_per_day=2)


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
