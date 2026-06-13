"""准备模拟或导入的会话、固定切分、商品特征和目录。"""
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Optional, cast

from common.items.dataset import items_from_rows
from common.json_io import fingerprint, read_lines, write_lines
from common.samples import Split
from common.schema import FilePath, ItemRow, Manifest
from common.sequences import save_sequence_samples
from common.validation import integer
from semantic_ids.catalog import Catalog

from ..cli import QUANTIZER, parser_for
from .schema import TASK, RewardWeights, Session
from .sessions import WEIGHTS, SessionRules
from ..features.schema import LONG_LIMIT, SHORT_LIMIT, USERS_FILE, validate_profile
from .synthetic import simulate, simulate_profiles

USERS = 32
SESSIONS = 28
SESSION_SIZE = 5
SEED = 42
DURATION_CAP = 60
SKIP_SECONDS = 3


def prepare(
    output_dir: FilePath,
    catalog: FilePath,
    items: FilePath,
    *,
    users: int = USERS,
    sessions: int = SESSIONS,
    session_size: int = SESSION_SIZE,
    seed: int = SEED,
    source: Optional[FilePath] = None,
    profiles: Optional[FilePath] = None,
    short_limit: int = SHORT_LIMIT,
    long_limit: int = LONG_LIMIT,
    cutoffs: Optional[Sequence[int]] = None,
    duration_cap: int = DURATION_CAP,
    skip_seconds: int = SKIP_SECONDS,
    **weights: float,
) -> Manifest:
    """模拟或导入曝光会话，保存固定切分、用户序列、原始反馈和商品资料。

    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param catalog: 上游量化器导出的商品语义目录文件路径。
    :param items: 与目录商品集合一致的连续向量文件路径。
    :param users: 可选，模拟用户数。
    :param sessions: 可选，每个模拟用户的会话数。
    :param session_size: 可选，每次曝光或生成的商品数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param source: 外部会话日志文件，省略时模拟曝光并自动确定切分时间。
    :param cutoffs: 导入日志时必填的三个切分截止时间，模拟时须省略。
    :param duration_cap: 可选，观看时长归一化上限，单位为秒，超过上限按满分计。
    :param skip_seconds: 可选，观看时长达到该秒数即视为未跳过。
    :param profiles: 导入会话对应的静态画像文件，省略则使用未知类别。
    :param short_limit: 最近曝光条数上限。
    :param long_limit: 更早的有效行为条数上限。
    :param weights: 按关键字覆盖默认奖励权重，支持 watch、completion、like 和 skip。
    :return: 绑定数据指纹、切分计数和会话构建规则的清单。
    :raises ValueError: 切分时间与导入方式冲突、商品库不匹配或无法构造所需长度的列表。
    """
    item_catalog = Catalog.load(catalog)
    features = cast(list[ItemRow], read_lines(items))
    products = items_from_rows(features)
    if set(products['item_ids'].tolist()) != set(item_catalog.item_ids):
        raise ValueError('商品向量与目录不一致')
    if integer(session_size, '列表长度', 1) > len(item_catalog.item_ids):
        raise ValueError('商品数量不足')
    if source is None:
        if profiles is not None:
            raise ValueError('自定义用户画像须与导入会话一起使用')
        if cutoffs is not None:
            raise ValueError('模拟数据自动计算截止时间')
        integer(users, '用户数', 1)
        integer(sessions, '每用户会话数', 4)
        user_rows = simulate_profiles(users, seed)
        rows, cutoffs = simulate(products, user_rows, sessions, session_size, seed)
        simulation = dict(users=users, sessions=sessions, seed=seed)
    else:
        if cutoffs is None:
            raise ValueError('导入日志需要提供三个切分截止时间')
        rows = cast(list[Session], read_lines(source))
        simulation = None
        user_rows = (read_lines(profiles) if profiles is not None else
                     [dict(user_id=u) for u in sorted({row['user_id'] for row in rows})])
    rules = SessionRules(
        size=session_size,
        cutoffs=cutoffs,
        weights=cast(RewardWeights, {**WEIGHTS, **weights}),
        duration_cap=duration_cap,
        skip_seconds=skip_seconds,
    )
    splits, sequences = rules.build(rows, item_catalog)
    by_user = {integer(u.get('user_id'), '用户 ID'): u for u in user_rows}
    if len(by_user) != len(user_rows) or set(by_user) != {r['user_id'] for r in rows}:
        raise ValueError('画像须按用户唯一且与曝光用户集合一致')
    for session in rows:
        validate_profile(by_user[session['user_id']], session['timestamp'])
    windows = dict(short_limit=integer(short_limit, '短期长度', 1),
                   long_limit=integer(long_limit, '长期长度', 1), skip_seconds=skip_seconds)
    metadata = dict(users=fingerprint(user_rows), windows=windows, rules=asdict(rules), simulation=simulation,
                    catalog=item_catalog.fingerprint,
                    sessions=fingerprint(rows), items=fingerprint(features))

    def assets(directory: Path) -> None:
        """在同一准备目录中保存语义目录、原始会话和商品特征。

        :param directory: 已独占的会话准备目录。
        """
        item_catalog.save(directory / 'catalog.json')
        write_lines(directory / USERS_FILE, user_rows)
        if splits[Split.TEST]:
            first = splits[Split.TEST][0]
            user = first['user_id']
            request = dict(profile=by_user[user], timestamp=first['timestamp'],
                           events=sequences[user][:first['history_end']])
            write_lines(directory / 'request.txt', [request])
        write_lines(directory / 'sessions.txt', rows)
        write_lines(directory / 'items.txt', features)

    return save_sequence_samples(output_dir, TASK, splits, sequences, metadata, assets)


def main() -> None:
    """解析命令行选项，准备短视频曝光与观看反馈。"""
    parser = parser_for('准备短视频曝光与观看反馈')
    parser.add_argument('--catalog', type=Path, default=QUANTIZER / 'output/catalog.json',
                        help='上游量化生成的商品语义 ID 映射')
    parser.add_argument('--items', type=Path, default=QUANTIZER / 'data/items.txt', help='同批商品的特征向量')
    parser.add_argument('--output-dir', type=Path, required=True, help='保存会话、历史序列和切分样本的目录')
    parser.add_argument('--profiles', type=Path, help='导入会话对应的静态用户画像')
    parser.add_argument('--short-limit', type=int, default=SHORT_LIMIT, help='短期最近曝光数')
    parser.add_argument('--long-limit', type=int, default=LONG_LIMIT, help='更早的有效行为数上限')
    parser.add_argument('--source', type=Path, help='原始会话日志，省略时模拟曝光和反馈')
    parser.add_argument('--cutoffs', type=int, nargs=3, help='导入日志时训练、验证、测试的截止时间（秒）')
    parser.add_argument('--users', type=int, default=USERS, help='模拟用户数')
    parser.add_argument('--sessions', type=int, default=SESSIONS, help='每个模拟用户的请求数')
    parser.add_argument('--session-size', type=int, default=SESSION_SIZE, help='每次请求展示的视频数')
    parser.add_argument('--seed', type=int, default=SEED, help='模拟数据随机种子')
    parser.add_argument('--duration-cap', type=int, default=DURATION_CAP, help='观看时长归一化上限（秒）')
    parser.add_argument('--skip-seconds', type=int, default=SKIP_SECONDS, help='观看不足此秒数视为跳过')
    labels = dict(watch='观看时长', completion='观看比例', like='点赞', skip='未跳过')
    for key, weight in WEIGHTS.items():
        parser.add_argument('--weight-' + key, dest=key, type=float, default=weight,
                            help=f'{labels[key]}在奖励中的权重')
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
