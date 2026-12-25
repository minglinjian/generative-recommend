"""准备模拟或导入的会话、固定切分、商品特征和目录。"""
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Optional, cast

from common.cli import parser_for
from common.items.dataset import items_from_rows
from common.json_io import fingerprint, read_lines, write_lines
from common.schema import FilePath, ItemRow, JsonRow, Manifest
from common.samples import Split, save_samples
from common.sequences import DEFAULT_HISTORY, STORAGE, add_history_limit
from common.validation import integer
from semantic_ids.catalog import Catalog
from tiger.data.dataset import encode_target
from tiger.data.schema import TargetExample

from .dataset import build_sample, decoder_batch, encode_lists, input_fingerprint
from .exposures import validate_policy
from .schema import (
    REQUESTS_FILE, REWARD_FILE, TIGER_FILE, EXPOSURES_FILE, TASK,
    FeatureConfig, LONG_LIMIT, RewardWeights, SHORT_LIMIT, Session, USERS_FILE, validate_profile,
)
from .sessions import WEIGHTS, SessionRules
from .synthetic import simulate, simulate_profiles

USERS = 32
SESSIONS = 28
SESSION_SIZE = 5
SEED = 42
DURATION_CAP = 60
SKIP_SECONDS = 3
DEFAULT_MIN_REWARD = 0.4
QUANTIZER = Path('artifacts/rqkmeans')


def add_min_reward(parser: ArgumentParser) -> None:
    """注册筛选监督训练会话的最低奖励选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--min-reward', type=float, default=DEFAULT_MIN_REWARD,
                        help='监督训练只使用奖励达到此阈值的会话')


def add_behavior_limits(parser: ArgumentParser) -> None:
    """样本窗口与模型的位置表共用相同的容量配置。"""
    parser.add_argument('--short-limit', type=int, default=SHORT_LIMIT, help='短期最近曝光数')
    parser.add_argument('--long-limit', type=int, default=LONG_LIMIT, help='更早的有效行为数上限')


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
    max_history: int = DEFAULT_HISTORY,
    min_reward: float = DEFAULT_MIN_REWARD,
    **weights: float,
) -> Manifest:
    """模拟或导入曝光会话，保存完整会话样本、原始反馈和商品资料。

    :param max_history: 每条样本保存的最近历史上限。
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
    :param min_reward: 监督训练会话的最低奖励。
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
        rows, cutoffs = simulate(item_catalog, user_rows, sessions, session_size, seed, skip_seconds)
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
    windows = FeatureConfig(short_limit=integer(short_limit, '短期长度', 1),
                            long_limit=integer(long_limit, '长期长度', 1), skip_seconds=skip_seconds)
    integer(max_history, '历史长度', 1)
    if not 0 <= min_reward <= 1:
        raise ValueError('监督奖励阈值须位于 [0,1]')
    config = dict(windows=windows, max_history=max_history, session_size=session_size,
                  vocab_size=item_catalog.vocabulary.size, sid_length=len(item_catalog.sizes),
                  catalog=item_catalog.fingerprint)
    signature = input_fingerprint(config, item_catalog.fingerprint)
    examples: dict[str, list[JsonRow]] = {split: [] for split in Split.ALL}
    sessions_by_id = {r['session_id']: r for r in rows}
    exposures = []
    requests = []
    rewards = []
    single_targets: list[TargetExample] = []
    for split, targets in splits.items():
        for target in targets:
            user = target['user_id']
            row = build_sample(by_user[user], target['timestamp'], sequences[user],
                               windows, max_history=max_history, row=target)
            source_batch, codes = encode_lists(item_catalog, [row])
            encoded = dict(input_fingerprint=signature, user_id=user,
                            profile=source_batch.profile[0].tolist(), short=source_batch.short[0].tolist(),
                            long=source_batch.long[0].tolist())
            # 奖励模型及偏好采样使用全部曝光，监督训练只使用高奖励会话。
            reward = dict(**encoded, codes=codes[0].tolist(), reward=row['reward'])
            if split == Split.TRAIN:
                session = sessions_by_id[target['session_id']]
                if 'old' in session or 'dislikes' in session or 'catalog' in session:
                    if 'old' not in session or 'dislikes' not in session:
                        raise ValueError('GBPO 需要同时提供历史目录指纹、概率和点踩记录')
                    if session.get('catalog') != item_catalog.fingerprint:
                        raise ValueError(f"会话 {session['session_id']} 的历史策略目录指纹缺失或不匹配")
                    validate_policy(session['videos'], session['dislikes'], session['old'],
                                    session_size, len(item_catalog.sizes))
                    exposures.append(dict(catalog=session['catalog'], windows=windows,
                                          profile=by_user[user], timestamp=target['timestamp'],
                                          events=sequences[user][:target['history_end']],
                                          videos=session['videos'], dislikes=session['dislikes'], old=session['old']))
                requests.append(dict(row, input_fingerprint=signature))
                rewards.append(reward)
                if row['reward'] < min_reward:
                    continue
                single_targets.extend(encode_target(item_catalog, row['history'], item, max_history)
                                      for item in row['target'])
            _, inputs, labels = decoder_batch(source_batch, codes)
            sample = encoded if split == Split.TRAIN else {**row, **reward}
            examples[split].append(dict(**sample, inputs=inputs[0].tolist(), labels=labels[0].tolist()))
    if not examples[Split.TRAIN]:
        raise ValueError('没有达到奖励阈值的训练会话')
    metadata = dict(min_reward=min_reward, storage=STORAGE, max_history=max_history, users=fingerprint(user_rows),
                    windows=windows, rules=asdict(rules), simulation=simulation, catalog=item_catalog.fingerprint,
                    sessions=fingerprint(rows), items=fingerprint(features))

    if exposures and len(exposures) != len(requests):
        raise ValueError('用于 GBPO 的训练会话须全部提供历史目录指纹、概率和点踩记录')

    def assets(directory: Path) -> None:
        """在同一准备目录中保存语义目录、原始会话和商品特征。

        :param directory: 已独占的会话准备目录。
        """
        write_lines(directory / REQUESTS_FILE, requests)
        write_lines(directory / REWARD_FILE, rewards)
        write_lines(directory / TIGER_FILE, (dict(r, input_fingerprint=signature) for r in single_targets))
        item_catalog.save(directory / 'catalog.json')
        write_lines(directory / USERS_FILE, user_rows)
        if exposures:
            write_lines(directory / EXPOSURES_FILE, exposures)
        if splits[Split.TEST]:
            first = splits[Split.TEST][0]
            user = first['user_id']
            request = dict(profile=by_user[user], timestamp=first['timestamp'],
                           events=sequences[user][:first['history_end']])
            write_lines(directory / 'request.txt', [request])
        write_lines(directory / 'sessions.txt', rows)
        write_lines(directory / 'items.txt', features)

    return save_samples(output_dir, TASK, examples, metadata, assets, input_config=config)


def main() -> None:
    """解析命令行选项，准备短视频曝光与观看反馈。"""
    parser = parser_for('准备短视频曝光与观看反馈')
    parser.add_argument('--catalog', type=Path, default=QUANTIZER / 'output/catalog.json',
                        help='上游量化生成的商品语义 ID 映射')
    parser.add_argument('--items', type=Path, default=QUANTIZER / 'data/items.txt', help='同批商品的特征向量')
    add_history_limit(parser)
    parser.add_argument('--output-dir', type=Path, required=True, help='保存会话、画像和切分样本的目录')
    parser.add_argument('--profiles', type=Path, help='导入会话对应的静态用户画像')
    add_behavior_limits(parser)
    add_min_reward(parser)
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
