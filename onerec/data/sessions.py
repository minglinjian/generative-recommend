"""同一次曝光保留整体反馈和逐项相关性，历史仅包含此前已成熟的曝光。"""
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from common.samples import Split
from common.validation import integer
from onerec.data.schema import Event, RewardWeights, Session, SessionSplits, VideoFeedback
from semantic_ids.catalog import Catalog

WEIGHTS: RewardWeights = dict(watch=0.35, completion=0.35, like=0.2, skip=0.1)


@dataclass(frozen=True)
class SessionRules:
    """准备阶段使用的切分和奖励规则，写入清单时转换为普通字典。"""

    size: int
    cutoffs: Sequence[int]  # 按 Split.ALL 排列的截止时间（秒）
    weights: RewardWeights
    duration_cap: int
    skip_seconds: int

    def build(self, rows: Sequence[Session], catalog: Catalog) -> tuple[SessionSplits, dict[int, list[Event]]]:
        """按当前规则构造样本，返回各切分的目标引用和用户完整观看序列。

        :param rows: 原始曝光会话，按请求时间处理，同一用户的反馈窗口不得重叠。
        :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
        """
        return build_samples(rows, catalog, self.size, self.cutoffs, self.weights,
                             self.duration_cap, self.skip_seconds)


def validate_video(video: VideoFeedback) -> None:
    duration = integer(video['duration'], '视频时长', 1)
    watch = integer(video['watch'], '播放时长', 0)
    if watch > duration or type(video['liked']) is not bool:
        raise ValueError('播放时长超限或点赞字段无效')


def relevance(video: VideoFeedback, weights: RewardWeights, duration_cap: int, skip_seconds: int) -> float:
    """将观看时长、完成比例、点赞和未跳过信号合成单个视频的相关性。

    :param video: 单次视频曝光的时长、观看与点赞反馈。
    :param weights: 观看时长、完成比例、点赞和未跳过的权重，须非负且总和为正。
    :param duration_cap: 观看时长归一化上限，单位为秒，超过上限按满分计。
    :param skip_seconds: 观看时长达到该秒数即视为未跳过。
    :return: 按权重总和归一化的分数，有效输入下取值在 [0,1]。
    :raises ValueError: 播放时长超过视频时长、时长字段无效或点赞标记不是布尔值。
    """
    validate_video(video)
    duration, watch = video['duration'], video['watch']
    # 时长截断后归一化，跳过项使用未跳过得分，确保总奖励位于 [0, 1]。
    signals: dict[str, float] = dict(
        watch=min(watch / duration_cap, 1),
        completion=watch / duration,
        like=video['liked'],
        skip=watch >= skip_seconds,
    )
    coefficients = cast(Mapping[str, float], weights)
    return sum(coefficients[key] * signals[key] for key in WEIGHTS) / sum(coefficients.values())


def build_samples(
    rows: Sequence[Session],
    catalog: Catalog,
    size: int,
    cutoffs: Sequence[int],
    weights: RewardWeights,
    duration_cap: int,
    skip_seconds: int,
) -> tuple[SessionSplits, dict[int, list[Event]]]:
    """按请求时间划分会话，只将此前已成熟的曝光加入历史。

    :param rows: 原始曝光会话，按请求时间处理，同一用户的反馈窗口不得重叠。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param size: 每次请求展示的商品数量。
    :param cutoffs: 按 Split.ALL 顺序排列的三个递增截止时间，单位为秒。
    :param weights: 观看时长、完成比例、点赞和未跳过的权重，须非负且总和为正。
    :param duration_cap: 观看时长归一化上限，单位为秒，超过上限按满分计。
    :param skip_seconds: 观看时长达到该秒数即视为未跳过。
    :return: 各切分的目标引用与按用户保存的完整历史。跨界反馈成熟后仍可用于后续历史。
    :raises ValueError: 切分边界无效、会话重复、反馈窗口重叠或目标商品不符合目录约束。
    """
    values = cast(Mapping[str, float], weights).values()
    if (set(weights) != set(WEIGHTS) or any(not math.isfinite(w) or w < 0 for w in values)
            or not 0 < sum(values) < math.inf):
        raise ValueError('奖励权重须非负且总和为有限正数')
    integer(duration_cap, '时长归一化上限', 1)
    integer(skip_seconds, '跳过阈值', 1)
    for cutoff in cutoffs:
        integer(cutoff, '切分截止时间', 1)
    if len(cutoffs) != len(Split.ALL) or not 0 < cutoffs[0] < cutoffs[1] < cutoffs[2]:
        raise ValueError('三个切分截止时间必须为递增正数')
    splits: SessionSplits = {name: [] for name in Split.ALL}
    histories: dict[int, list[Event]] = defaultdict(list)
    last_end: dict[int, int] = {}
    seen = set()
    for row in sorted(rows, key=lambda r: r['timestamp']):
        user = integer(row['user_id'], '用户 ID')
        session = integer(row['session_id'], '会话 ID')
        start = integer(row['timestamp'], '请求时间', 0)
        end = integer(row['mature_at'], '反馈成熟时间', start + 1)
        if session in seen or start < last_end.get(user, 0):
            raise ValueError('会话 ID 重复或同一用户的反馈窗口重叠')
        seen.add(session)
        last_end[user] = end
        videos = row['videos']
        target = [integer(v['item_id'], '商品 ID') for v in videos]
        if len(target) != size or len(set(target)) != size or not all(i in catalog.item_to_sid for i in target):
            raise ValueError('目标列表长度错误、商品重复或不在目录中')
        scores = [relevance(v, weights, duration_cap, skip_seconds) for v in videos]
        if sum(v['watch'] for v in videos) > end - start:
            raise ValueError('累计播放时长不能超过会话反馈窗口')
        history = histories[user]
        # 标签不能跨过本切分末端。跨界曝光在成熟后仍可成为后续请求的历史。
        for split, cutoff in zip(Split.ALL, cutoffs):
            if start < cutoff:
                if history and end <= cutoff:
                    splits[split].append(dict(user_id=user, session_id=session, history_end=len(history), timestamp=start,
                                              target=target, relevance=scores, reward=sum(scores) / size))
                break
        if end <= cutoffs[-1]:
            history.extend(Event(**v, timestamp=start, mature_at=end) for v in videos)
    return splits, {user: items for user, items in histories.items() if items}
