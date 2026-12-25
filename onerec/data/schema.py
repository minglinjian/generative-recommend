"""一次曝光从原始反馈到监督学习、偏好学习的记录，以及训练、重放与推理共用的特征协议。"""
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TypedDict

from torch import Tensor

from common.schema import HistoryReference, ItemId
from common.validation import integer

TASK = 'onerec_context'
REQUESTS_FILE = 'requests_train.txt'
REWARD_FILE = 'reward_train.txt'
TIGER_FILE = 'tiger_train.txt'
EXPOSURES_FILE = 'exposures.jsonl'
CHOSEN: Final = 'chosen'
REJECTED: Final = 'rejected'


class VideoFeedback(TypedDict):
    item_id: ItemId
    duration: int  # 视频时长（秒）
    watch: int  # 实际观看时长（秒）
    liked: bool


class Event(VideoFeedback):
    timestamp: int
    mature_at: int


Profile = dict[str, int]


class UserContext(TypedDict):
    user_id: int
    timestamp: int
    profile: dict[str, int]
    short: list[Event]
    long: list[Event]
    skip_seconds: int


class PolicyFeedback(TypedDict, total=False):
    """用于 GBPO 的会话须同时提供以下三项。"""

    catalog: str  # 历史策略生成逐码位概率时使用的目录指纹
    old: list[list[float]]
    dislikes: list[bool]


class Session(PolicyFeedback):
    user_id: int
    session_id: int
    timestamp: int  # 请求时间（秒）
    mature_at: int  # 整组反馈成熟时间（秒）
    videos: list[VideoFeedback]


class RewardWeights(TypedDict):
    watch: float
    completion: float
    like: float
    skip: float  # 未跳过时获得的分值权重


class SessionSample(HistoryReference):
    timestamp: int
    session_id: int
    target: list[ItemId]
    relevance: list[float]  # 与曝光顺序一一对应
    reward: float


class SessionInput(TypedDict):
    context: UserContext
    history: list[ItemId]


class SessionExample(SessionSample, SessionInput):
    """带真实曝光标签的离线样本。"""


class CandidateList(SessionInput):
    target: list[ItemId]


class LoggedExposure(CandidateList):
    """历史请求、实际展示及逐视频反馈，old 按视频和 SID 码位排列。"""

    events: list[Event]
    videos: list[VideoFeedback]
    dislikes: list[bool]
    old: list[list[float]]


class Preference(TypedDict):
    session_id: int
    context: UserContext
    history: list[ItemId]
    chosen: list[ItemId]
    rejected: list[ItemId]
    chosen_reward: float
    rejected_reward: float
    margin: float


class Recommendation(TypedDict):
    items: list[ItemId]
    score: float  # 整条生成路径的累计对数概率


SessionSplits = dict[str, list[SessionSample]]

# —— 特征分桶协议 ——

USERS_FILE = 'users.txt'
SHORT_LIMIT = 20
LONG_LIMIT = 100
DAY = 86400
# 类别从 1 开始，0 留给未知值。分桶边界分别使用天、有效观看次数和秒。
CATEGORIES = dict(age_group=6, gender=2, city_level=5, device_type=3)
REGISTRATION = (1, 7, 30, 90, 365, 1095)
ACTIVITY = (1, 5, 10, 20, 50, 100)
SECONDS = (1, 3, 5, 10, 20, 30, 60, 120, 300, 900, 3600, DAY, 7 * DAY)
COMPLETION = (0.1, 0.25, 0.5, 0.75, 0.95, 1.)
PROFILE_GROUPS = (('age_group', 'gender'), ('city_level', 'device_type'),
                  ('register_days', 'activity_level'))
PROFILE_FIELDS = tuple(key for group in PROFILE_GROUPS for key in group)
PROFILE_SIZES = {**CATEGORIES, 'register_days': len(REGISTRATION) + 1, 'activity_level': len(ACTIVITY) + 1}
BEHAVIOR_SIZES = dict(duration=len(SECONDS) + 1, watch=len(SECONDS) + 1,
                      completion=len(COMPLETION) + 1, liked=2, skipped=2, elapsed=len(SECONDS) + 1)


class FeatureConfig(TypedDict):
    short_limit: int
    long_limit: int
    skip_seconds: int


@dataclass
class FeatureBatch:
    users: list[int]
    profile: Tensor
    short: Tensor
    long: Tensor


def validate_profile(profile: Mapping[str, int], timestamp: int) -> None:
    integer(profile.get('user_id'), '用户 ID')
    for field, size in CATEGORIES.items():
        if integer(profile.get(field, 0), field, 0) > size:
            raise ValueError(f'{field} 超出画像类别范围')
    if 'register_timestamp' in profile and integer(profile['register_timestamp'], '注册时间') > timestamp:
        raise ValueError('注册时间不能晚于请求时间')


def behavior_fields(event: Event, context: UserContext) -> list[int]:
    duration, watch = event['duration'], event['watch']
    values = dict(duration=bisect_right(SECONDS, duration), watch=bisect_right(SECONDS, watch),
                  completion=bisect_right(COMPLETION, watch / duration), liked=int(event['liked']),
                  skipped=int(watch < context['skip_seconds']),
                  elapsed=bisect_right(SECONDS, context['timestamp'] - event['timestamp']))
    return [1 + values[key] for key in BEHAVIOR_SIZES]
