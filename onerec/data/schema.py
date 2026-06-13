"""一次曝光从原始反馈到监督学习、偏好学习的记录。"""
from typing import TypedDict

from common.schema import HistoryReference, ItemId

TASK = 'onerec_context'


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


class Session(TypedDict):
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


class SessionExample(SessionSample):
    context: UserContext
    history: list[ItemId]


class CandidateList(TypedDict):
    context: UserContext
    history: list[ItemId]
    target: list[ItemId]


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
