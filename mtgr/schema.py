"""MTGR 与 DIN 共用的特征协议，字段顺序和组编号决定已有权重的含义。"""
from collections.abc import Sequence
from enum import IntEnum, unique
from typing import NamedTuple, TypedDict

from torch import Tensor

from common.ranking import ACTIONS
from hstu.data.events import ACTION_IDS
from hstu.data.schema import Event, Exposure, Item, RankingReference


@unique
class TokenGroup(IntEnum):
    """按模型各组投影的顺序声明。补齐位置不参与投影和归一化。"""
    PROFILE = 1
    STATIC = 2
    REALTIME = 3
    TARGET = 4


class NumericFeatures(NamedTuple):
    """按落盘顺序声明候选数值列。历史行为只提供价格，其他列补零。"""
    time_sin: float = 0.
    time_cos: float = 0.
    exposure_count: float = 0.
    click_count: float = 0.
    price: float = 0.


TASK = 'mtgr'


class FeatureSchema:
    """共享特征布局。各词表为补齐位置预留第 0 行。"""
    VERSION = 1
    PAD = 0
    PROFILE_FIELDS = ACTIONS
    NUMERIC_DIM = len(NumericFeatures._fields)
    GROUP_VOCAB_SIZE = max(TokenGroup) + 1
    STATS_SHAPE = (GROUP_VOCAB_SIZE, NUMERIC_DIM)
    ACTION_VOCAB_SIZE = max(ACTION_IDS.values()) + 1
    SLOT_VOCAB_SIZE = len(PROFILE_FIELDS) + 1


class FeatureState(TypedDict):
    """均值和缩放系数按 [语义组, 数值特征] 排列。"""

    means: list[list[float]]
    scales: list[list[float]]
    categories: list[int]


class Product(Item):
    category: int
    price: float


class WindowFeatures(TypedDict):
    window_start: int
    profile: list[float]
    features: list[list[float]]  # [候选数, 数值特征数]


class WindowReference(RankingReference, WindowFeatures):
    """准备阶段用历史截止位置计算特征。"""


class WindowRequest(Exposure, WindowFeatures):
    history: list[Event]


class WindowToken(TypedDict):
    groups: TokenGroup
    timestamps: int
    item_ids: int
    actions: int
    slots: int
    categories: int
    numerics: list[float]
    request_ids: int
    external_items: int
    labels: Sequence[float]
    mask: list[bool]


class WindowSample(TypedDict):
    user_id: int
    window_start: int
    tokens: list[WindowToken]


class WindowInputs(TypedDict):
    """单窗口以长度 L 为首维，组批后各字段增加批量维 B。"""

    groups: Tensor  # 以下离散特征均为 int64 [L]
    timestamps: Tensor
    item_ids: Tensor
    actions: Tensor
    slots: Tensor
    categories: Tensor
    numerics: Tensor  # float32 [L, 数值特征数]


class WindowTensors(WindowInputs):
    request_ids: Tensor
    external_items: Tensor
    labels: Tensor  # float32 [L, 任务数]
    mask: Tensor  # bool [L, 任务数]
