"""会话样本的读取、组装与列表编码；批次组装见 features/batching.py。"""
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Optional, TypeVar, Union, cast, overload

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from common.json_io import fingerprint, read_lines
from common.schema import ItemId, JsonRow
from common.validation import integer
from onerec.data.schema import (
    ACTIVITY, BEHAVIOR_SIZES, CATEGORIES, DAY, PROFILE_FIELDS, REGISTRATION,
    FeatureBatch, FeatureConfig, behavior_fields, validate_profile,
)
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary

from .schema import (
    CandidateList, Event, Preference, Profile, SessionExample, SessionInput, SessionSample, UserContext,
)

T = TypeVar('T')


def input_fingerprint(config: Mapping[str, object], catalog: str) -> str:
    """仅绑定影响样本编码的输入配置，允许不同模型架构共享样本。"""
    fields = ('windows', 'max_history', 'session_size', 'vocab_size', 'sid_length')
    return fingerprint(dict(catalog=catalog, **{key: config[key] for key in fields}))


def load_encoded(path: Path, expected: str) -> list[JsonRow]:
    """逐行核对输入指纹，避免混用同维度、不同商品编码的样本。"""
    rows = read_lines(path)
    for index, row in enumerate(rows, 1):
        if row.get('input_fingerprint') != expected:
            raise ValueError(f'{path} 第 {index} 行的商品目录或输入配置不匹配，请使用配套数据')
    return rows


def load_sessions(path: Path, expected: str) -> list[SessionExample]:
    """一行就是一次带上下文和目标列表的曝光。"""
    return cast(list[SessionExample], load_encoded(path, expected))


@overload
def build_sample(profile: Profile, timestamp: int, events: Sequence[Event], config: FeatureConfig,
                 *, max_history: int, row: SessionSample) -> SessionExample: ...


@overload
def build_sample(profile: Profile, timestamp: int, events: Sequence[Event], config: FeatureConfig,
                 *, max_history: Optional[int] = None, row: None = None) -> SessionInput: ...


def build_sample(
    profile: Profile, timestamp: int, events: Sequence[Event], config: FeatureConfig,
    *, max_history: Optional[int] = None, row: Optional[SessionSample] = None,
) -> SessionInput:
    """组装一次请求。离线传完整序列和标签，推理只传请求前的曝光。"""
    if row is not None:
        # history_end 是右开边界，当前曝光和未来反馈不能参与任何特征计算。
        events = events[:row['history_end']]
    if not events:
        raise ValueError('历史曝光不能为空')
    validate_profile(profile, events[0]['timestamp'])
    previous = 0
    for event in events:
        if not previous <= event['timestamp'] < event['mature_at'] <= timestamp:
            raise ValueError('历史必须按时间排序且反馈在请求前成熟')
        previous = event['timestamp']

    # users.txt 提供年龄段、性别、城市等级和设备类别，缺失类别统一用 0。
    fields = {name: profile.get(name, 0) for name in CATEGORIES}

    # 动态画像只用请求前已成熟的反馈，活跃度按完整历史统计，不能先截短。
    skip = config['skip_seconds']
    watched = [event['item_id'] for event in events if event['watch'] >= skip]
    fields['activity_level'] = 1 + bisect_right(ACTIVITY, len(watched))
    fields['register_days'] = 0
    if 'register_timestamp' in profile:
        days = (timestamp - profile['register_timestamp']) // DAY
        fields['register_days'] = 1 + bisect_right(REGISTRATION, days)

    # 先切出最近曝光，再从更早的记录筛选长期行为，避免同一事件进入两路。
    boundary = max(0, len(events) - config['short_limit'])
    older = [e for e in events[:boundary] if e['watch'] >= skip or e['liked']]
    context = UserContext(
        user_id=profile['user_id'], timestamp=timestamp, profile=fields,
        short=list(events[boundary:]), long=older[-config['long_limit']:], skip_seconds=skip,
    )

    # 商品历史供过滤和 TIGER 对照使用。全部跳过时用最近曝光兜底，不计入活跃度。
    history = watched or [events[-1]['item_id']]
    if max_history is not None:
        history = history[-max_history:]

    if row is None:
        return SessionInput(history=history, context=context)
    # 离线保留原始目标列表、逐项反馈分和会话奖励。
    return SessionExample(**row, history=history, context=context)


def collate_user_features(catalog: Catalog, contexts: Sequence[UserContext]) -> FeatureBatch:
    """按请求顺序编码画像与两段曝光，并在右侧补齐行为序列。"""
    # 整批没有长期行为时也保留特征维度。
    width = len(catalog.sizes) + len(BEHAVIOR_SIZES)

    def encode(events: list[Event], context: UserContext) -> Tensor:
        rows = []
        for event in events:
            sid = catalog.item_to_sid[event['item_id']]
            rows.append([*catalog.vocabulary.encode(sid), *behavior_fields(event, context)])
        return torch.tensor(rows, dtype=torch.long).reshape(-1, width)

    # 显式按模型的字段顺序取值，不能依赖原始画像文件的键顺序。
    profile = torch.tensor([[c['profile'][key] for key in PROFILE_FIELDS] for c in contexts])
    short = pad_sequence([encode(c['short'], c) for c in contexts], batch_first=True)
    long = pad_sequence([encode(c['long'], c) for c in contexts], batch_first=True)
    return FeatureBatch([c['user_id'] for c in contexts], profile, short, long)


def encode_lists(
    catalog: Catalog,
    rows: Sequence[Union[CandidateList, Preference]],
    field: str = 'target',
) -> tuple[FeatureBatch, Tensor]:
    """返回用户输入和未展平的商品编码 [B,列表长度,SID 长度]。

    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param rows: 含历史的监督样本、生成候选或偏好对，须提供 field 指定的列表。
    :param field: 可选，要编码的列表字段，监督样本用 target，偏好对用 chosen 或 rejected。
    """
    if not rows:
        raise ValueError('候选列表批次不能为空')
    contexts = [r['context'] for r in rows]
    source = collate_user_features(catalog, contexts)
    # 监督样本读 target，偏好样本由调用方选择 chosen 或 rejected。
    records: Sequence[Mapping[str, object]] = rows
    lists = [cast(list[ItemId], row[field]) for row in records]
    codes = torch.tensor([
        [catalog.vocabulary.encode(catalog.item_to_sid[item]) for item in items]
        for items in lists
    ])
    return source, codes


def decoder_batch(source: FeatureBatch, codes: Tensor) -> tuple[FeatureBatch, Tensor, Tensor]:
    # 每件商品独立插入已知 BOS，前一件的最后一个码字仍保留在上下文中。
    boundary = torch.full_like(codes[:, :, :1], Vocabulary.bos)
    # 每件商品在输入端以 BOS 开始，监督端在对应末位放 PAD，跳过对下一个 BOS 的预测。
    inputs = torch.cat((boundary, codes), dim=2).flatten(1)
    targets = torch.cat((codes, torch.full_like(boundary, Vocabulary.pad)), dim=2).flatten(1)
    # 同时删去末尾无需继续预测的输入和对应的 PAD，最后一个真实码字仍是监督目标。
    return source, inputs[:, :-1], targets[:, :-1]


def batches(rows: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """按原顺序分批切片，保留末尾不足一批的样本。

    :param rows: 支持切片的有序样本序列。
    :param size: 每批最多包含的样本数，须为正整数。
    :yield: 原序列中连续的一批样本。
    """
    integer(size, '批量大小', 1)
    for start in range(0, len(rows), size):
        yield rows[start:start + size]
