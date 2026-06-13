"""排序和召回共享的事件词表、输入编码与批次 padding。"""
from collections.abc import Sequence
from typing import cast, overload

import torch
from torch.nn.utils.rnn import pad_sequence

from common.validation import integer
from hstu.data.events import ACTION_IDS, ItemIndex
from hstu.data.schema import (
    CandidateRow,
    EncodedEvents,
    Event,
    EventBatch,
    RankingBatch,
)

# 行为索引 0 留给 padding；候选标记不等于“已点击”，不能携带目标反馈。
PAD = 0
CANDIDATE = max(ACTION_IDS.values()) + 1
START = CANDIDATE + 1
ACTION_VOCAB_SIZE = max(PAD, *ACTION_IDS.values(), CANDIDATE, START) + 1


def encode_candidate(
    history: Sequence[Event],
    candidate: int,
    timestamp: int,
    index: ItemIndex,
    max_history: int,
) -> EncodedEvents:
    """将请求历史与一个候选转换为三条等长 int64 一维张量。

    返回 item_ids/actions/timestamps，长度 L 至多为 max_history+1。
    先按事件截取历史，再在末位追加候选；空历史放置 START token。
    调用方提供请求前的历史事件；此函数不生成标签，也不做 padding。

    :param history: 请求前按时间排列的历史事件，允许为空。
    :param candidate: 当前待打分商品的外部 ID。
    :param timestamp: 当前请求或事件发生的时间，单位为秒。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param max_history: 最多保留的最近历史事件数，不含当前候选。
    """
    integer(max_history, '最大历史事件数', 1)
    history = history[-max_history:]
    if history:
        items = [index.encode(event['item_id']) for event in history]
        actions = [ACTION_IDS[event['action']] for event in history]
        times = [event['timestamp'] for event in history]
    else:
        items, actions, times = [PAD], [START], [timestamp]
    return dict(item_ids=torch.tensor(items + [index.encode(candidate)], dtype=torch.long),
                actions=torch.tensor(actions + [CANDIDATE], dtype=torch.long),
                timestamps=torch.tensor(times + [timestamp], dtype=torch.long))


@overload
def collate_examples(rows: Sequence[CandidateRow]) -> RankingBatch: ...


@overload
def collate_examples(rows: Sequence[EncodedEvents]) -> EventBatch: ...


def collate_examples(rows: Sequence[EncodedEvents]) -> EventBatch:
    """将候选样本列表合成批次，在序列右侧补 0 到本批次最大长度 L。

    输入字段变为 [B,L]，lengths 为 [B] 的真实长度（包含末位候选）。
    训练/评估行另有 [B,3] labels/mask 和外部 ID 列表；推理行不需要标签。
    lengths 决定有效位置，不能仅凭 item_ids==0 判断 padding，因为 START 的 Item 也是 0。

    :param rows: 同一批未补齐的历史或候选记录，监督字段须保持一致。
    """
    if not rows:
        raise ValueError('批次不能为空')
    batch = EventBatch(
        item_ids=pad_sequence([row['item_ids'] for row in rows], batch_first=True, padding_value=PAD),
        actions=pad_sequence([row['actions'] for row in rows], batch_first=True, padding_value=PAD),
        timestamps=pad_sequence([row['timestamps'] for row in rows], batch_first=True, padding_value=PAD),
        lengths=torch.tensor([len(row['item_ids']) for row in rows]),
    )
    if 'labels' not in rows[0]:
        return batch
    candidates = cast(Sequence[CandidateRow], rows)
    return RankingBatch(
        **batch,
        labels=torch.stack([row['labels'] for row in candidates]),
        mask=torch.stack([row['mask'] for row in candidates]),
        request_ids=[row['request_id'] for row in candidates],
        item_ids_external=[row['item_id'] for row in candidates],
    )
