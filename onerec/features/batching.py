"""把样本记录组装为模型批次并补齐，列表编码复用 data 层的 encode_lists 与 decoder_batch。"""
from collections.abc import Mapping, Sequence
from typing import Any, Union

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from onerec.data.dataset import decoder_batch, encode_lists
from onerec.data.schema import (
    CHOSEN, REJECTED, CandidateList, FeatureBatch, Preference,
)
from semantic_ids.catalog import Catalog

Batch = tuple[FeatureBatch, Tensor, Tensor]


def batch(
    catalog: Catalog,
    rows: Sequence[Union[CandidateList, Preference]],
    field: str = 'target',
) -> Batch:
    """返回用户输入、右移输入和目标 [B,T]，T 不含末尾分隔位。

    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param rows: 含历史的监督样本、生成候选或偏好对，须提供 field 指定的列表。
    :param field: 可选，要编码的列表字段，监督样本用 target，偏好对用 chosen 或 rejected。
    """
    source, codes = encode_lists(catalog, rows, field)
    return decoder_batch(source, codes)


def feature_batch(rows: Sequence[Mapping[str, Any]]) -> FeatureBatch:
    """只补齐变长序列。整批长期行为为空时仍需保留列宽。"""
    # 有效请求至少包含一次成熟曝光，短期序列始终非空。
    width = len(rows[0]['short'][0])

    def pad(field: str) -> Tensor:
        # 先把空历史恢复成 [0,列数]，才能与同批的非空历史沿序列轴一起补齐。
        return pad_sequence([torch.tensor(row[field], dtype=torch.long).reshape(-1, width)
                             for row in rows], batch_first=True)

    return FeatureBatch([row['user_id'] for row in rows],
                        torch.tensor([row['profile'] for row in rows]), pad('short'), pad('long'))


def training_batch(rows: Sequence[Mapping[str, Any]]) -> Batch:
    return (feature_batch(rows), torch.tensor([row['inputs'] for row in rows]),
            torch.tensor([row['labels'] for row in rows]))


def reward_batch(rows: Sequence[Mapping[str, Any]]) -> Batch:
    return (feature_batch(rows), torch.tensor([row['codes'] for row in rows]),
            torch.tensor([row['reward'] for row in rows]))


def preference_batch(catalog: Catalog, rows: Sequence[Preference]) -> tuple[Batch, Batch]:
    """偏好对的两侧按相同顺序组批，保持请求逐条对应。"""
    chosen = batch(catalog, rows, CHOSEN)
    rejected = batch(catalog, rows, REJECTED)
    return chosen, rejected
