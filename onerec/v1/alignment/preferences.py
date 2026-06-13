"""当前策略生成整组候选，冻结奖励模型只在相同历史内比较列表。"""
from collections.abc import Sequence
from typing import Final

import torch

from onerec.data.schema import CandidateList, Preference, SessionExample
from onerec.v1.model import OneRecV1
from onerec.v1.reward.model import RewardModel

from onerec.data.dataset import SessionData, encode_lists
from onerec.experiment import batches
from onerec.generation import Generator

CHOSEN: Final = 'chosen'
REJECTED: Final = 'rejected'


@torch.inference_mode()
def preferences(
    model: OneRecV1,
    reward: RewardModel,
    data: SessionData,
    rows: Sequence[SessionExample],
    beam_width: int,
    batch_size: int,
    min_margin: float,
) -> list[Preference]:
    """对同一历史生成候选列表，取奖励最高和最低的两条构成偏好对。

    :param model: 生成候选列表的当前策略，须与奖励模型共用商品目录。
    :param reward: 冻结的奖励模型，用于比较同一历史下的完整列表。
    :param data: 已加载的会话数据和与之绑定的商品目录。
    :param rows: 本次处理的会话样本，历史均截断在曝光之前。
    :param beam_width: 每个请求在每步解码后最多保留的候选路径数。
    :param batch_size: 单批最多处理的样本数，须为正整数。
    :param min_margin: 最高与最低预测奖励之差必须严格超过的阈值。
    :return: 通过最小奖励差筛选的偏好对，保留历史、会话编号及双方奖励。
    :raises ValueError: 所有候选的奖励差均未超过阈值。
    """
    generator = Generator(model, data.catalog)
    pairs: list[Preference] = []
    for group in batches(rows, batch_size):
        lists = generator.recommend([r['history'] for r in group], beam_width,
                                    contexts=[r['context'] for r in group])
        candidates = [CandidateList(context=r['context'], history=r['history'], target=c['items'])
                      for r, choices in zip(group, lists) for c in choices]
        scores = reward(*encode_lists(data.catalog, candidates, reward.config['max_history']))
        if not torch.isfinite(scores).all():
            raise RuntimeError('候选奖励非有限')
        for row, choices, values in zip(group, lists, scores.split([len(c) for c in lists])):
            high, low = values.argmax().item(), values.argmin().item()
            margin = (values[high] - values[low]).item()
            if margin <= min_margin:
                continue
            pairs.append({
                'session_id': row['session_id'], 'history': row['history'], 'context': row['context'],
                CHOSEN: choices[high]['items'], REJECTED: choices[low]['items'],
                'chosen_reward': values[high].item(), 'rejected_reward': values[low].item(),
                'margin': margin,
            })
    if not pairs:
        raise ValueError('未找到可区分的偏好对，请检查搜索宽度、奖励模型或最小分差')
    return pairs
