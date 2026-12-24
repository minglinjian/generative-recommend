"""用窗口协议构造请求并对候选打分。"""
from typing import cast

import torch

from common.runtime import evaluation_mode
from common.schema import Checkpoint, model_inputs
from common.ranking import ACTIONS
from hstu.data.events import ItemIndex
from hstu.data.schema import RankedItem
from mtgr.schema import TokenGroup, WindowReference, WindowRequest

from .data.windows import WindowBuilder
from .data.dataset import (
    MODEL_INPUTS,
    WindowDataset,
    collate_windows,
)


def request_dataset(request: WindowRequest, state: Checkpoint) -> WindowDataset:
    """外部请求使用曝光时点特征；完整历史只需包含所需静态尾部和窗口内前缀。

    profile 为窗口起点前的三维统计，features 是每候选五维数值，均由上游提供。
    因截取历史不足以重算全量交叉统计，推理不擅自重算这些字段。

    :param request: 包含请求时间、历史与候选商品的单次请求。
    :param state: 与当前模型匹配的权重文件内容及配套配置。
    :return: 只包含当前请求所在窗口的数据集。
    """
    meta = state['input_config']
    index = ItemIndex(meta['item_ids'])
    user = request['user_id']
    candidates = request['candidates']
    history = request['history']
    reference = dict(request, history_end=len(history), labels=[[0.] * len(ACTIONS) for _ in candidates],
                     mask=[[False] * len(ACTIONS) for _ in candidates])
    reference.pop('history')
    config = state['model_config']
    windows = WindowBuilder([cast(WindowReference, reference)], {user: history}, index,
                            meta['items'], config['max_history']).build()
    return WindowDataset(windows, config['max_tokens'])


def rank_request(
    model: torch.nn.Module,
    state: Checkpoint,
    request: WindowRequest,
) -> list[RankedItem]:
    """一次计算所有候选，按三概率等权平均降序排列；同分按外部 Item ID 排序。

    :param model: 由 load_ranker 重建且与 state 配套的排序模型。
    :param state: 与当前模型匹配的权重文件内容及配套配置。
    :param request: 包含请求时间、历史与候选商品的单次请求。
    :return: 按综合分数降序排列的商品、逐任务概率和综合分数。
    """
    dataset = request_dataset(request, state)
    batch = collate_windows([dataset[0]])
    with evaluation_mode(model), torch.inference_mode():
        probabilities = model(**model_inputs(batch, MODEL_INPUTS))[batch['groups'] == TokenGroup.TARGET].sigmoid().tolist()
    results: list[RankedItem] = [dict(item_id=item, probabilities=dict(zip(ACTIONS, values)), score=sum(values) / len(ACTIONS))
               for item, values in zip(request['candidates'], probabilities)]
    return sorted(results, key=lambda row: (-row['score'], row['item_id']))
