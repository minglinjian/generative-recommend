"""加载 MTGR 固定权重，按单请求共享历史并输出候选三目标分数。"""
import json
from pathlib import Path
from typing import Union, cast, overload

import torch

from common.cli import MTGR, MTGR_REQUEST, parser_for
from common.json_io import fingerprint, read_lines
from common.runtime import evaluation_mode, load_checkpoint
from common.schema import Checkpoint, FilePath, model_inputs
from common.validation import integer
from din.model import DINRanker
from hstu.data.events import ACTIONS, ItemIndex
from hstu.data.schema import RankedItem
from mtgr.schema import FeatureSchema, TokenGroup, WindowReference, WindowRequest

from .data.windows import WindowBuilder
from .data.dataset import (
    MODEL_INPUTS,
    WindowDataset,
    collate_windows,
)
from .model import MTGRRanker


@overload
def load_ranker(
    checkpoint: FilePath, *, model_type: str = "mtgr", model_class: type[MTGRRanker] = MTGRRanker,
) -> tuple[MTGRRanker, Checkpoint]: ...


@overload
def load_ranker(
    checkpoint: FilePath, *, model_type: str, model_class: type[DINRanker],
) -> tuple[DINRanker, Checkpoint]: ...


def load_ranker(
    checkpoint: FilePath,
    *,
    model_type: str = "mtgr",
    model_class: Union[type[MTGRRanker], type[DINRanker]] = MTGRRanker,
) -> tuple[Union[MTGRRanker, DINRanker], Checkpoint]:
    """核对模型类型、商品映射和特征协议后重建模型；不恢复训练优化器。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param model_type: 可选，预期的模型标识，用于校验权重归属。
    :param model_class: 可选，根据权重配置重建排序器的模型类。
    :return: 重建的排序器以及通过校验的权重字典。
    """
    state = load_checkpoint(checkpoint)
    if state.get('version') != 1 or state.get('model_type') != model_type:
        raise ValueError('不支持的 MTGR checkpoint 类型或版本')
    meta = state['input_config']
    items = meta['items']
    index = ItemIndex(meta['item_ids'])
    if (fingerprint(items) != meta['item_fingerprint'] or sorted(row['item_id'] for row in items) != index.item_ids
            or len(index.item_ids) != state['model_config']['num_items'] or meta['feature_version'] != FeatureSchema.VERSION):
        raise ValueError('checkpoint 商品或特征协议不一致')
    model = model_class(**state['model_config'])
    model.load_state_dict(state['model_state'])
    # 编码统计既存于配置也存于模型 buffer，两者不能悄然分叉。
    expected = state['model_config']['feature_state']
    if (not torch.equal(model.tokenizer.means, torch.tensor(expected['means'], dtype=torch.float32))
            or not torch.equal(model.tokenizer.scales, torch.tensor(expected['scales'], dtype=torch.float32))
            or model.tokenizer.category_values.tolist() != expected['categories']):
        raise ValueError('checkpoint 特征统计与权重不一致')
    return model, state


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
    model: Union[MTGRRanker, DINRanker],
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


def main() -> None:
    """加载 MTGR 权重，对命令行指定的单条请求排序并输出结果。"""
    parser = parser_for('MTGR 单请求候选精排')
    parser.add_argument('--checkpoint', type=Path, default=MTGR / 'model/best.pt', help='要加载的模型权重')
    parser.add_argument('--request', type=Path, default=MTGR_REQUEST,
                        help='一行 JSON 请求，协议见 mtgr/README.md')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
    args = parser.parse_args()
    integer(args.threads, '线程数', 1)
    torch.set_num_threads(args.threads)
    model, state = load_ranker(args.checkpoint)
    requests = cast(list[WindowRequest], read_lines(args.request))
    request, = requests
    result = rank_request(model, state, request)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
