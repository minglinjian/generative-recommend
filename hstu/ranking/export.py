"""从固定 checkpoint 对外部候选进行独立打分与排序。"""
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

from common.cli import RANKING, parser_for
from common.json_io import read_lines
from common.runtime import evaluation_mode, load_checkpoint
from common.schema import Checkpoint, FilePath, model_inputs
from common.validation import integer
from hstu.data.events import ACTIONS, ItemIndex
from hstu.data.schema import RankedItem, RankingRequest
from hstu.inputs import collate_examples, encode_candidate
from hstu.ranking.metrics import validate_weights

from .model import MODEL_INPUTS, HSTURanker


def load_ranker(checkpoint: FilePath) -> tuple[HSTURanker, Checkpoint]:
    """从 checkpoint 在 CPU 上重建模型，返回 (model, state)。

    加载时核对商品映射，调用方负责传入配套的索引。
    不主动切换 eval 模式；推理函数负责临时切换。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    state = load_checkpoint(checkpoint)
    if type(state.get('version')) is not int or state['version'] != 1 or state.get('model_type') != 'hstu_multitask':
        raise ValueError('不支持的 HSTU checkpoint 类型或版本')
    index = ItemIndex(state['item_ids'])
    if index.fingerprint != state['item_fingerprint'] or len(index.item_ids) != state['model_config']['num_items']:
        raise ValueError('checkpoint 的 Item 映射指纹或规模不一致')
    model = HSTURanker(**state['model_config'])
    model.load_state_dict(state['model_state'])
    return model, state


def rank_request(
    model: HSTURanker,
    index: ItemIndex,
    request: RankingRequest,
    weights: Sequence[float] = (1,) * len(ACTIONS),
    batch_size: int = 64,
) -> list[RankedItem]:
    """对一个外部请求的候选独立打分，返回按分数降序排列的字典列表。

    model 应来自 load_ranker，index 必须与保存的 Item 映射一致；
    request 含 timestamp/history/candidates，weights 依次是点击/收藏/购买权重。
    每项输出 item_id、三概率 probabilities 和加权 score；同分按 Item ID 升序。
    batch_size 仅限制一次计算的候选数；不召回新 Item，不更新模型，结束后恢复模型模式。

    :param model: 与商品索引指纹匹配的已加载排序器。
    :param index: 将外部商品 ID 映射到模型内部索引的商品表。
    :param request: 包含请求时间、历史与候选商品的单次请求。
    :param weights: 可选，按 ACTIONS 排列的任务权重，须非负且总和为正。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    """
    integer(batch_size, '推理批量', 1)
    weights = validate_weights(weights)
    candidates = request['candidates']
    results: list[RankedItem] = []
    with evaluation_mode(model), torch.inference_mode():
        for start in range(0, len(candidates), batch_size):
            items = candidates[start:start + batch_size]
            rows = [encode_candidate(request['history'], item, request['timestamp'], index, model.config['max_history'])
                    for item in items]
            batch = collate_examples(rows)
            probabilities = model(**model_inputs(batch, MODEL_INPUTS)).sigmoid().tolist()
            for item, values in zip(items, probabilities):
                results.append(dict(item_id=item, probabilities=dict(zip(ACTIONS, values)),
                                    score=float(sum(value * weight for value, weight in zip(values, weights)))))
    return sorted(results, key=lambda row: (-row['score'], row['item_id']))


def main() -> None:
    """读取一行请求 TXT，重载模型并输出排序 JSON；缺省权重取自 checkpoint。"""
    parser = parser_for('HSTU：为外部候选输出三目标概率及排序结果')
    parser.add_argument('--checkpoint', type=Path, default=RANKING / 'model/best.pt',
                        help='HSTU best.pt')
    parser.add_argument('--request', type=Path, default=Path('examples/hstu/ranking/request.txt'),
                        help='含一行 JSON 的请求 TXT，包含 timestamp/history/candidates')
    parser.add_argument('--weights', type=float, nargs=len(ACTIONS), help='点击/收藏/购买排序权重，默认沿用训练配置')
    parser.add_argument('--batch-size', type=int, default=64, help='候选批量')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数')
    args = parser.parse_args()
    integer(args.threads, '线程数', 1)
    torch.set_num_threads(args.threads)
    model, state = load_ranker(args.checkpoint)
    requests = cast(list[RankingRequest], read_lines(args.request))
    request, = requests
    weights = state['training_config']['weights'] if args.weights is None else args.weights
    result = rank_request(model, ItemIndex(state['item_ids']), request, weights, args.batch_size)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
