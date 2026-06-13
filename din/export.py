"""DIN 独立加载与推理，沿用曝光请求协议。"""
import json
from pathlib import Path
from typing import cast

import torch

from common.cli import DIN, MTGR_REQUEST, parser_for
from common.json_io import read_lines
from common.schema import Checkpoint, FilePath
from common.validation import integer
from mtgr.export import load_ranker as load_model
from mtgr.export import rank_request
from mtgr.schema import WindowRequest

from .model import DINRanker


def load_ranker(checkpoint: FilePath) -> tuple[DINRanker, Checkpoint]:
    """验证 DIN 权重与窗口特征配置，返回重建的学生模型和原始权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    return load_model(checkpoint, model_type="din", model_class=DINRanker)


def main() -> None:
    """加载 DIN 权重，对命令行指定的单条请求排序并输出结果。"""
    parser = parser_for('DIN 单请求候选精排')
    parser.add_argument('--checkpoint', type=Path, default=DIN / 'baseline/best.pt', help='要加载的模型权重')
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
