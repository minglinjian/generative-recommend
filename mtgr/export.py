"""加载 MTGR 固定权重，按单请求共享历史并输出候选三目标分数。"""
import json
from pathlib import Path
from typing import cast

import torch

from common.cli import MTGR, MTGR_REQUEST, parser_for
from common.json_io import read_lines
from common.validation import integer
from mtgr.schema import WindowRequest

from .checkpoint import load_ranker
from .inference import rank_request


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
