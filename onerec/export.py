"""从商品历史生成有序列表。"""
import json
from pathlib import Path

import torch

from common.json_io import read_lines
from common.validation import integer
from semantic_ids.catalog import Catalog

from .data.dataset import watched_items
from .features.schema import split_context

from .cli import ALIGNED, add_beam_width, add_threads, parser_for
from .experiment import restore
from .generation import Generator


def main() -> None:
    """解析命令行选项，生成完整推荐列表，分数为整条路径的对数概率。"""
    parser = parser_for('生成完整推荐列表，分数为整条路径的对数概率')
    parser.add_argument('--checkpoint', type=Path, default=ALIGNED, help='生成推荐列表的模型权重')
    parser.add_argument('--catalog', type=Path, default=ALIGNED.with_name('catalog.json'),
                        help='与生成模型匹配的商品语义 ID 映射')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--request', type=Path, help='含画像、请求时间和历史曝光的单行 JSON')
    inputs.add_argument('--history', type=int, nargs='+', help='按观看时间从早到晚排列的商品 ID')
    add_beam_width(parser)
    parser.add_argument('--filter-history', action='store_true', help='排除历史中已看过的商品')
    add_threads(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    catalog = Catalog.load(args.catalog)
    generator = Generator(restore(args.checkpoint, catalog), catalog)
    contexts = None
    if args.request:
        requests = read_lines(args.request)
        if len(requests) != 1:
            raise ValueError('推理文件仅接受一条请求')
        request = requests[0]
        events = request['events']
        if not events:
            raise ValueError('历史曝光不能为空')
        for event in events:
            if integer(event['item_id'], '商品 ID') not in catalog.item_to_sid:
                raise ValueError('曝光商品不在目录内')
            if (integer(event['watch'], '观看时长', 0) > integer(event['duration'], '视频时长', 1)
                    or type(event['liked']) is not bool):
                raise ValueError('观看时长或点赞字段无效')
            integer(event['timestamp'], '曝光时间', 0)
            integer(event['mature_at'], '反馈成熟时间', 1)
        windows = generator.model.config['windows']
        contexts = [split_context(request['profile'], integer(request['timestamp'], '请求时间', 0),
                                  events, windows)]
        args.history = watched_items(events, windows['skip_seconds'])
    choices = generator.recommend([args.history], args.beam_width, args.filter_history, contexts)[0]
    print(json.dumps(dict(history=args.history, recommendations=choices), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
