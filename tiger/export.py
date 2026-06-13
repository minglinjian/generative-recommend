"""加载绑定 SID 目录的推荐模型，并对给定历史生成 Item。"""

import json
from pathlib import Path

import torch

from common.cli import TIGER, parser_for
from common.runtime import resolve_device
from common.schema import Checkpoint, FilePath
from semantic_ids.catalog import Catalog

from .generation import Generator
from .model import GenerativeRecommender


def load_recommender(
    checkpoint: FilePath,
    catalog_path: FilePath,
    device: str = 'cpu',
) -> tuple[Generator, Checkpoint]:
    """校验权重与商品目录绑定关系，返回可直接推荐的生成器和权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param catalog_path: 商品语义目录 JSON 文件路径。
    :param device: 可选，执行张量计算的设备。
    :raises ValueError: 权重版本或商品目录指纹不匹配。
    """
    catalog = Catalog.load(catalog_path)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('version') != 1 or state.get('catalog_fingerprint') != catalog.fingerprint:
        raise ValueError('推荐 checkpoint 版本或绑定的 SID 目录不匹配')
    model = GenerativeRecommender(**state['model_config']).to(resolve_device(device))
    model.load_state_dict(state['model_state'])
    model.eval()
    return Generator(model, catalog), state


def main() -> None:
    """解析命令行选项，根据有序 Item 历史生成推荐。"""
    parser = parser_for('根据有序 Item 历史生成推荐')
    parser.add_argument('--checkpoint', type=Path, default=TIGER / 'model/best.pt', help='推荐模型 best.pt')
    parser.add_argument('--catalog', type=Path, default=TIGER / 'model/catalog.json',
                        help='对应的 catalog.json')
    parser.add_argument('--history', type=int, nargs='+', required=True, help='从早到晚的 Item ID')
    parser.add_argument('--top-k', type=int, default=10, help='返回数量上限')
    parser.add_argument('--beam-width', type=int, default=20, help='搜索宽度，至少为 top-k')
    parser.add_argument('--device', default='cpu', help='cpu、cuda 或 mps')
    parser.add_argument('--threads', type=int, default=1, help='CPU 线程数')
    args = parser.parse_args()
    if args.threads <= 0:
        raise ValueError('线程数必须为正数')
    torch.set_num_threads(args.threads)
    generator, _ = load_recommender(args.checkpoint, args.catalog, args.device)
    result = generator.recommend([args.history], args.top_k, args.beam_width)[0]
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
