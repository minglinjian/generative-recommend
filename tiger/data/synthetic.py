"""从连续 Item 内容构造交互，不接触 SID 或推荐模型。"""

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from common.cli import RQ_VAE, parser_for
from common.schema import UserHistories
from tiger.data.sequences import save_sequences


def generate_sequences(
    embeddings: Tensor,
    item_ids: Tensor,
    n_users: int = 1000,
    min_length: int = 20,
    max_length: int = 50,
    seed: int = 42,
) -> UserHistories:
    """从连续向量的相似度、流行度和用户兴趣中采样有序交互。

    :param embeddings: 每行一件商品的连续特征矩阵 [N,D]。
    :param item_ids: 商品库中的外部商品 ID。
    :param n_users: 可选，模拟用户数。
    :param min_length: 可选，每个用户至少生成的交互数。
    :param max_length: 可选，每个用户最多生成的交互数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :return: 从模拟用户 ID 到按发生顺序排列的商品 ID 列表的映射。
    """
    if (embeddings.ndim != 2 or min(embeddings.shape) <= 0
            or not embeddings.is_floating_point() or not torch.isfinite(embeddings).all()):
        raise ValueError('Item Embedding 必须是非空有限浮点矩阵')
    if (item_ids.ndim != 1 or item_ids.dtype != torch.int64
            or len(item_ids) != len(embeddings) or len(item_ids.unique()) != len(item_ids)):
        raise ValueError('Item ID 必须是与 Embedding 等长的唯一 int64 向量')
    if n_users <= 0 or min_length < 4 or max_length < min_length:
        raise ValueError('用户数必须为正，交互长度范围必须有效且至少为四')
    if not 0 <= seed < 2**32:
        raise ValueError('随机种子必须位于 0 到 2^32-1')
    generator = torch.Generator().manual_seed(seed)
    x = embeddings.detach().cpu().float()
    # 内容相似性定义兴趣，而不是对 SID 或下一 Item 预设确定性规则。
    features = F.normalize(x - x.mean(0), dim=1)
    ids = item_ids.cpu().tolist()
    popularity = torch.randn(len(ids), generator=generator).clamp(-2, 2)
    sequences = {}
    for user in range(n_users):
        anchors = torch.randint(len(ids), (3,), generator=generator)
        preference = F.normalize(features[anchors].mean(0), dim=0)
        long_term = features @ preference
        current = features[anchors[0]]
        length = int(torch.randint(min_length, max_length + 1, (), generator=generator))
        history = []
        for _ in range(length):
            logits = 3.0 * long_term + 2.0 * (features @ current) + 0.5 * popularity
            probabilities = 0.9 * logits.softmax(0) + 0.1 / len(ids)
            selected = int(torch.multinomial(probabilities, 1, generator=generator))
            history.append(ids[selected])
            current = F.normalize(0.6 * current + 0.4 * features[selected], dim=0)
        sequences[user] = history
    return sequences


def main() -> None:
    """解析命令行选项，基于 Item 内容生成模拟用户交互。"""
    parser = parser_for('基于 Item 内容生成模拟用户交互')
    parser.add_argument('--items', type=Path, default=RQ_VAE / 'data/items.txt',
                        help='含 item_id 和 embedding 的 TXT 文件')
    parser.add_argument('--output', required=True, help='新的序列 JSON 文件')
    parser.add_argument('--n-users', type=int, default=1000, help='用户数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    if Path(args.output).exists():
        raise ValueError('输出文件已存在，请使用新路径')
    from common.items.dataset import load_items
    data = load_items(args.items)
    sequences = generate_sequences(data['embeddings'], data['item_ids'], args.n_users, seed=args.seed)
    save_sequences(args.output, sequences)
    print(f'已生成 {len(sequences)} 个用户的交互序列')


if __name__ == '__main__':
    main()
