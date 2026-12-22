"""共享商品准备：固定随机切分并落盘可读样本。"""
from typing import Optional

import torch

from common.samples import Split
from common.schema import FilePath, ItemRow, Manifest
from common.validation import integer

from .dataset import load_items
from .preprocessing import fit_standardizer, standardize
from .synthetic import generate_items


def validate_embeddings(x: torch.Tensor, dim: int) -> None:
    """检查商品向量是否为非空、列数匹配且数值有限的浮点矩阵。

    :param x: 每行一个样本的浮点特征矩阵 [N,D]。
    :param dim: 输入矩阵应有的特征列数。
    :raises ValueError: 输入形状、数据类型或有限性不符合要求。
    """
    integer(dim, 'Embedding 维度', 1)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != dim:
        raise ValueError(f"Embedding 必须为非空的 [N, {dim}] 张量")
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("Embedding 必须是有限浮点数")


def prepare_items(
    output_dir: FilePath,
    source: Optional[FilePath] = None,
    n_items: int = 10000,
    input_dim: int = 128,
    seed: int = 42,
    mode: str = 'clustered',
) -> Manifest:
    """按商品随机 80/10/10 切分，两个量化算法可共享同一份准备结果。

    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param source: 外部商品向量文件，省略时按模拟参数生成。
    :param n_items: 可选，模拟商品库的商品数量。
    :param input_dim: 可选，每条样本的输入特征维度。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param mode: 商品向量生成方式，可选择聚类分布或高斯分布。
    """
    from common.json_io import write_lines
    from common.samples import save_samples
    integer(seed, '随机种子', 0)
    items = load_items(source) if source else generate_items(n_items, input_dim, seed, mode)
    x, ids = items['embeddings'], items['item_ids']
    validate_embeddings(x, x.shape[1])
    if len(set(ids.tolist())) != len(ids):
        raise ValueError('商品 ID 重复会导致切分交叉')
    if len(x) < 10:
        raise ValueError('三路切分至少需要 10 个商品')
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).tolist()
    rows = [ItemRow(item_id=item, embedding=vector) for item, vector in zip(ids.tolist(), x.tolist())]
    first, second = int(len(x)*.8), int(len(x)*.9)
    # 仅用训练商品拟合标准化参数，导出时仍使用原始商品库。
    mean, std = fit_standardizer(x[order[:first]])
    normalized = standardize(x, mean, std).tolist()
    splits = {name: [ItemRow(item_id=rows[i]['item_id'], embedding=normalized[i]) for i in indices] for name, indices in
              zip(Split.ALL, (order[:first], order[first:second], order[second:]))}
    manifest = save_samples(output_dir, 'item_quantization', splits,
                            dict(seed=seed, split_rule='item_random_80_10_10', input_dim=x.shape[1],
                                 source=str(source) if source else None, mode=mode if source is None else None),
                            write_assets=lambda directory: write_lines(directory / "items.txt", rows),
                            input_config=dict(mean=mean.tolist(), std=std.tolist()))
    return manifest


def prepare_main() -> None:
    """解析商品来源和模拟参数，写出商品库与固定切分。"""
    from common.cli import parser_for
    parser = parser_for('准备量化模型的商品 TXT 三路样本')
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--source', help='已有 item_id/embedding TXT；省略则模拟')
    parser.add_argument('--n-items', type=int, default=10000, help='模拟商品数')
    parser.add_argument('--input-dim', type=int, default=128, help='模拟商品向量维度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--mode', choices=['clustered', 'gaussian'], default='clustered', help='模拟向量分布')
    prepare_items(**vars(parser.parse_args()))
