"""商品内容模拟器：不依赖量化模型，不负责切分。"""
import torch

from common.schema import SimulatedItems
from common.validation import integer


def generate_items(
    n_items: int = 10000,
    input_dim: int = 128,
    seed: int = 42,
    mode: str = 'clustered',
) -> SimulatedItems:
    """按指定分布生成可复现的商品向量。

    :param n_items: 可选，模拟商品库的商品数量。
    :param input_dim: 可选，每条样本的输入特征维度。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param mode: 商品向量生成方式，可选择聚类分布或高斯分布。
    :return: 商品 ID、浮点特征矩阵和本次模拟的种子与分布名称。
    """
    integer(n_items, "商品数量", 10)
    integer(input_dim, "向量维度", 1)
    integer(seed, "随机种子", 0)
    if mode not in ('clustered', 'gaussian'):
        raise ValueError("数据模式必须为 clustered 或 gaussian")
    generator = torch.Generator().manual_seed(seed)
    if mode == 'clustered':
        # 每个商品在所属类别的中心附近波动，类别与量化码本无关。
        centers = torch.randn(min(40, n_items), input_dim, generator=generator)
        labels = torch.randint(len(centers), (n_items,), generator=generator)
        embeddings = centers[labels] + 0.2 * torch.randn(n_items, input_dim, generator=generator)
    else:
        embeddings = torch.randn(n_items, input_dim, generator=generator)
    return dict(embeddings=embeddings.float(), item_ids=torch.arange(n_items),
                seed=seed, mode=mode)
