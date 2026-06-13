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
        # 类别数和潜在空间不按码本容量设计，也不预先指定任何 SID。
        centers = 2 * torch.randn(40, 24, generator=generator)
        probabilities = torch.linspace(1., 3., 40)
        labels = torch.multinomial(probabilities, n_items, replacement=True, generator=generator)
        latent = centers[labels] + 0.7 * torch.randn(n_items, 24, generator=generator)
        projection = torch.randn(24, input_dim, generator=generator) / (24 ** 0.5)
        embeddings = latent @ projection + 0.1 * torch.randn(n_items, input_dim, generator=generator)
    else:
        embeddings = torch.randn(n_items, input_dim, generator=generator)
    return dict(embeddings=embeddings.float(), item_ids=torch.arange(n_items),
                seed=seed, mode=mode)
