"""校验权重与输入协议，恢复模型。"""
import torch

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
