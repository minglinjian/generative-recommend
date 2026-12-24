"""校验权重与输入协议，恢复模型。"""
from common.runtime import load_checkpoint
from common.schema import Checkpoint, FilePath
from hstu.data import RETRIEVAL_TASK
from hstu.data.events import ItemIndex

from .model import HSTURetriever


def load_model(path: FilePath) -> tuple[HSTURetriever, Checkpoint]:
    """核对商品映射，返回评估模式的召回模型及其权重字典。

    :param path: 要读取的文件路径。
    """
    state = load_checkpoint(path)
    if type(state.get('version')) is not int or state['version'] != 1 or state.get('model_type') != RETRIEVAL_TASK:
        raise ValueError('召回 checkpoint 类型或版本无效')
    index = ItemIndex(state['item_ids'])
    if index.fingerprint != state['item_fingerprint'] or len(index.item_ids) != state['model_config']['num_items']:
        raise ValueError('商品映射不一致')
    model = HSTURetriever(**state['model_config'])
    model.load_state_dict(state['model_state'])
    return model.eval(), state
