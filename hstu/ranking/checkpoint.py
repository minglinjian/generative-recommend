"""校验权重与输入协议，恢复模型。"""
from common.runtime import load_checkpoint
from common.schema import Checkpoint, FilePath
from hstu.data.events import ItemIndex

from .model import HSTURanker


def load_ranker(checkpoint: FilePath) -> tuple[HSTURanker, Checkpoint]:
    """从 checkpoint 在 CPU 上重建模型，返回 (model, state)。

    加载时核对商品映射，调用方负责传入配套的索引。
    不主动切换 eval 模式；推理函数负责临时切换。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    state = load_checkpoint(checkpoint)
    if type(state.get('version')) is not int or state['version'] != 1 or state.get('model_type') != 'hstu_multitask':
        raise ValueError('不支持的 HSTU checkpoint 类型或版本')
    index = ItemIndex(state['item_ids'])
    if index.fingerprint != state['item_fingerprint'] or len(index.item_ids) != state['model_config']['num_items']:
        raise ValueError('checkpoint 的 Item 映射指纹或规模不一致')
    model = HSTURanker(**state['model_config'])
    model.load_state_dict(state['model_state'])
    return model, state
