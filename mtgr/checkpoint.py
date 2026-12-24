"""校验权重与输入协议，恢复模型。"""

import torch

from common.json_io import fingerprint
from common.runtime import load_checkpoint
from common.schema import Checkpoint, FilePath
from hstu.data.events import ItemIndex
from mtgr.schema import FeatureSchema

from .model import MTGRRanker
from .tokenizer import FeatureTokenizer


def load_window_checkpoint(checkpoint: FilePath, model_type: str) -> Checkpoint:
    """校验窗口排序权重的模型类型、商品映射和特征协议。"""
    state = load_checkpoint(checkpoint)
    if state.get('version') != 1 or state.get('model_type') != model_type:
        raise ValueError('不支持的窗口排序 checkpoint 类型或版本')
    meta = state['input_config']
    items = meta['items']
    index = ItemIndex(meta['item_ids'])
    if (fingerprint(items) != meta['item_fingerprint'] or sorted(row['item_id'] for row in items) != index.item_ids
            or len(index.item_ids) != state['model_config']['num_items'] or meta['feature_version'] != FeatureSchema.VERSION):
        raise ValueError('checkpoint 商品或特征协议不一致')
    return state


def validate_tokenizer(tokenizer: FeatureTokenizer, state: Checkpoint) -> None:
    """对照配置校验从权重恢复的特征统计。"""
    expected = state['model_config']['feature_state']
    if (not torch.equal(tokenizer.means, torch.tensor(expected['means'], dtype=torch.float32))
            or not torch.equal(tokenizer.scales, torch.tensor(expected['scales'], dtype=torch.float32))
            or tokenizer.category_values.tolist() != expected['categories']):
        raise ValueError('checkpoint 特征统计与权重不一致')


def load_ranker(checkpoint: FilePath) -> tuple[MTGRRanker, Checkpoint]:
    """恢复 MTGR 排序模型及输入配置。"""
    state = load_window_checkpoint(checkpoint, 'mtgr')
    model = MTGRRanker(**state['model_config'])
    model.load_state_dict(state['model_state'])
    validate_tokenizer(model.tokenizer, state)
    return model, state
