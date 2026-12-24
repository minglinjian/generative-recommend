"""校验权重与输入协议，恢复模型。"""
from common.schema import Checkpoint, FilePath
from mtgr.checkpoint import load_window_checkpoint, validate_tokenizer

from .model import DINRanker


def load_ranker(checkpoint: FilePath) -> tuple[DINRanker, Checkpoint]:
    """验证 DIN 权重与窗口特征配置，返回重建的学生模型和原始权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    state = load_window_checkpoint(checkpoint, 'din')
    model = DINRanker(**state['model_config'])
    model.load_state_dict(state['model_state'])
    validate_tokenizer(model.tokenizer, state)
    return model, state
