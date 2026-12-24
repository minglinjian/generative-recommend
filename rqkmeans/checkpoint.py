"""校验权重与输入协议，恢复模型。"""
from common.runtime import load_checkpoint
from common.schema import Checkpoint, FilePath

from .model import BalancedRQKMeans


def load_model(checkpoint: FilePath) -> tuple[BalancedRQKMeans, Checkpoint]:
    """核对独立保存的码本数量与形状，返回恢复的量化器及原始权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    state = load_checkpoint(checkpoint)
    if state.get('algorithm') != 'balanced_rqkmeans' or type(state.get('version')) is not int or state['version'] != 1:
        raise ValueError('不支持的聚类模型类型或版本')
    model = BalancedRQKMeans(**state['model_config'])
    centers, biases = state['centers'], state['biases']
    if len(centers) != model.config['num_codebooks'] or len(biases) != len(centers):
        raise ValueError('模型码本数量不匹配')
    dim = state['mean'].numel()
    for center, bias in zip(centers, biases):
        if center.shape != (model.config['codebook_size'], dim) or bias.shape != (len(center),):
            raise ValueError('模型中心或偏置形状不匹配')
    model.centers = [center.double() for center in centers]
    model.biases = [bias.double() for bias in biases]
    return model, state
