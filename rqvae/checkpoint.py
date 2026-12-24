"""校验权重与输入协议，恢复模型。"""
from common.runtime import load_checkpoint, resolve_device
from common.schema import Checkpoint, FilePath

from .model import RQVAE


def load_model(checkpoint: FilePath, device: str = 'cpu') -> tuple[RQVAE, Checkpoint]:
    """在指定设备重建量化模型，返回评估模式的模型和权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param device: 可选，执行张量计算的设备。
    """
    selected_device = resolve_device(device)
    state = load_checkpoint(checkpoint)
    model = RQVAE(**state['model_config']).to(selected_device)
    model.load_state_dict(state['model_state'])
    return model.eval(), state
