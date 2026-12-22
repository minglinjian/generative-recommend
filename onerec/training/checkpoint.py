"""保存训练记录和模型权重，加载时核对架构与语义目录。"""
from argparse import Namespace
from pathlib import Path
from typing import Final, Literal, Union, overload

from common.runtime import load_checkpoint
from common.schema import FilePath
from common.training import TrainingOutput
from semantic_ids.catalog import Catalog

from onerec.modules.base import OneRecBase
from onerec.v1.model import OneRecV1
from onerec.v1.reward.model import RewardModel
from onerec.v2.model import OneRecV2


VERSION = 2
POLICY: Final = 'onerec'
REWARD: Final = 'session_reward'


def output_for(
    args: Namespace,
    catalog: str,
    model: Union[OneRecBase, RewardModel],
    task: str,
) -> TrainingOutput:
    """返回记录模型配置的训练记录器。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :param catalog: 模型使用的商品语义目录指纹。
    :param model: 当前训练的生成策略或奖励模型。
    :param task: 数据或权重所属的任务标识。
    """
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    architecture = model.architecture if isinstance(model, OneRecBase) else REWARD
    return TrainingOutput(args.output_dir, architecture=architecture, task=task, version=VERSION, model_config=model.config,
                          catalog=catalog, options=options)


@overload
def restore(
    path: FilePath, catalog: Catalog, task: Literal['onerec'] = POLICY,
) -> OneRecBase: ...


@overload
def restore(
    path: FilePath, catalog: Catalog, task: Literal['session_reward'],
) -> RewardModel: ...


def restore(
    path: FilePath,
    catalog: Catalog,
    task: str = POLICY,
) -> Union[OneRecBase, RewardModel]:
    """核对权重的任务和目录，返回评估模式下的生成模型或奖励模型。

    :param path: 已保存的生成策略或奖励模型权重路径。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param task: 可选，数据或权重所属的任务标识。
    :raises ValueError: 权重版本、任务或目录不匹配。
    """
    state = load_checkpoint(path)
    if state['version'] != VERSION or state['task'] != task or state['catalog'] != catalog.fingerprint:
        raise ValueError('权重版本、任务或 SID 目录不匹配')
    config = state['model_config']
    if task == REWARD:
        model: Union[OneRecBase, RewardModel] = RewardModel(**config)
    else:
        # kv_heads 是 V2 独有的配置项：架构字段必须与配置一致，防止把 V1 权重当作 V2 加载。
        family = state.get('architecture')
        if family == OneRecV2.architecture and 'kv_heads' in config:
            model = OneRecV2(**config)
        elif family == OneRecV1.architecture and 'kv_heads' not in config:
            model = OneRecV1(**config)
        else:
            raise ValueError('生成模型架构未知或与配置不一致')
    model.load_state_dict(state['model_state'])
    return model.eval()
