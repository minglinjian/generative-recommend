"""会话实验的运行参数、批次更新和权重绑定。"""
from argparse import Namespace
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Final, Literal, Optional, TypeVar, Union, overload

import torch
from torch import Tensor
from torch.optim import Optimizer

from common.samples import Split
from common.runtime import load_checkpoint
from common.schema import FilePath
from common.training import TrainingOutput, validate_training_options
from common.validation import integer
from semantic_ids.catalog import Catalog

from .data.dataset import SessionData
from .features.schema import HISTORY
from .model import OneRecBase
from .v1.model import OneRecV1
from .v1.reward.model import RewardModel
from .v2.model import OneRecV2

T = TypeVar('T')


VERSION = 2
POLICY: Final = 'onerec'
REWARD: Final = 'session_reward'


def setup(
    args: Namespace,
    *,
    test_file: Optional[Path] = None,
    items_file: Optional[Path] = None,
) -> SessionData:
    """校验训练选项，设置 PyTorch 线程数和随机种子，返回准备好的会话数据。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :param test_file: 可选，需要加载的测试样本文件。
    :param items_file: 可选，与目录匹配的商品向量文件，用于计算覆盖率和多样性。
    """
    validate_training_options(args.epochs, args.batch_size, args.learning_rate, args.seed, args.threads)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    return SessionData(train_file=args.train_file, validation_file=args.validation_file,
                       sequences_file=args.sequences_file, catalog_file=args.catalog,
                       test_file=test_file, items_file=items_file)


def dimensions(data: SessionData, args: Namespace) -> dict[str, Any]:
    """根据商品目录和会话规则推导生成模型与奖励模型共用的构造参数。

    :param data: 已加载的会话数据和与之绑定的商品目录。
    :param args: 给出最大历史长度和隐藏维度的训练参数。
    """
    if args.user_id and args.feature_mode == HISTORY:
        raise ValueError('仅历史模式不使用用户身份向量')
    user_ids = sorted({row['user_id'] for row in data.references[Split.TRAIN]}) if args.user_id else None
    return dict(windows=data.windows, feature_mode=args.feature_mode, user_ids=user_ids,
                vocab_size=data.catalog.vocabulary.size, sid_length=len(data.catalog.sizes),
                session_size=data.size, max_history=integer(args.max_history, '最大历史', 1),
                d_model=integer(args.d_model, '隐藏维度', 1))


def batches(rows: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """按原顺序分批切片，保留末尾不足一批的样本。

    :param rows: 支持切片的有序样本序列。
    :param size: 每批最多包含的样本数，须为正整数。
    :yield: 原序列中连续的一批样本。
    """
    integer(size, '批量大小', 1)
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def update(model: Union[OneRecBase, RewardModel], optimizer: Optimizer, loss: Tensor) -> None:
    """清空旧梯度，反向传播并裁剪梯度范数，随后更新一次模型参数。

    :param model: 当前训练的生成策略或奖励模型。
    :param optimizer: 执行参数更新的优化器。
    :param loss: 本批次待反向传播的标量损失。
    """
    if not torch.isfinite(loss):
        raise RuntimeError('会话训练损失非有限')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    if isinstance(model, OneRecV2):
        model.balance_experts()


def output_for(
    args: Namespace,
    data: SessionData,
    model: Union[OneRecBase, RewardModel],
    task: str,
) -> TrainingOutput:
    """将商品目录写入实验目录，并返回绑定模型配置和数据指纹的训练记录器。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :param data: 已加载的会话数据和与之绑定的商品目录。
    :param model: 当前训练的生成策略或奖励模型。
    :param task: 数据或权重所属的任务标识。
    """
    data.catalog.save(args.output_dir / 'catalog.json')
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    architecture = model.architecture if isinstance(model, OneRecBase) else REWARD
    return TrainingOutput(args.output_dir, architecture=architecture, task=task, version=VERSION, model_config=model.config,
                          data_id=data.identity, catalog=data.catalog.fingerprint, options=options)


@overload
def restore(
    path: FilePath, catalog: Catalog, task: Literal['onerec'] = POLICY,
    data: Optional[SessionData] = None,
) -> OneRecBase: ...


@overload
def restore(
    path: FilePath, catalog: Catalog, task: Literal['session_reward'],
    data: Optional[SessionData] = None,
) -> RewardModel: ...


def restore(
    path: FilePath,
    catalog: Catalog,
    task: str = POLICY,
    data: Optional[SessionData] = None,
) -> Union[OneRecBase, RewardModel]:
    """核对权重的任务、目录和会话长度，返回评估模式下的生成模型或奖励模型。

    :param path: 已保存的生成策略或奖励模型权重路径。
    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param task: 可选，数据或权重所属的任务标识。
    :param data: 可选，提供时额外核对会话长度。
    :raises ValueError: 权重版本、任务、目录或会话数据不匹配。
    """
    state = load_checkpoint(path)
    if state['version'] != VERSION or state['task'] != task or state['catalog'] != catalog.fingerprint:
        raise ValueError('权重版本、任务或 SID 目录不匹配')
    config = state['model_config']
    if data is not None and config.get('windows') != data.windows:
        raise ValueError('模型和数据的用户行为窗口不一致')
    if data is not None and config['session_size'] != data.size:
        raise ValueError('权重和数据的会话长度不一致')
    if task == REWARD:
        model: Union[OneRecBase, RewardModel] = RewardModel(**config)
    else:
        family = state.get('architecture')
        if family == OneRecV2.architecture and 'kv_heads' in config:
            model = OneRecV2(**config)
        elif family == OneRecV1.architecture and 'kv_heads' not in config:
            model = OneRecV1(**config)
        else:
            raise ValueError('生成模型架构未知或与配置不一致')
    model.load_state_dict(state['model_state'])
    return model.eval()
