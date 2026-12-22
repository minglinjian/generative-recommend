"""OneRec 各入口共用的文件路径和命令行参数。"""
import argparse
from argparse import ArgumentParser
from pathlib import Path

from common.samples import Split
from . import V1, V2
from .features.schema import FULL, LONG_LIMIT, MODES, SHORT_LIMIT

DEFAULT_SEED = 42
DEFAULT_MIN_REWARD = 0.4
ROOT = Path('artifacts/onerec')
DATA = ROOT / 'shared/data'
QUANTIZER = Path('artifacts/rqkmeans')
V2_SFT = ROOT / V2 / 'sft/best.pt'
DENSE = ROOT / V1 / 'dense/best.pt'
MOE = ROOT / V1 / 'moe/best.pt'
REWARD_MODEL = ROOT / V1 / 'reward/best.pt'
ALIGNED = ROOT / V1 / 'alignment/best.pt'


def parser_for(description: str) -> ArgumentParser:
    """创建命令行解析器，让帮助页显示各选项的默认值。

    :param description: 命令行帮助页中的用途说明。
    :return: 显示选项默认值的会话实验解析器。
    """
    return argparse.ArgumentParser(description=description,
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)


def add_session_inputs(parser: ArgumentParser) -> None:
    """注册商品语义目录的路径选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--catalog', type=Path, default=DATA / 'catalog.json',
                        help='商品 ID 与语义 ID 的映射')


def add_test_input(parser: ArgumentParser) -> None:
    """注册含真实曝光反馈的测试样本路径选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--test-file', type=Path, default=DATA / f'{Split.TEST}.txt',
                        help='测试请求及真实反馈，用于计算评估指标')


def add_items(parser: ArgumentParser) -> None:
    """注册计算列表多样性所需的商品向量路径选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--items', type=Path, default=DATA / 'items.txt',
                        help='商品向量，用于计算推荐覆盖率和列表多样性')


def add_batch_size(parser: ArgumentParser) -> None:
    """注册每批处理的会话数选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--batch-size', type=int, default=16, help='每批处理的样本数')


def add_threads(parser: ArgumentParser) -> None:
    """注册 CPU 计算线程数选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')


def add_beam_width(parser: ArgumentParser) -> None:
    """注册每步解码保留的候选路径数选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--beam-width', type=int, default=5, help='束搜索每步保留的候选路径数')


def add_min_reward(parser: ArgumentParser) -> None:
    """注册筛选监督训练会话的最低奖励选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--min-reward', type=float, default=DEFAULT_MIN_REWARD,
                        help='监督训练只使用奖励达到此阈值的会话')


def add_behavior_limits(parser: ArgumentParser) -> None:
    """样本窗口与模型的位置表共用相同的容量配置。"""
    parser.add_argument('--short-limit', type=int, default=SHORT_LIMIT, help='短期最近曝光数')
    parser.add_argument('--long-limit', type=int, default=LONG_LIMIT, help='更早的有效行为数上限')


def add_model_dimensions(parser: ArgumentParser) -> None:
    """注册特征模式和模型隐藏维度选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--feature-mode', choices=MODES, default=FULL, help='仅历史、历史加画像或完整三路特征')
    parser.add_argument('--user-id', action='store_true', help='额外学习训练用户身份向量')
    parser.add_argument('--d-model', type=int, default=32, help='模型隐藏维度')


def training_parser(description: str, *, offline: bool = True,
                    output_help: str = '保存最优权重、训练记录和摘要的目录') -> ArgumentParser:
    """创建含数据路径、输出目录和优化参数的会话训练解析器。

    :param description: 命令行帮助页中的用途说明。
    :param offline: 是否从训练文件读取曝光，在线模拟只读取验证文件。
    :param output_help: 可选，帮助页中对输出目录用途的说明。
    """
    parser = parser_for(description)
    if offline:
        parser.add_argument('--train-file', type=Path, default=DATA / f'{Split.TRAIN}.txt',
                            help='已编码的训练样本')
    parser.add_argument('--validation-file', type=Path, default=DATA / f'{Split.VALIDATION}.txt',
                        help='验证请求，用于每轮评估和选择最优模型')
    parser.add_argument('--output-dir', required=True, type=Path, default=argparse.SUPPRESS,
                        help=output_help)
    parser.add_argument('--epochs', type=int, default=3, help='训练轮数，对齐时为每轮偏好采样后的训练轮数')
    add_batch_size(parser)
    parser.add_argument('--learning-rate', type=float, default=0.001, help='优化器学习率')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='模型初始化及训练样本打乱的随机种子')
    add_threads(parser)
    return parser
