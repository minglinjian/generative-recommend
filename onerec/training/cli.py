"""OneRec 各入口共用的文件路径和命令行参数。"""
import argparse
from argparse import ArgumentParser
from pathlib import Path

from common.samples import Split
from onerec import V1, V2
from onerec.data.schema import EXPOSURES_FILE

DEFAULT_SEED = 42
ROOT = Path('artifacts/onerec')
DATA = ROOT / 'shared/data'
EXPOSURES = DATA / EXPOSURES_FILE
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


def add_model_dimensions(parser: ArgumentParser) -> None:
    """注册用户身份向量和模型隐藏维度选项。

    :param parser: 要原地添加选项的命令行解析器。
    """
    parser.add_argument('--user-id', action='store_true', help='额外学习训练用户身份向量')
    parser.add_argument('--d-model', type=int, default=32, help='模型隐藏维度')


def training_parser(description: str, *, train_file: Path = DATA / f'{Split.TRAIN}.txt',
                    output_help: str = '保存最优权重、训练记录和摘要的目录') -> ArgumentParser:
    """创建含数据路径、输出目录和优化参数的会话训练解析器。

    :param description: 命令行帮助页中的用途说明。
    :param train_file: 训练样本的默认路径。
    :param output_help: 可选，帮助页中对输出目录用途的说明。
    """
    parser = parser_for(description)
    parser.add_argument('--train-file', type=Path, default=train_file, help='训练样本路径')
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


def supervised_parser(description: str) -> ArgumentParser:
    parser = training_parser(description)
    add_model_dimensions(parser)
    parser.add_argument('--experts', type=int, default=0, help='专家数量，设为 0 时使用 Dense 网络')
    parser.add_argument('--top-k', type=int, default=1, help='MoE 每个位置激活的专家数')
    parser.add_argument('--nhead', type=int, default=2, help='多头注意力的头数')
    parser.add_argument('--num-layers', type=int, default=1, help='网络层数')
    parser.add_argument('--dim-feedforward', type=int, default=64, help='前馈网络中间层维度')
    parser.add_argument('--dropout', type=float, default=0.1, help='训练时随机丢弃的概率')
    return parser
