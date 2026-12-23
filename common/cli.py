"""各实验的默认产物位置与固定切分文件参数。"""
import argparse
from argparse import Action, ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from common.schema import JsonRow

from .samples import Split, split_paths

ARTIFACTS = Path('artifacts')
RQ_VAE = ARTIFACTS / 'rqvae'
RQ_KMEANS = ARTIFACTS / 'rqkmeans'
TIGER = ARTIFACTS / 'tiger'
HSTU_EVENTS = ARTIFACTS / 'hstu/shared/events'
RANKING = ARTIFACTS / 'hstu/ranking'
RETRIEVAL = ARTIFACTS / 'hstu/retrieval'
MTGR = ARTIFACTS / 'mtgr'
DIN = ARTIFACTS / 'din'
MULTITASK = ARTIFACTS / 'multitask'
MTGR_REQUEST = Path('examples/mtgr/request.txt')


class FileHelpFormatter(argparse.HelpFormatter):
    """按运行模式选择的默认值由参数说明解释，避免同时显示 None。"""

    def _get_help_string(self, action: Action) -> str:
        """按选项是否必填及是否有默认值生成帮助文本。

        :param action: 命令行选项定义，包含帮助文本及默认值。
        """
        if action.help is None:
            return ''
        if action.required or action.default is None or action.default is argparse.SUPPRESS:
            return action.help
        return action.help + '（默认值 %(default)s）'


def parser_for(description: str) -> ArgumentParser:
    """创建命令行解析器，让帮助页显示各选项的默认值。

    :param description: 命令行帮助页中的用途说明。
    :return: 使用项目帮助格式的参数解析器。
    """
    return argparse.ArgumentParser(description=description, formatter_class=FileHelpFormatter)


def add_sample_files(
    parser: ArgumentParser,
    root: Path,
    *,
    splits: Sequence[str] = Split.FIT,
) -> None:
    """训练默认只读取训练集和验证集。独立评估单独声明切分。

    :param parser: 要原地添加选项的命令行解析器。
    :param root: 实验根目录，默认从其 data 子目录读取样本。
    :param splits: 可选，需要暴露文件选项的切分名称。
    """
    paths = split_paths(root / 'data', splits)
    if Split.TRAIN in splits:
        parser.add_argument('--train-file', type=Path, default=paths[Split.TRAIN],
                            help='已准备好的训练样本')
    if Split.VALIDATION in splits:
        parser.add_argument('--validation-file', type=Path,
                            default=paths[Split.VALIDATION],
                            help='验证样本，用于比较模型在留出数据上的表现')
    if Split.TEST in splits:
        parser.add_argument('--test-file', type=Path, default=paths[Split.TEST],
                            help='测试样本，用于报告最终指标')
    parser.epilog = '从训练文件所在目录读取模型输入配置，独立评估从所选切分所在目录读取。'


def evaluation_files(args: Namespace) -> dict[str, Path]:
    """定位本次评估选中的切分文件。

    :param args: 含验证与测试文件路径的评估参数。
    :return: 只含当前评估切分及其路径的映射。
    """
    path = getattr(args, f'{args.split}_file')
    return {args.split: path}


def training_options(args: Namespace) -> JsonRow:
    """用训练文件所在目录定位输入配置。各切分按指定路径读取。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :return: 可作为关键字传给训练入口的选项，含数据目录和切分路径。
    """
    options = vars(args).copy()
    files = {split: options.pop(f'{split}_file') for split in Split.FIT if f'{split}_file' in options}
    anchor = files[Split.TRAIN]
    return dict(options, data_dir=anchor.parent, split_files=files)
