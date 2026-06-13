"""各实验的默认产物位置与固定切分文件参数。"""
import argparse
from argparse import Action, ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from common.schema import JsonRow

from .samples import Split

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
    sequences: bool = False,
    splits: Sequence[str] = Split.ALL,
) -> None:
    """训练结束还会评估测试集。独立评估只声明可选的评估切分。

    :param parser: 要原地添加选项的命令行解析器。
    :param root: 实验根目录，默认从其 data 子目录读取样本。
    :param sequences: 可选，是否同时注册用户完整序列文件参数。
    :param splits: 可选，需要暴露文件选项的切分名称。
    """
    data = root / 'data'
    selectable = Split.TRAIN not in splits and Split.VALIDATION in splits
    if Split.TRAIN in splits:
        parser.add_argument('--train-file', type=Path, default=data / f'{Split.TRAIN}.txt',
                            help='训练样本，用于拟合模型和训练集统计量')
    if Split.VALIDATION in splits:
        parser.add_argument('--validation-file', type=Path,
                            default=None if selectable else data / f'{Split.VALIDATION}.txt',
                            help='验证样本，用于比较模型在留出数据上的表现')
    parser.add_argument('--test-file', type=Path,
                        default=None if selectable else data / f'{Split.TEST}.txt',
                        help='测试样本，用于报告最终指标')
    if selectable:
        parser.epilog = '只读取 --split 选中的样本，省略路径时从序列所在目录读取。'
    if sequences:
        parser.add_argument('--sequences-file', type=Path, default=data / 'sequences.txt',
                            help='用户完整序列，按样本截止位置截取历史，同目录提供清单')
    else:
        parser.epilog = '从训练文件所在目录读取 meta.txt。'


def evaluation_files(args: Namespace) -> dict[str, Path]:
    """定位本次评估选中的切分文件。

    :param args: 含验证与测试文件路径的评估参数。
    :return: 只含当前评估切分及其路径的映射。
    """
    path = getattr(args, f'{args.split}_file') or args.sequences_file.parent / f'{args.split}.txt'
    return {args.split: path}


def training_options(args: Namespace) -> JsonRow:
    """用序列文件所在目录定位清单，未指定序列文件时使用训练文件所在目录。各切分按指定路径读取。

    :param args: 当前命令解析出的选项，包含数据路径和运行参数。
    :return: 可作为关键字传给训练入口的选项，含数据目录和切分路径。
    """
    options = vars(args).copy()
    files = {split: options.pop(f'{split}_file') for split in Split.ALL}
    anchor = options.get('sequences_file', files[Split.TRAIN])
    return dict(options, data_dir=anchor.parent, split_files=files)
