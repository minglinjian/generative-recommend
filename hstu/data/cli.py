"""HSTU 和 MTGR 共用的原始曝光日志输入。"""
from argparse import ArgumentParser
from pathlib import Path


def add_event_files(parser: ArgumentParser, directory: Path) -> None:
    """为命令行添加商品、曝光、反馈与元数据文件选项。

    :param parser: 要原地添加选项的命令行解析器。
    :param directory: 各曝光日志文件默认所在的目录。
    """
    parser.add_argument('--items', type=Path, default=directory / 'items.txt', help='商品 ID 及商品属性')
    parser.add_argument('--requests', type=Path, default=directory / 'requests.txt', help='曝光时间和实际展示的候选列表')
    parser.add_argument('--feedback', type=Path, default=directory / 'feedback.txt', help='曝光后的点击、收藏和购买事件')
    parser.add_argument('--meta-file', type=Path, default=directory / 'meta.txt', help='反馈观察窗口和数据切分截止时间')
