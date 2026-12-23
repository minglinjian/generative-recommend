"""HSTU 和 MTGR 共用的原始曝光日志输入。"""
from argparse import ArgumentParser
from pathlib import Path


def event_paths(directory: Path) -> dict[str, Path]:
    """按曝光日志协议生成四个文件路径。"""
    return dict(items=directory / 'items.txt', requests=directory / 'requests.txt',
                feedback=directory / 'feedback.txt', meta_file=directory / 'meta.txt')


def add_event_files(parser: ArgumentParser, directory: Path) -> None:
    """为命令行添加商品、曝光、反馈与元数据文件选项。

    :param parser: 要原地添加选项的命令行解析器。
    :param directory: 各曝光日志文件默认所在的目录。
    """
    paths = event_paths(directory)
    parser.add_argument('--items', type=Path, default=paths['items'], help='商品 ID 及商品属性')
    parser.add_argument('--requests', type=Path, default=paths['requests'], help='曝光时间和实际展示的候选列表')
    parser.add_argument('--feedback', type=Path, default=paths['feedback'], help='曝光后的点击、收藏和购买事件')
    parser.add_argument('--meta-file', type=Path, default=paths['meta_file'], help='反馈观察窗口和数据切分截止时间')
