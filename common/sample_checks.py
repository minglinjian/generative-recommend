"""独立核对离线样本与准备清单，训练、评估和推理不调用此模块。"""
import argparse
from pathlib import Path

from common.json_io import fingerprint, read_lines
from common.samples import Split, split_paths
from common.schema import FilePath, SplitFiles


def check_samples(directory: FilePath, *, split_files: SplitFiles) -> None:
    """核对所有切分的内容指纹和数量。

    :param directory: 存放清单和样本的目录。
    :param split_files: 全部切分的文件路径。
    """
    directory = Path(directory)
    manifest, = read_lines(directory / 'meta.txt')
    splits = {s: read_lines(split_files[s]) for s in Split.ALL}
    for split, rows in splits.items():
        if not rows or len(rows) != manifest['counts'][split] or fingerprint(rows) != manifest['fingerprints'][split]:
            raise ValueError(f'{split} 样本数量或内容指纹不匹配，请重新准备数据')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='核对离线样本的清单和指纹')
    parser.add_argument('directory', type=Path, help='准备好的样本目录')
    directory = parser.parse_args().directory
    check_samples(directory, split_files=split_paths(directory))
