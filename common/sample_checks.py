"""独立核对离线样本与准备清单，训练、评估和推理不调用此模块。"""
import argparse
from pathlib import Path
from typing import Optional

from common.json_io import fingerprint, read_lines
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.sequences import STORAGE
from common.validation import integer


def check_samples(directory: FilePath, *, split_files: Optional[SplitFiles] = None) -> None:
    """核对所有切分的内容指纹，序列任务另查用户与历史引用边界。

    :param directory: 存放清单和样本的目录。
    :param split_files: 可选，指定改名后的切分文件，其余切分沿用默认路径。
    """
    directory = Path(directory)
    manifest, = read_lines(directory / 'meta.txt')
    meta = manifest['metadata']
    files = split_files or {}
    splits = {s: read_lines(files.get(s, directory / f'{s}.txt')) for s in Split.ALL}
    for split, rows in splits.items():
        if not rows or len(rows) != manifest['counts'][split] or fingerprint(rows) != manifest['fingerprints'][split]:
            raise ValueError(f'{split} 样本数量或内容指纹不匹配，请重新准备数据')
    if meta.get('storage') != STORAGE:
        return
    rows = read_lines(directory / 'sequences.txt')
    if len(rows) != meta.get('sequences_count') or fingerprint(rows) != meta.get('sequences_fingerprint'):
        raise ValueError('完整序列数量或内容指纹不匹配，请重新准备数据')
    sequences = {}
    for row in rows:
        user = integer(row['user_id'], '用户 ID')
        if user in sequences or not isinstance(row['sequence'], list) or not row['sequence']:
            raise ValueError('用户序列须非空且用户 ID 不得重复')
        sequences[user] = row['sequence']
    for references in splits.values():
        for row in references:
            user = integer(row['user_id'], '用户 ID')
            end = integer(row['history_end'], '历史截止位置', 0)
            if 'history' in row or user not in sequences or end > len(sequences[user]):
                raise ValueError('目标引用必须指向已有序列的有效位置，不得存储展开历史')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='核对离线样本的清单、指纹和序列引用')
    parser.add_argument('directory', type=Path, help='准备好的样本目录')
    check_samples(parser.parse_args().directory)
