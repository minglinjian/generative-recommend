"""SID 目录绑定、交互模拟和按用户序列的末两次留出。"""
from pathlib import Path
from typing import Optional

from common.cli import RQ_VAE, parser_for
from common.items.dataset import load_items
from common.schema import FilePath, Manifest
from common.samples import save_samples
from common.sequences import DEFAULT_HISTORY, STORAGE, add_history_limit, slice_history
from semantic_ids.catalog import Catalog
from tiger.baselines import popular_items
from tiger.data.schema import TASK, TargetExample
from tiger.data.sequences import load_sequences, sequence_references

from .synthetic import generate_sequences

DEFAULT_ITEMS = RQ_VAE / 'data/items.txt'
SIMULATION_DEFAULTS = dict(n_users=1000, min_length=20, max_length=50, seed=42)


def encode_target(catalog: Catalog, history: list[int], target: int, max_history: int) -> TargetExample:
    """准备好编码器输入、右移解码输入和含结束标记的标签。"""
    vocab = catalog.vocabulary
    codes = list(vocab.encode(catalog.item_to_sid[target]))
    return dict(source=list(catalog.encode_history(history, max_history)), target=target,
                inputs=[vocab.bos, *codes], labels=[*codes, vocab.eos])


def prepare(
    output_dir: FilePath,
    catalog_path: FilePath,
    sequences_path: Optional[FilePath] = None,
    items: Optional[FilePath] = None,
    n_users: Optional[int] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    seed: Optional[int] = None,
    max_history: int = DEFAULT_HISTORY,
) -> Manifest:
    """保存历史商品、下一商品目标及训练前缀基线。

    :param max_history: 每条样本保存的最近历史上限。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param catalog_path: 商品语义目录 JSON 文件路径。
    :param sequences_path: 可选，导入已有交互序列的文件路径。
    :param items: 模拟交互时必填的商品连续向量文件，与已有序列互斥。
    :param n_users: 可选，模拟用户数。
    :param min_length: 可选，每个用户至少生成的交互数。
    :param max_length: 可选，每个用户最多生成的交互数。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :return: 写入准备目录的样本清单，包含切分条数和指纹。
    """
    simulation = dict(n_users=n_users, min_length=min_length, max_length=max_length, seed=seed)
    if sequences_path is not None:
        if items is not None or any(value is not None for value in simulation.values()):
            raise ValueError('导入已有序列时不得同时提供 items 或模拟参数 n_users/min_length/max_length/seed')
    elif items is None:
        raise ValueError('须提供已有序列，或提供商品 TXT 用于模拟')
    catalog = Catalog.load(catalog_path)
    if sequences_path is not None:
        sequences = load_sequences(sequences_path)
    else:
        assert items is not None
        data = load_items(items)
        if set(data['item_ids'].tolist()) != set(catalog.item_ids):
            raise ValueError('商品库与 SID 目录不一致')
        options = {key: SIMULATION_DEFAULTS[key] if value is None else value
                      for key, value in simulation.items()}
        sequences = generate_sequences(data['embeddings'], data['item_ids'], **options)
    for sequence in sequences.values():
        if any(type(item) is not int or item not in catalog.item_to_sid for item in sequence):
            raise ValueError('序列包含未知或非整数 item_id')
    splits = {}
    for split, targets in sequence_references(sequences).items():
        examples = []
        for row in targets:
            history = slice_history(sequences[row['user_id']], row['history_end'], max_history)
            examples.append(encode_target(catalog, history, row['target'], max_history))
        splits[split] = examples
    baseline = popular_items(sequences, catalog.item_ids)
    metadata = dict(storage=STORAGE, max_history=max_history, num_users=len(sequences), catalog_fingerprint=catalog.fingerprint,
                    baseline=baseline, split_rule='per_user_last_two',
                    source_mode='imported' if sequences_path is not None else 'synthetic')
    if sequences_path is None:
        metadata['generator'] = options
    return save_samples(output_dir, TASK, splits, metadata,
                        write_assets=lambda directory: catalog.save(directory / 'catalog.json'),
                        input_config=dict(max_history=max_history, baseline=baseline))


def main() -> None:
    """解析命令行选项，准备 SID 推荐的固定 TXT 样本。"""
    parser = parser_for('准备 SID 推荐的固定 TXT 样本')
    add_history_limit(parser)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--catalog', dest='catalog_path', type=Path, default=RQ_VAE / 'output/catalog.json',
                        help='商品 ID 与语义 ID 映射')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sequences', dest='sequences_path', type=Path, help='已有用户序列 JSON')
    source.add_argument('--items', type=Path, help=f"模拟用商品向量，未导入序列时默认用 {DEFAULT_ITEMS}")
    descriptions = dict(n_users='用户数', min_length='序列最短长度', max_length='序列最长长度', seed='随机种子')
    for name, default in SIMULATION_DEFAULTS.items():
        parser.add_argument('--' + name.replace('_', '-'), type=int,
                            help=f'模拟{descriptions[name]}，默认 {default}')
    args = parser.parse_args()
    if args.sequences_path is None and args.items is None:
        args.items = DEFAULT_ITEMS
    prepare(**vars(args))


if __name__ == '__main__':
    main()
