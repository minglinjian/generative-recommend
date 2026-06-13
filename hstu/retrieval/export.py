"""从同一 checkpoint 导出可追溯的用户和商品单位向量。"""
import hashlib
from pathlib import Path

import torch
from torch import Tensor

from common.cli import RETRIEVAL, parser_for
from common.json_io import read_lines
from common.runtime import load_checkpoint, reserve_output_dir, write_json
from common.schema import Checkpoint, FilePath, model_inputs
from common.validation import integer
from hstu.data import RETRIEVAL_TASK
from hstu.data.events import ItemIndex

from .data.dataset import collate, encode_history
from .model import INPUTS, HSTURetriever


def load_model(path: FilePath) -> tuple[HSTURetriever, Checkpoint]:
    """核对商品映射，返回评估模式的召回模型及其权重字典。

    :param path: 要读取的文件路径。
    """
    state = load_checkpoint(path)
    if type(state.get('version')) is not int or state['version'] != 1 or state.get('model_type') != RETRIEVAL_TASK:
        raise ValueError('召回 checkpoint 类型或版本无效')
    index = ItemIndex(state['item_ids'])
    if index.fingerprint != state['item_fingerprint'] or len(index.item_ids) != state['model_config']['num_items']:
        raise ValueError('商品映射不一致')
    model = HSTURetriever(**state['model_config'])
    model.load_state_dict(state['model_state'])
    return model.eval(), state


def export(
    checkpoint: FilePath,
    requests: FilePath,
    output_dir: FilePath,
    batch_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """请求为 JSONL：user_id、timestamp、history；调用方须提供严格早于截止时间的历史。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param requests: 用户快照文件，每行提供用户 ID、请求时间与历史。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 用户向量与商品向量，行顺序分别对应请求快照和商品索引。
    """
    integer(batch_size, '导出批量', 1)
    model, state = load_model(checkpoint)
    index = ItemIndex(state['item_ids'])
    snapshots = read_lines(requests)
    rows = [encode_history(request['history'], index, model.config['max_history'])
            for request in snapshots]
    with torch.inference_mode():
        vectors = []
        for start in range(0, len(rows), batch_size):
            batch = collate(rows[start:start+batch_size])
            vectors.append(model.encode_users(**model_inputs(batch, INPUTS)))
        users, items = torch.cat(vectors), model.encode_items()
    output_dir = Path(output_dir)
    with reserve_output_dir(output_dir):
        torch.save(dict(user_vectors=users, item_vectors=items), output_dir/'vectors.pt')
        write_json(output_dir/'metadata.json', dict(version=1, model_type=RETRIEVAL_TASK,
                   checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                   item_fingerprint=index.fingerprint, item_ids=index.item_ids,
                   users=[dict(user_id=r['user_id'], timestamp=r['timestamp']) for r in snapshots],
                   dimension=model.config['d_model'], normalization='l2', similarity='dot_product',
                   temperature=model.config['temperature']))
    return users, items


def main() -> None:
    """解析命令行选项，导出 HSTU 用户和商品向量。"""
    parser = parser_for('导出 HSTU 用户和商品向量')
    parser.add_argument('--checkpoint', type=Path, default=RETRIEVAL / 'model/best.pt', help='要加载的模型权重')
    parser.add_argument('--requests', type=Path, default=Path('examples/hstu/retrieval/user_snapshots.txt'),
                        help='用户快照文件，每行一个用户及其历史')
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    export(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
