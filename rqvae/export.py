"""从固定 checkpoint 为 Item 库按模型码本层数批量生成 Semantic ID。"""
import csv
from pathlib import Path

import torch
from torch import Tensor

from common.cli import RQ_VAE, parser_for
from common.items.dataset import load_items
from common.items.preprocessing import standardize
from common.runtime import (
    evaluation_mode,
    load_checkpoint,
    reserve_output_dir,
    resolve_device,
    write_json,
)
from common.schema import Checkpoint, FilePath, SIDStatistics
from semantic_ids.catalog import Catalog

from .metrics import sid_statistics
from .model import RQVAE


class ExportStatistics(SIDStatistics):
    checkpoint_epoch: int


def load_model(checkpoint: FilePath, device: str = 'cpu') -> tuple[RQVAE, Checkpoint]:
    """在指定设备重建量化模型，返回评估模式的模型和权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param device: 可选，执行张量计算的设备。
    """
    selected_device = resolve_device(device)
    state = load_checkpoint(checkpoint)
    model = RQVAE(**state['model_config']).to(selected_device)
    model.load_state_dict(state['model_state'])
    return model.eval(), state


@torch.inference_mode()
def encode_items(
    model: RQVAE,
    embeddings: Tensor,
    mean: Tensor,
    std: Tensor,
    batch_size: int = 256,
) -> Tensor:
    """按原商品顺序分批标准化并量化连续向量。

    :param model: 用于提取隐向量和逐层量化的自编码器。
    :param embeddings: 每行一件商品的连续特征矩阵 [N,D]。
    :param mean: 训练集各特征维度的均值 [D]。
    :param std: 训练集各特征维度的标准差 [D]，每项须为正数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 每行一件商品的整数码字矩阵 [商品数,码本层数]。
    """
    if batch_size <= 0:
        raise ValueError("编码批量大小必须为正数")
    device = next(model.parameters()).device
    mean, std = mean.to(device), std.to(device)
    result = []
    with evaluation_mode(model):
        for batch in embeddings.split(batch_size):
            normalized = standardize(batch.to(device), mean, std)
            z = model.encoder(normalized)
            result.append(model.quantizer(z).indices.cpu())
        return torch.cat(result)


def export(
    checkpoint: FilePath,
    data: FilePath,
    output_dir: FilePath,
    device: str = 'cpu',
    batch_size: int = 256,
) -> ExportStatistics:
    """编码完整商品库，写出原始 SID、消歧目录与使用统计。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param data: 待编码的完整商品向量文件路径。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param device: 可选，执行张量计算的设备。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 含权重轮次、编码冲突率和逐层码本利用情况的报告。
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("导出目录非空，请使用新目录")
    model, state = load_model(checkpoint, device)
    items = load_items(data)
    embeddings, item_ids = items['embeddings'], items['item_ids']
    sids = encode_items(model, embeddings, state['mean'], state['std'], batch_size)
    statistics = sid_statistics(sids, model.config['codebook_size'])
    report = ExportStatistics(**statistics, checkpoint_epoch=state['epoch'])
    with reserve_output_dir(output_dir):
        with (output_dir / 'semantic_ids.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['item_id'] + [f'sid_{i + 1}' for i in range(sids.shape[1])])
            for item_id, sid in zip(item_ids.tolist(), sids.tolist()):
                writer.writerow([item_id, *sid])
        Catalog(item_ids.tolist(), sids.tolist(),
                [model.config['codebook_size']] * model.config['num_codebooks']).save(output_dir / 'catalog.json')
        write_json(output_dir / 'metrics.json', report)
        return report


def main() -> None:
    """解析命令行选项，批量生成 SID 和全库统计。"""
    parser = parser_for('批量生成 SID 和全库统计')
    parser.add_argument('--checkpoint', type=Path, default=RQ_VAE / 'model/best.pt',
                        help='训练保存的 best.pt')
    parser.add_argument('--data', type=Path, default=RQ_VAE / 'data/items.txt',
                        help='包含 item_id 和 embedding 的 TXT 文件')
    parser.add_argument('--output-dir', default=RQ_VAE / 'output', help='空的导出目录')
    parser.add_argument('--device', default='cpu', help='cpu、cuda 或 mps')
    parser.add_argument('--batch-size', type=int, default=256, help='编码批量大小')
    args = parser.parse_args()
    result = export(**vars(args))
    print(f"已导出 {result['num_items']} 个 Item，唯一 SID {result['unique_sids']}，"
          f"冲突率 {result['collision_rate']:.2%}")


if __name__ == '__main__':
    main()
