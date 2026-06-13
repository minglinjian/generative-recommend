"""加载独立聚类产物，导出稳定 SID 与推荐目录。"""
import csv
from pathlib import Path

import torch
from torch import Tensor

from common.cli import RQ_KMEANS, parser_for
from common.items.dataset import load_items
from common.items.preprocessing import standardize
from common.runtime import load_checkpoint, reserve_output_dir, write_json
from common.schema import Checkpoint, FilePath
from semantic_ids.catalog import Catalog

from .metrics import ClusterStatistics, sid_statistics
from .model import BalancedRQKMeans


class ExportStatistics(ClusterStatistics):
    catalog_fingerprint: str


def load_model(checkpoint: FilePath) -> tuple[BalancedRQKMeans, Checkpoint]:
    """核对独立保存的码本数量与形状，返回恢复的量化器及原始权重字典。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    """
    state = load_checkpoint(checkpoint)
    if state.get('algorithm') != 'balanced_rqkmeans' or type(state.get('version')) is not int or state['version'] != 1:
        raise ValueError('不支持的聚类模型类型或版本')
    model = BalancedRQKMeans(**state['model_config'])
    centers, biases = state['centers'], state['biases']
    if len(centers) != model.config['num_codebooks'] or len(biases) != len(centers):
        raise ValueError('模型码本数量不匹配')
    dim = state['mean'].numel()
    for center, bias in zip(centers, biases):
        if center.shape != (model.config['codebook_size'], dim) or bias.shape != (len(center),):
            raise ValueError('模型中心或偏置形状不匹配')
    model.centers = [center.double() for center in centers]
    model.biases = [bias.double() for bias in biases]
    return model, state


def encode_items(
    model: BalancedRQKMeans,
    embeddings: Tensor,
    mean: Tensor,
    std: Tensor,
    batch_size: int = 256,
) -> Tensor:
    """按原商品顺序分批标准化并量化连续向量。

    :param model: 已固定各层聚类中心和偏置的量化器。
    :param embeddings: 每行一件商品的连续特征矩阵 [N,D]。
    :param mean: 训练集各特征维度的均值 [D]。
    :param std: 训练集各特征维度的标准差 [D]，每项须为正数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 每行一件商品的整数码字矩阵 [商品数,码本层数]。
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('批量大小必须为正整数')
    return torch.cat([model.encode(standardize(batch, mean, std))
                      for batch in embeddings.split(batch_size)])


def export(
    checkpoint: FilePath,
    data: FilePath,
    output_dir: FilePath,
    batch_size: int = 256,
) -> ExportStatistics:
    """用固定聚类中心编码商品库，写出原始码、消歧目录及统计报告。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param data: 待编码的完整商品向量文件路径。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 含目录指纹、冲突率和各层码本利用情况的报告。
    """
    model, state = load_model(checkpoint)
    items = load_items(data)
    embeddings, ids = items['embeddings'], items['item_ids']
    codes = encode_items(model, embeddings, state['mean'], state['std'], batch_size)
    result = sid_statistics(codes, model.config['codebook_size'])
    catalog = Catalog(ids.tolist(), codes.tolist(),
                      [model.config['codebook_size']] * model.config['num_codebooks'])
    report = ExportStatistics(**result, catalog_fingerprint=catalog.fingerprint)
    output_dir = Path(output_dir)
    with reserve_output_dir(output_dir):
        with (output_dir / 'semantic_ids.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['item_id'] + [f'sid_{i + 1}' for i in range(codes.shape[1])])
            writer.writerows([item, *code] for item, code in zip(ids.tolist(), codes.tolist()))
        catalog.save(output_dir / 'catalog.json')
        write_json(output_dir / 'metrics.json', report)
    return report


def main() -> None:
    """解析命令行选项，导出平衡残差聚类 SID 和推荐目录。"""
    parser = parser_for('导出平衡残差聚类 SID 和推荐目录')
    parser.add_argument('--checkpoint', type=Path, default=RQ_KMEANS / 'model/model.pt',
                        help='model.pt 路径')
    parser.add_argument('--data', type=Path, default=RQ_KMEANS / 'data/items.txt', help='Item 数据路径')
    parser.add_argument('--output-dir', required=True, help='空的输出目录')
    parser.add_argument('--batch-size', type=int, default=256, help='编码批量大小')
    result = export(**vars(parser.parse_args()))
    print(f"已导出 {result['num_items']} 个 Item，冲突率 {result['collision_rate']:.2%}")


if __name__ == '__main__':
    main()
