"""全库分类损失验证，不提供在线检索接口。"""
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common.runtime import evaluation_mode
from common.schema import model_inputs

from .model import INPUTS, HSTURetriever


def evaluate(model: HSTURetriever, loader: DataLoader) -> dict[str, float]:
    """在评估模式下对每条历史计算全库排名，同分时优先选择较小的商品索引。

    :param model: 用用户与全库商品的相似度预测下一次点击的召回模型。
    :param loader: 提供历史序列及目标商品类别的非空评估批次。
    :return: 样本平均交叉熵和平均倒数排名 MRR。
    """
    total, count, reciprocal = 0., 0, 0.
    with evaluation_mode(model), torch.inference_mode():
        for batch in loader:
            scores = model(**model_inputs(batch, INPUTS))
            targets = batch['targets']
            total += F.cross_entropy(scores, targets, reduction='sum').item()
            # 同分以商品内部索引升序打破，保持结果可复现。
            order = scores.argsort(dim=1, descending=True, stable=True)
            # 每行恰有一个目标，取命中列并加一，把从零开始的下标转成从一开始的名次。
            ranks = (order == targets[:, None]).nonzero()[:, 1] + 1
            reciprocal += (1. / ranks).sum().item()
            count += len(targets)
    if not count:
        raise ValueError('评估切分没有点击')
    return dict(cross_entropy=total/count, mrr=reciprocal/count)


def main() -> None:
    import json
    from pathlib import Path
    from common.cli import parser_for

    parser = parser_for('使用保存的权重独立评估留出样本')
    parser.add_argument('--checkpoint', type=Path, required=True, help='模型权重')
    parser.add_argument('--test-file', type=Path, required=True, help='测试样本')
    args = parser.parse_args()
    from common.samples import Split
    from .data.dataset import collate, load_data
    from .checkpoint import load_model
    model, state = load_model(args.checkpoint)
    datasets, _, _ = load_data(args.test_file.parent, split_files={Split.TEST: args.test_file})
    loader = DataLoader(datasets[Split.TEST], batch_size=state['training_config']['batch_size'], collate_fn=collate)
    result = evaluate(model, loader)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
