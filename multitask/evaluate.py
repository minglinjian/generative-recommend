"""独立评估：分类准确率、回归 RMSE 与逐任务损失。"""
from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, TensorDataset

from common.runtime import evaluation_mode
from multitask.model import MultiTaskModel

from .losses import task_losses


@torch.no_grad()
def evaluate_model(
    model: MultiTaskModel,
    dataset: TensorDataset,
    task_types: Sequence[str],
    batch_size: int = 256,
) -> dict[str, object]:
    """按任务类型评估固定模型，使用全部样本汇总误差。

    :param model: 输出列与 task_types 顺序一致的多任务网络。
    :param dataset: 包含特征和逐任务标签的张量数据集。
    :param task_types: 依标签列顺序排列的任务类型，区分二分类与回归。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :return: 按目标列对齐的损失和指标，分类使用准确率，回归使用均方根误差。
    """
    totals = torch.zeros(len(task_types))
    measures = torch.zeros(len(task_types))
    with evaluation_mode(model):
        for features, targets in DataLoader(dataset, batch_size=batch_size):
            predictions = model(features)
            totals += task_losses(predictions, targets, task_types) * len(features)
            for i, kind in enumerate(task_types):
                if kind == 'binary':
                    # 二分类输出为对数几率，零对应概率 0.5。回归任务先累计平方误差，最后统一开根。
                    measures[i] += ((predictions[:, i] >= 0) == targets[:, i].bool()).sum()
                else:
                    measures[i] += (predictions[:, i] - targets[:, i]).square().sum()
    losses = totals / len(dataset)
    metrics = [dict(type=kind, **({'accuracy': float(measures[i] / len(dataset))}
               if kind == 'binary' else {'rmse': float((measures[i] / len(dataset)).sqrt())}))
               for i, kind in enumerate(task_types)]
    return dict(losses=losses.tolist(), metrics=metrics)


def main() -> None:
    import json
    from pathlib import Path
    from common.cli import parser_for

    parser = parser_for('使用保存的权重独立评估留出样本')
    parser.add_argument('--checkpoint', type=Path, required=True, help='模型权重')
    parser.add_argument('--test-file', type=Path, required=True, help='测试样本')
    args = parser.parse_args()
    from common.runtime import load_checkpoint
    from common.samples import Split
    from .data.dataset import load_data
    state = load_checkpoint(args.checkpoint)
    model = MultiTaskModel(**state['model_config'])
    model.load_state_dict(state['model_state'])
    datasets, _ = load_data(args.test_file.parent, split_files={Split.TEST: args.test_file})
    result = evaluate_model(model, datasets[Split.TEST], state['task_types'])
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
