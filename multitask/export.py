"""加载最佳权重，将特征转换为二分类概率或回归预测。"""
from pathlib import Path

import torch

from common.cli import MULTITASK, parser_for
from common.json_io import read_lines, write_lines
from common.runtime import load_checkpoint
from common.schema import FilePath

from .data.schema import TaskPrediction
from .model import MultiTaskModel


@torch.no_grad()
def export(checkpoint: FilePath, source: FilePath, output: FilePath) -> list[TaskPrediction]:
    """加载最优模型，逐行预测并写出分类概率和回归值。

    :param checkpoint: 要加载的模型权重与配置文件路径。
    :param source: 待预测的特征文件，每行可附样本编号。
    :param output: 导出预测结果的文件路径。
    :return: 按输入顺序排列的样本编号与各任务预测值。
    """
    state = load_checkpoint(checkpoint)
    if state.get('model_type') != 'multitask' or state.get('version') != 1:
        raise ValueError('权重类型或版本不匹配')
    model = MultiTaskModel(**state['model_config'])
    model.load_state_dict(state['model_state'])
    model.eval()
    rows = read_lines(source)
    results: list[TaskPrediction] = []
    for row in rows:
        features = torch.tensor(row['features'], dtype=torch.float32)
        prediction = model(features.unsqueeze(0))[0]
        for i, kind in enumerate(state['task_types']):
            if kind == 'binary':
                prediction[i] = prediction[i].sigmoid()
        results.append(dict(sample_id=row.get('sample_id'), predictions=prediction.tolist()))
    write_lines(output, results)
    return results


def main() -> None:
    """解析命令行选项，输出多任务预测。"""
    parser = parser_for('输出多任务预测')
    parser.add_argument('--checkpoint', type=Path, default=MULTITASK / 'pcgrad/best.pt', help='要加载的模型权重')
    parser.add_argument('--source', type=Path, default=MULTITASK / 'data/test.txt', help='待预测的样本文件')
    parser.add_argument('--output', required=True, help='保存逐样本预测结果的文件')
    export(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
