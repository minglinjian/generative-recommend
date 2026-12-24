"""DIN 固定测试集评估。"""
import json
from pathlib import Path

import torch

from common.cli import DIN, MTGR, add_sample_files, parser_for
from common.samples import Split
from common.validation import integer
from mtgr.data.dataset import load_data
from mtgr.metrics import evaluate_model


def main() -> None:
    """解析命令行选项，评估 DIN 固定测试集及训练发生率基线。"""
    from .checkpoint import load_ranker
    parser = parser_for('评估 DIN 固定测试集及训练发生率基线')
    parser.add_argument('--checkpoint', type=Path, default=DIN / 'baseline/best.pt', help='要加载的模型权重')
    add_sample_files(parser, MTGR, splits=(Split.TEST,))
    parser.add_argument('--batch-size', type=int, default=8, help='每批处理的样本数')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
    parser.add_argument('--timings', type=Path, help='额外输出学生及对应教师的前向耗时')
    args = parser.parse_args()
    integer(args.threads, '线程数', 1)
    torch.set_num_threads(args.threads)
    model, state = load_ranker(args.checkpoint)
    datasets, index, _ = load_data(
        args.test_file.parent, model.config['max_tokens'],
        split_files={Split.TEST: args.test_file})
    if index.item_ids != state['input_config']['item_ids']:
        raise ValueError('评估商品索引与模型不一致')
    result = evaluate_model(model, datasets[Split.TEST], state['baseline'], args.batch_size)
    if args.timings:
        from common.runtime import write_json
        from distillation.benchmark import measure_forward_ms
        from mtgr.checkpoint import load_ranker as load_teacher
        checkpoint = state['training_config']['teacher_checkpoint']
        teacher = load_teacher(checkpoint)[0] if checkpoint else None
        write_json(args.timings, measure_forward_ms(datasets[Split.TEST], model, teacher))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
