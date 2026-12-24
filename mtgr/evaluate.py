"""固定曝光集合的成熟标签评估；不将用户窗口当作排序列表。"""
import json
from pathlib import Path

import torch

from common.cli import MTGR, add_sample_files, parser_for
from common.samples import Split
from common.validation import integer

from .data.dataset import load_data
from .metrics import evaluate_model


def main() -> None:
    """解析命令行选项，评估 MTGR 固定测试集及训练发生率基线。"""
    from .checkpoint import load_ranker
    parser = parser_for('评估 MTGR 固定测试集及训练发生率基线')
    parser.add_argument('--checkpoint', type=Path, default=MTGR / 'model/best.pt', help='要加载的模型权重')
    add_sample_files(parser, MTGR, splits=(Split.TEST,))
    parser.add_argument('--batch-size', type=int, default=8, help='每批处理的样本数')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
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
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
