"""独立检查历史曝光中的逐视频奖励和优势。"""
from pathlib import Path

import torch

from common.json_io import write_lines
from common.runtime import reserve_output_dir, write_json
from common.validation import integer
from onerec.data.dataset import batches
from onerec.data.exposures import load_exposures
from onerec.training.advantages import score_exposures
from onerec.training.cli import EXPOSURES, add_batch_size, add_session_inputs, add_threads, parser_for
from semantic_ids.catalog import Catalog


def main() -> None:
    parser = parser_for('检查历史曝光的奖励分布')
    add_session_inputs(parser)
    add_batch_size(parser)
    add_threads(parser)
    parser.add_argument('--train-file', type=Path, default=EXPOSURES, help='历史曝光日志')
    parser.add_argument('--output-dir', type=Path, required=True, help='保存逐屏曝光记录和奖励统计')
    args = parser.parse_args()
    integer(args.batch_size, '每批曝光数', 1)
    torch.set_num_threads(integer(args.threads, '线程数', 1))
    rows = load_exposures(args.train_file, Catalog.load(args.catalog))
    with reserve_output_dir(args.output_dir):
        records = []
        positive = negative = total = 0
        for group in batches(rows, args.batch_size):
            scores, advantage = score_exposures(group)
            for row, ranks, values in zip(group, scores.tolist(), advantage.tolist()):
                records.append(dict(user_id=row['context']['user_id'], context=row['context'],
                                    videos=row['videos'], dislikes=row['dislikes'], old=row['old'],
                                    percentiles=ranks, advantages=values))
            total += advantage.numel()
            positive += int((advantage > 0).sum())
            negative += int((advantage < 0).sum())
        write_lines(args.output_dir / 'exposures.jsonl', records)
        write_json(args.output_dir / 'evaluation.json', dict(
            users=len({r['user_id'] for r in records}), videos=total, positive=positive, negative=negative,
            neutral=total - positive - negative))


if __name__ == '__main__':
    main()
