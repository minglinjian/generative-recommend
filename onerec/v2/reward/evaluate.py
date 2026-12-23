"""用固定生成策略模拟一轮曝光，导出逐视频奖励和优势，不更新权重。"""
from pathlib import Path

import torch

from common.json_io import write_lines
from common.runtime import reserve_output_dir, write_json
from common.validation import integer
from onerec.data.dataset import batches
from onerec.modules.generation import Generator
from onerec.training.checkpoint import restore
from onerec.training.cli import DEFAULT_SEED, add_batch_size, add_session_inputs, add_threads, parser_for
from semantic_ids.catalog import Catalog

from ..alignment.rollout import add_exposure_options, rollout
from ..model import OneRecV2
from onerec.reward.simulator import Simulator


@torch.no_grad()
def main() -> None:
    parser = parser_for('固定 V2 策略，检查一轮模拟曝光的奖励分布')
    add_session_inputs(parser)
    add_batch_size(parser)
    add_threads(parser)
    add_exposure_options(parser)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='采样和模拟反馈的随机种子')
    parser.add_argument('--output-dir', type=Path, required=True, help='保存逐用户曝光记录和奖励统计')
    args = parser.parse_args()
    integer(args.batch_size, '每批用户数', 1)
    torch.set_num_threads(integer(args.threads, '线程数', 1))
    torch.manual_seed(integer(args.seed, '随机种子', 0))
    catalog = Catalog.load(args.catalog)
    model = restore(args.checkpoint, catalog)
    if not isinstance(model, OneRecV2):
        raise ValueError('模拟奖励验证需要 V2 生成模型')
    simulator = Simulator(args.simulation_dir, args.seed, args.dislike_rate)
    generator = Generator(model, catalog)
    with reserve_output_dir(args.output_dir):
        records = []
        positive = negative = total = 0
        for users in batches(simulator.users, args.batch_size):
            _, advantage, rows = rollout(generator, simulator, users)
            records.extend(rows)
            # 一条用户记录包含多件视频，正负反馈的统计单位是视频，因此按优势张量的元素数计数。
            total += advantage.numel()
            positive += int((advantage > 0).sum())
            negative += int((advantage < 0).sum())
        write_lines(args.output_dir / 'exposures.jsonl', records)
        write_json(args.output_dir / 'evaluation.json', dict(
            users=len(records), videos=total, positive=positive, negative=negative,
            neutral=total - positive - negative))


if __name__ == '__main__':
    main()
