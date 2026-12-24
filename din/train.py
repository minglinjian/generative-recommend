"""仅用成熟标签训练 DIN，按验证集 BCE 选模。"""
import math
import time
from pathlib import Path

import torch

from common.cli import MTGR, add_sample_files, parser_for, training_options
from common.ranking import ACTIONS
from common.ranking.losses import masked_loss_with_stats
from common.runtime import reserve_output_dir
from common.samples import Split, training_files
from common.schema import FilePath, SplitFiles, model_inputs
from common.training import TrainingOutput, training_loader, setup_training
from din.model import DINRanker
from mtgr.data.dataset import MODEL_INPUTS, collate_windows, load_data
from mtgr.schema import TokenGroup
from mtgr.metrics import evaluate_model


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    *,
    split_files: SplitFiles,
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = .001,
    max_tokens: int = 512,
    d_model: int = 16,
    dropout: float = .1,
    seed: int = 42,
    threads: int = 1,
) -> dict[str, object]:
    """按用户窗口训练 DIN，跳过没有成熟标签的批次。"""
    setup_training(epochs, batch_size, learning_rate, seed, threads)
    started = time.perf_counter()
    datasets, index, inputs = load_data(
        data_dir, max_tokens, split_files=training_files(split_files))
    features = inputs['feature_state']
    baseline = inputs['baseline']
    max_history = inputs['max_history']
    model = DINRanker(len(index.item_ids), features, max_history, max_tokens, d_model, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    loader = training_loader(datasets[Split.TRAIN], batch_size, seed, collate_fn=collate_windows)

    config = dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed,
                  threads=threads, selection='validation_masked_bce', teacher_checkpoint=None)
    output_dir = Path(output_dir)
    best_loss, best_epoch = math.inf, 0
    output = TrainingOutput(
        output_dir, version=1, model_type='din', model_config=model.config,
        input_config=inputs,
        baseline=baseline, training_config=config,
    )
    with reserve_output_dir(output_dir):
        for epoch in range(1, epochs + 1):
            model.train()
            sums, counts = torch.zeros(len(ACTIONS)), torch.zeros(len(ACTIONS))
            skipped = 0
            for batch in loader:
                selected = batch['groups'].eq(TokenGroup.TARGET)
                mask = batch['mask'][selected]
                if not mask.any():
                    skipped += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                # 与蒸馏时保持一致，预测头只处理曝光候选。
                hidden = model.representations(**model_inputs(batch, MODEL_INPUTS))[selected]
                logits = model.head(hidden)
                loss, batch_sums, batch_counts = masked_loss_with_stats(logits, batch['labels'][selected], mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                sums += batch_sums
                counts += batch_counts

            training = dict(training_loss=(sums / counts.clamp_min(1)).tolist(),
                            valid_counts=counts.long().tolist(), skipped_batches=skipped)
            validation = evaluate_model(model, datasets[Split.VALIDATION], baseline, batch_size)
            if validation['loss'] < best_loss:
                best_loss, best_epoch = validation['loss'], epoch
                best_validation = validation
                output.save_best(model, best_epoch=epoch, validation=validation)
            output.log_epoch(epoch=epoch, **training, validation=validation)
            print(f'第 {epoch}/{epochs} 轮：验证 BCE={validation["loss"]:.6f}', flush=True)

        result = dict(best_epoch=best_epoch, validation=best_validation,
                      training_config=config,
                      model_config=model.config,
                      parameter_count=sum(p.numel() for p in model.parameters()),
                      elapsed_seconds=time.perf_counter()-started)
        output.write_summary(result)
    return result


def main() -> None:
    parser = parser_for('用成熟标签训练 DIN 基线')
    add_sample_files(parser, MTGR)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='每批用户窗口数')
    parser.add_argument('--max-tokens', type=int, default=512, help='窗口长度上限')
    parser.add_argument('--d-model', type=int, default=16, help='模型隐藏维度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
    parser.add_argument('--learning-rate', type=float, default=.001, help='优化器学习率')
    parser.add_argument('--dropout', type=float, default=.1, help='训练时随机丢弃的概率')
    args = parser.parse_args()
    train(**training_options(args))


if __name__ == '__main__':
    main()
