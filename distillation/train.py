"""独立 DIN 基线及三种蒸馏实验，验证 BCE 选模，测试仅最终运行。"""
import math
import time
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from common.cli import MTGR, add_sample_files, parser_for, training_options
from common.json_io import fingerprint
from common.runtime import reserve_output_dir
from common.samples import Split
from common.schema import FilePath, SplitFiles
from common.training import TrainingOutput, training_loader, validate_training_options
from din.export import load_ranker
from din.model import DINRanker
from mtgr.data.dataset import collate_windows, load_data
from mtgr.evaluate import evaluate_model, fit_baseline
from mtgr.export import load_ranker as load_teacher
from mtgr.features import fit_features

from .benchmark import measure_forward_ms
from .epoch import DistillationConfig, train_epoch
from .losses import validate_temperature

DEFAULT_TEACHER = MTGR / 'teacher/best.pt'


def train(
    data_dir: FilePath,
    output_dir: FilePath,
    teacher_checkpoint: Optional[FilePath] = None,
    method: str = 'none',
    feature_metric: str = 'mse',
    temperature: float = 1.,
    weight: float = 1.,
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = .001,
    max_history: int = 20,
    max_tokens: int = 512,
    d_model: int = 16,
    dropout: float = .1,
    seed: int = 42,
    threads: int = 1,
    split_files: Optional[SplitFiles] = None,
    sequences_file: Optional[FilePath] = None,
) -> dict[str, object]:
    """用验证集真实标签的 BCE 选择学生模型，使不同蒸馏方式使用同一选模标准。

    :param data_dir: 包含样本清单与固定切分文件的目录。
    :param output_dir: 写入本次产物的目录，须不存在或为空。
    :param teacher_checkpoint: 启用蒸馏时必填的教师权重路径，纯监督训练时须省略。
    :param method: 可选，选择纯监督、输出分数蒸馏、特征蒸馏或请求内关系蒸馏。
    :param feature_metric: 可选，学生与教师隐藏向量的差异度量。
    :param temperature: 可选，概率分布的温度系数，须为有限正数。
    :param weight: 可选，蒸馏损失在联合目标中的系数。
    :param epochs: 可选，完整遍历训练集的轮数。
    :param batch_size: 可选，单批最多处理的样本数，须为正整数。
    :param learning_rate: 可选，优化器每步更新参数的学习率。
    :param max_history: 可选，窗口开始前最多保留的静态历史事件数，不截断窗口内实时事件。
    :param max_tokens: 可选，单个用户窗口允许的 Token 总数上限，超限时报错。
    :param d_model: 可选，每个位置的隐藏向量维度。
    :param dropout: 可选，训练时随机丢弃激活值的概率。
    :param seed: 可选，控制随机初始化或抽样顺序的种子。
    :param threads: 可选，CPU 计算使用的线程数。
    :param split_files: 可选，只读取映射中列出的切分，省略整个映射时读取目录中的全部切分。
    :param sequences_file: 可选，用户完整序列文件，按样本中的截止位置截取历史。
    :return: 本次实验的最优轮次、验证与测试结果及运行配置。
    """
    if method not in ('none', 'logit', 'feature', 'relation') or feature_metric not in ('mse', 'cosine'):
        raise ValueError('蒸馏方式或特征损失无效')
    validate_temperature(temperature)
    validate_training_options(epochs, batch_size, learning_rate, seed, threads)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('蒸馏权重须为非负有限数')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    started = time.perf_counter()
    teacher, teacher_state = None, None
    if method != 'none':
        if teacher_checkpoint is None:
            raise ValueError('蒸馏必须指定 Teacher checkpoint')
        teacher, teacher_state = load_teacher(teacher_checkpoint)
        teacher.eval().requires_grad_(False)
        # 两个模型必须看到相同的历史范围，才能按候选位置对齐输出。
        max_history, max_tokens = teacher.config['max_history'], teacher.config['max_tokens']
    elif teacher_checkpoint is not None:
        raise ValueError('纯 BCE 基线无需 Teacher checkpoint')

    datasets, index, manifest = load_data(
        data_dir, max_history, max_tokens, split_files=split_files, sequences_file=sequences_file)
    if teacher_state and index.item_ids != teacher_state['data_manifest']['metadata']['item_ids']:
        raise ValueError('教师与学生的商品索引不一致')
    features = fit_features(datasets[Split.TRAIN])
    if teacher and features != teacher.config['feature_state']:
        raise ValueError('Teacher 与 Student 训练特征统计不一致')
    baseline = fit_baseline(datasets[Split.TRAIN])
    data_fingerprint = fingerprint(manifest)
    model = DINRanker(len(index.item_ids), features, max_history, max_tokens, d_model, dropout)
    projector = nn.Linear(d_model, teacher.config['d_model']) if method == 'feature' and teacher is not None else None
    parameters = list(model.parameters()) + (list(projector.parameters()) if projector is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=.01)
    loader = training_loader(datasets[Split.TRAIN], batch_size, seed, collate_fn=collate_windows)

    loss_config = DistillationConfig(method=method, feature_metric=feature_metric, temperature=temperature, weight=weight)
    config = dict(loss_config,
                  epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed, threads=threads,
                  selection='validation_masked_bce', teacher_checkpoint=str(teacher_checkpoint) if teacher else None,
                  relation_score='mean_task_probability', distillation_candidates='all_training_exposures')
    output_dir = Path(output_dir)
    best_loss, best_epoch = math.inf, 0
    output = TrainingOutput(
        output_dir, version=1, model_type='din', model_config=model.config,
        data_manifest=manifest, data_fingerprint=data_fingerprint,
        baseline=baseline, training_config=config,
    )
    with reserve_output_dir(output_dir):
        for epoch in range(1, epochs + 1):
            training = train_epoch(model, loader, optimizer, teacher, projector, loss_config)
            validation = evaluate_model(model, datasets[Split.VALIDATION], baseline, batch_size)
            if validation['loss'] < best_loss:
                best_loss, best_epoch = validation['loss'], epoch
                projector_state = projector.state_dict() if projector is not None else None
                output.save_best(model, projector_state=projector_state,
                                 best_epoch=epoch, validation=validation)
            output.log_epoch(epoch=epoch, **training, validation=validation)
            print(f'第 {epoch}/{epochs} 轮：验证 BCE={validation["loss"]:.6f}', flush=True)

        best, state = load_ranker(output.best_path)
        test_result = evaluate_model(best, datasets[Split.TEST], baseline, batch_size)
        timings = measure_forward_ms(datasets[Split.TEST], state, best, teacher)
        result = dict(best_epoch=best_epoch, validation=state[Split.VALIDATION],
                      test=test_result, training_config=config,
                      single_request_forward_ms=timings,
                      model_config=model.config, data_fingerprint=data_fingerprint,
                      parameter_count=sum(p.numel() for p in model.parameters()),
                      elapsed_seconds=time.perf_counter()-started)
        output.write_summary(result)
    return result


def main() -> None:
    """按命令行选项训练 DIN 基线，或用 MTGR 教师执行指定的蒸馏实验。"""
    parser = parser_for('DIN 基线与 MTGR Teacher 三种独立蒸馏实验')
    add_sample_files(parser, MTGR, sequences=True)
    parser.add_argument('--output-dir', required=True, help='新建或空的输出目录')
    parser.add_argument('--teacher-checkpoint', type=Path,
                        help=f"仅蒸馏时读取的教师权重，省略时使用 {DEFAULT_TEACHER}")
    parser.add_argument('--method', choices=['none', 'logit', 'feature', 'relation'], default='none',
                        help='蒸馏方式，none 仅训练 DIN 基线')
    parser.add_argument('--feature-metric', choices=['mse', 'cosine'], default='mse', help='特征蒸馏的距离度量')
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='每批用户窗口数')
    parser.add_argument('--max-history', type=int, default=20, help='基线的最大历史事件数，蒸馏沿用教师配置')
    parser.add_argument('--max-tokens', type=int, default=512, help='基线的窗口长度上限，蒸馏沿用教师配置')
    parser.add_argument('--d-model', type=int, default=16, help='学生模型隐藏维度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--threads', type=int, default=1, help='CPU 计算线程数')
    parser.add_argument('--temperature', type=float, default=1., help='软标签或关系分布的温度')
    parser.add_argument('--weight', type=float, default=1., help='蒸馏损失权重')
    parser.add_argument('--learning-rate', type=float, default=.001, help='优化器学习率')
    parser.add_argument('--dropout', type=float, default=.1, help='训练时随机丢弃的概率')
    args = parser.parse_args()
    if args.method != 'none' and args.teacher_checkpoint is None:
        args.teacher_checkpoint = DEFAULT_TEACHER
    train(**training_options(args))


if __name__ == '__main__':
    main()
