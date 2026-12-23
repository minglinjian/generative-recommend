"""奖励验证和 GBPO 使用完全相同的采样、反馈与优势计算。"""
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from onerec.training.cli import DATA, V2_SFT
from onerec.modules.generation import Generator

from onerec.reward.simulator import Simulator
from onerec.training.advantages import advantages
from onerec.training.policy import Exposure, sample


def add_exposure_options(parser: ArgumentParser) -> None:
    parser.add_argument('--simulation-dir', type=Path, default=DATA, help='模拟用户初始状态、商品向量和模拟配置所在目录')
    parser.add_argument('--checkpoint', type=Path, default=V2_SFT, help='V2 监督权重')
    parser.add_argument('--dislike-rate', type=float, default=0.3, help='未点赞且快速跳过时的点踩概率')


def rollout(
    generator: Generator, simulator: Simulator, users: Sequence[int],
) -> tuple[Exposure, Tensor, list[dict[str, object]]]:
    """先保存曝光前的上下文，反馈只能影响后续请求。"""
    limit = generator.model.config['max_history']
    records: list[dict[str, object]] = []
    requests = [simulator.sample(user, limit) for user in users]
    histories = [row['history'] for row in requests]
    contexts = [row['context'] for row in requests]
    exposure = sample(generator, contexts)
    feedback = [simulator.expose(u, items) for u, items in zip(users, exposure.items)]
    scores = torch.tensor([f[1] for f in feedback])
    dislikes = torch.tensor([f[2] for f in feedback])
    advantage = advantages(scores, dislikes)
    for i, user in enumerate(users):
        records.append(dict(user_id=user, history=histories[i], context=contexts[i], videos=feedback[i][0],
                            percentiles=feedback[i][1], dislikes=feedback[i][2],
                            advantages=advantage[i].tolist(), old=exposure.old[i].tolist()))
    return exposure, advantage, records
