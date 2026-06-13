"""DIN 基线与知识蒸馏共享候选提取和学生参数更新。"""
from typing import Optional, TypedDict

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from common.schema import model_inputs
from din.model import DINRanker
from hstu.ranking.losses import masked_loss
from mtgr.data.dataset import MODEL_INPUTS
from mtgr.model import MTGRRanker
from mtgr.schema import TokenGroup

from .losses import feature_loss, logit_loss, relation_loss


class DistillationConfig(TypedDict):
    method: str
    temperature: float
    feature_metric: str
    weight: float


class EpochMetrics(TypedDict):
    batch_mean_losses: dict[str, float]
    steps: int
    skipped_batches: int
    singleton_requests: int


def train_epoch(
    model: DINRanker,
    loader: DataLoader,
    optimizer: Optimizer,
    teacher: Optional[MTGRRanker],
    projector: Optional[Module],
    config: DistillationConfig,
) -> EpochMetrics:
    """在有监督的候选上计算分类损失，并按配置加入教师信号来更新学生模型。

    :param model: 本轮接受梯度更新的学生排序器。
    :param loader: 提供同一批用户窗口，供教师和学生按位置对齐候选。
    :param optimizer: 管理本轮可训练参数的优化器，按批更新。
    :param teacher: 已冻结的教师排序器，纯监督训练时为空。
    :param projector: 特征蒸馏时将学生表示映射到教师维度的可训练层。
    :param config: 蒸馏方式、特征度量、温度与蒸馏权重。
    :return: 各损失的批均值、更新次数、跳过批数和单候选请求数。
    """
    method = config['method']
    temperature = config['temperature']
    feature_metric = config['feature_metric']
    weight = config['weight']
    # 特征蒸馏的投影层也参与梯度裁剪。
    parameters = []
    for group in optimizer.param_groups:
        parameters.extend(group['params'])
    model.train()
    totals = dict(bce=0., distillation=0., total=0.)
    steps = skipped = singletons = 0
    for batch in loader:
        selected = batch['groups'].eq(TokenGroup.TARGET)
        inputs = model_inputs(batch, MODEL_INPUTS)
        mask, labels = batch['mask'][selected], batch['labels'][selected]
        has_labels = bool(mask.any())
        # 即使梯度为零，AdamW 的动量和权重衰减也可能改变参数。
        if not has_labels and (teacher is None or weight == 0):
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        hidden = model.representations(**inputs)[selected]
        logits = model.head(hidden)
        # 真实标签只在观察期结束后可用，教师预测覆盖所有曝光候选。
        bce = logits.sum() * 0
        if has_labels:
            bce = masked_loss(logits, labels, mask)

        distillation = logits.sum() * 0
        if teacher is not None:
            with torch.no_grad():
                teacher_hidden = teacher.representations(**inputs)[selected]
                teacher_logits = teacher.head(teacher_hidden)
            if method == 'logit':
                distillation = logit_loss(logits, teacher_logits, temperature)
            elif method == 'feature':
                if projector is None:
                    raise ValueError('特征蒸馏需要投影层')
                projected = projector(hidden)
                distillation = feature_loss(projected, teacher_hidden, feature_metric)
            else:
                # 同一窗口可能有多个请求，排序关系只在各自的候选集合内成立。
                request_ids = batch['request_ids'][selected]
                distillation, count = relation_loss(logits, teacher_logits, request_ids, temperature)
                singletons += count
                # 每个单候选请求恰占一行，全部为单候选时没有可比较的排序关系。
                if not has_labels and count == request_ids.numel():
                    skipped += 1
                    continue
        loss = bce + weight * distillation
        if not torch.isfinite(loss):
            raise ValueError('训练损失出现非有限值')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        for key, value in [('bce', bce), ('distillation', distillation), ('total', loss)]:
            totals[key] += float(value.detach())
        steps += 1
    return dict(
        batch_mean_losses={name: total / max(steps, 1) for name, total in totals.items()},
        steps=steps, skipped_batches=skipped, singleton_requests=singletons,
    )
