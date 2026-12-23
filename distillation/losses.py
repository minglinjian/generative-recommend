"""二分类、候选表示与请求内排序蒸馏；Teacher 始终停止梯度。"""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from hstu.data.events import ACTIONS


def validate_temperature(temperature: float) -> None:
    """检查蒸馏温度是否为有限正数。

    :param temperature: 概率分布的温度系数，须为有限正数。
    :raises ValueError: 温度非正或不是有限数。
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('蒸馏温度须为有限正数')


def logit_loss(student: Tensor, teacher: Tensor, temperature: float = 1.) -> Tensor:
    """用教师给出的软标签监督学生的各任务预测。

    :param student: 学生模型输出，保留梯度。
    :param teacher: 教师模型输出，作为固定监督信号。
    :param temperature: 可选，概率分布的温度系数，须为有限正数。
    :return: 经温度平方校正的平均 KL 散度标量。
    """
    validate_temperature(temperature)
    if student.shape != teacher.shape or student.numel() == 0:
        raise ValueError('蒸馏 logits 必须非空且形状一致')
    # 二分类的正负两项分别用 s 和 -s 表示，温度越高分布越平缓，梯度只回到学生。
    s, t = student / temperature, teacher.detach() / temperature
    log_s = torch.stack((F.logsigmoid(s), F.logsigmoid(-s)), -1)
    log_t = torch.stack((F.logsigmoid(t), F.logsigmoid(-t)), -1)
    return F.kl_div(log_s, log_t, log_target=True, reduction='none').sum(-1).mean() * temperature**2


def feature_loss(student: Tensor, teacher: Tensor, metric: str = 'mse') -> Tensor:
    """比较同一候选在学生与教师模型中的隐藏表示。

    :param student: 学生模型输出，保留梯度。
    :param teacher: 教师模型输出，作为固定监督信号。
    :param metric: 可选，特征距离，支持均方误差或余弦距离。
    :return: 对候选取平均的特征损失标量，教师侧不参与反向传播。
    """
    if student.shape != teacher.shape or student.numel() == 0:
        raise ValueError('对齐后的表示须非空且形状一致')
    if metric == 'mse':
        return F.mse_loss(student, teacher.detach())
    if metric == 'cosine':
        return (1 - F.cosine_similarity(student, teacher.detach(), dim=-1, eps=1e-8)).mean()
    raise ValueError('特征损失仅支持 mse 或 cosine')


def relation_loss(
    student: Tensor,
    teacher: Tensor,
    request_ids: Tensor,
    temperature: float = 1.,
) -> tuple[Tensor, int]:
    """沿每个请求的完整候选集合归一化；返回损失及单候选请求数。

    :param student: 学生模型输出，保留梯度。
    :param teacher: 教师模型输出，作为固定监督信号。
    :param request_ids: 与候选逐行对齐的请求编号，用于组内比较。
    :param temperature: 可选，概率分布的温度系数，须为有限正数。
    """
    validate_temperature(temperature)
    if student.shape != teacher.shape or student.ndim != 2 or student.shape[1] != len(ACTIONS) or request_ids.shape != student.shape[:1]:
        raise ValueError(f'关系蒸馏需要 [N,{len(ACTIONS)}] logits 和 [N] 请求 ID')
    s, t = student.sigmoid().mean(-1), teacher.detach().sigmoid().mean(-1)
    losses, skipped = [], 0
    for rid in request_ids.unique():
        selected = request_ids == rid
        if selected.sum() < 2:
            skipped += 1
            continue
        # 这里沿同组候选归一化，比较候选之间的相对偏好，各行为的预测概率已在前面取均值。
        log_s = F.log_softmax(s[selected] / temperature, dim=0)
        log_t = F.log_softmax(t[selected] / temperature, dim=0)
        losses.append(F.kl_div(log_s, log_t, log_target=True, reduction='sum') * temperature**2)
    return (torch.stack(losses).mean() if losses else student.sum()*0), skipped
