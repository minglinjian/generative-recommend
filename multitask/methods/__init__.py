"""显式策略工厂，不耦合数据或模型结构。"""
from collections.abc import Sequence

from .base import EqualWeighting
from .dwa import DynamicWeightAverage
from .gradnorm import GradNorm
from .mgda import MGDA
from .pcgrad import PCGrad
from .uncertainty import UncertaintyWeighting

METHODS = dict(equal=EqualWeighting, uwl=UncertaintyWeighting, dwa=DynamicWeightAverage,
               gradnorm=GradNorm, pcgrad=PCGrad, mgda=MGDA)


def create_method(name: str, task_types: Sequence[str], **kwargs: float) -> EqualWeighting:
    """根据策略名称创建与目标列顺序一致的梯度合并策略。

    :param name: 策略注册表中的方法名称。
    :param task_types: 依标签列顺序排列的任务类型，区分二分类与回归。
    :param kwargs: 传给选定策略的学习率、随机种子等关键字参数。
    """
    if name not in METHODS:
        raise ValueError(f'不支持的优化方法：{name}')
    return METHODS[name](task_types, **kwargs)
