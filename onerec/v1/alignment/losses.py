"""DPO 比较策略与冻结参考的列表对数胜算差。"""
from torch import Tensor
from torch.nn import functional as F


def dpo(
    chosen: Tensor,
    rejected: Tensor,
    ref_chosen: Tensor,
    ref_rejected: Tensor,
    beta: float,
) -> tuple[Tensor, Tensor]:
    """比较当前策略与参考模型对两条列表的相对偏好。

    :param chosen: 当前策略对偏好列表的对数概率 [B]。
    :param rejected: 当前策略对落选列表的对数概率 [B]。
    :param ref_chosen: 冻结参考模型对偏好列表的对数概率 [B]。
    :param ref_rejected: 冻结参考模型对落选列表的对数概率 [B]。
    :param beta: 策略相对参考模型的对数胜算差缩放系数。
    :return: 平均 DPO 损失和脱离计算图的逐对分数，正值表示偏好方向正确。
    """
    logits = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    return -F.logsigmoid(logits).mean(), logits.detach()
