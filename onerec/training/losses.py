"""逐码位预测、列表偏好与逐视频策略对齐损失。"""
import torch
from torch import Tensor
from torch.nn import functional as F

from semantic_ids.vocabulary import Vocabulary


def ntp_loss(log_probability: Tensor, targets: Tensor) -> Tensor:
    """将每条列表的对数概率求和，按有效 SID 码位数取负平均，排除商品分隔位。"""
    return -log_probability.sum() / targets.ne(Vocabulary.pad).sum()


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
    # 先在同一请求内比较两条列表，再扣除参考模型已有的偏好；两模型差距相同时分数为零。
    logits = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    return -F.logsigmoid(logits).mean(), logits.detach()


def gbpo(current: Tensor, old: Tensor, advantages: Tensor) -> Tensor:
    """技术报告式 11–12。分母停止梯度，视频优势广播到其全部 SID 码位。"""
    advantage = advantages.unsqueeze(-1)
    bound = torch.where(advantage >= 0, current.detach(), 1 - current.detach())
    denominator = torch.maximum(old.detach(), bound)
    return -(current / denominator * advantage).mean()
