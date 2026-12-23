"""动态混合掩码：权限按语义和真实时间决定，不依赖 Token 排列顺序。"""
import torch
from torch import Tensor

from mtgr.schema import TokenGroup


def attention_mask(groups: Tensor, timestamps: Tensor) -> Tensor:
    """返回 bool[B,L,L]，行是 query，列是 key。

    静态块双向可见；实时仅能被更晚的实时/目标读取；候选只能被自身读取。
    显式保留实时自身，排除其他同秒事件，避免猜测秒内因果顺序。

    :param groups: 每个位置的语义组编号 [B,L]，零表示补齐。
    :param timestamps: 各位置对应的时间戳 [B,L]，单位为秒。
    """
    valid = groups.ne(0)
    # 广播成 [批次,查询位置,键位置]，每一行表示一个查询能读取哪些列。
    query, key = groups.unsqueeze(2), groups.unsqueeze(1)
    static_key = (key == TokenGroup.PROFILE) | (key == TokenGroup.STATIC)
    dynamic_query = (query == TokenGroup.REALTIME) | (query == TokenGroup.TARGET)
    # 严格早于查询的实时事件才能作为历史，同一时刻的不同位置不能靠排列顺序互相读取。
    earlier = timestamps.unsqueeze(1) < timestamps.unsqueeze(2)
    diagonal = torch.eye(groups.shape[1], dtype=torch.bool, device=groups.device).unsqueeze(0)
    allowed = static_key | (dynamic_query & key.eq(TokenGroup.REALTIME) & earlier) | diagonal
    return allowed & valid.unsqueeze(2) & valid.unsqueeze(1)
