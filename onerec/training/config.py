"""策略模型和奖励模型共用的输入配置与梯度裁剪上限。"""
from argparse import Namespace
from collections.abc import Mapping, Sequence
from typing import Any

from common.validation import integer

# 各训练阶段采用相同的全局梯度范数上限，限制单批异常梯度的影响。
MAX_GRAD_NORM = 1.0


def shared_model_config(config: dict[str, Any], rows: Sequence[Mapping[str, Any]],
                        args: Namespace) -> dict[str, Any]:
    """沿用准备时的编码维度和历史窗口。"""
    user_ids = sorted({row['user_id'] for row in rows}) if args.user_id else None
    return dict(windows=config['windows'], user_ids=user_ids,
                vocab_size=config['vocab_size'], sid_length=config['sid_length'],
                session_size=config['session_size'], max_history=config['max_history'],
                d_model=integer(args.d_model, '隐藏维度', 1))
