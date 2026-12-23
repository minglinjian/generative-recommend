"""用同一用户相似片长的历史观看时长计算分位数。"""
import math
from collections.abc import Sequence

from onerec.data.schema import VideoFeedback


def percentile(history: Sequence[VideoFeedback], duration: int, watch: int) -> float:
    """按片长的二进制数量级分桶，空桶取中性分位。"""
    bucket = math.floor(math.log2(duration))
    times = [v['watch'] for v in history if math.floor(math.log2(v['duration'])) == bucket]
    return sum(t <= watch for t in times) / len(times) if times else 0.5
