"""准备曝光与点击样本时核对历史边界、切分和监督信号。"""
import bisect
from collections.abc import Mapping, Sequence
from typing import Union, cast

from common.samples import Split
from common.ranking import ACTIONS
from hstu.data.events import EventLog
from hstu.data.schema import ClickReference, RankingReference


def validate_supervision(request: RankingReference) -> None:
    """候选顺序决定标签和掩码的行序。未成熟的任务必须隐藏真实反馈。

    :param request: 包含候选、逐项标签与可见性掩码的请求记录。
    """
    labels = request['labels']
    masks = request['mask']
    count = len(request['candidates'])
    if len(labels) != count or len(masks) != count:
        raise ValueError('候选、标签和掩码数量须一致')

    for target, mask in zip(labels, masks):
        if len(target) != len(ACTIONS):
            raise ValueError('标签维度须与任务数一致')
        if len(mask) != len(ACTIONS):
            raise ValueError('掩码维度须与任务数一致')
        for value, visible in zip(target, mask):
            if not visible and value:
                raise ValueError('未成熟标签须置零')


def validate_references(
    splits: Mapping[str, Sequence[Union[ClickReference, RankingReference]]],
    log: EventLog,
    retrieval: bool,
) -> None:
    """曝光按请求去重，召回按用户与点击位置去重，二者都不能读取未来事件。

    :param splits: 按切分名称组织的样本记录。
    :param log: 原始曝光与反馈日志，包含切分时间和按用户建立的事件索引。
    :param retrieval: 是否按点击时间和点击位置校验召回样本。
    """
    train_end = log.meta['train_end']
    validation_end = log.meta['validation_end']
    observed_until = log.meta['observed_until']
    intervals = {
        Split.TRAIN: (0, train_end),
        Split.VALIDATION: (train_end, validation_end),
        Split.TEST: (validation_end, observed_until + int(retrieval)),
    }
    seen = set()
    for split, references in splits.items():
        begin, end = intervals[split]
        for row in references:
            user = row['user_id']
            timestamp = row['timestamp']
            rid = row['request_id']
            if not begin <= timestamp < end:
                raise ValueError('目标或请求不属于保存的数据集时间范围')
            if row['history_end'] != bisect.bisect_left(log.history_times[user], timestamp):
                raise ValueError('历史截止位置必须严格排除同秒及未来事件')
            key: Union[int, tuple[int, int]]
            if retrieval:
                row = cast(ClickReference, row)
                position = row['position']
                if not 0 <= position < len(log.histories[user]):
                    raise ValueError('目标点击位置越界')
                event = log.histories[user][position]
                if (event['action'] != 'click' or event['timestamp'] != timestamp
                        or event['request_id'] != rid or event['item_id'] != row['target']):
                    raise ValueError('目标引用与序列中的点击不一致')
                key = (user, position)
            else:
                validate_supervision(cast(RankingReference, row))
                key = rid
            if key in seen:
                raise ValueError('同一目标或请求不得重复或跨数据集出现')
            seen.add(key)
