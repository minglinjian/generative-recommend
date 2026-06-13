"""可选的离线批次诊断，检查自定义编码或组批逻辑，训练和推理不依赖此模块。"""
from hstu.data.schema import EventBatch
from hstu.inputs import ACTION_IDS, CANDIDATE, PAD, START


def audit_batch(batch: EventBatch, *, ranking: bool) -> None:
    """检查 collate 后的历史和候选边界，报错行号从 1 开始。

    排序末位为候选，召回全部有效位置均为历史。逐行检查便于定位问题，
    只在排查数据时调用，正常训练由加载器保证原始事件的时间边界。

    :param batch: 待处理的批次，包含模型输入及辅助字段。
    :param ranking: 是否按末位为候选的排序格式校验，关闭时按召回历史校验。
    """
    items = batch['item_ids'].tolist()
    actions = batch['actions'].tolist()
    times = batch['timestamps'].tolist()
    lengths = batch['lengths'].tolist()
    if not len(items) == len(actions) == len(times) == len(lengths):
        raise ValueError('各字段批量大小不一致')

    for row, length in enumerate(lengths):
        events = list(zip(items[row], actions[row], times[row]))
        if not len(items[row]) == len(actions[row]) == len(times[row]):
            raise ValueError(f'第 {row + 1} 行各字段长度不一致')
        try:
            _audit_sequence(events, length, ranking)
        except ValueError as exc:
            raise ValueError(f'第 {row + 1} 行：{exc}') from exc


def _audit_sequence(events: list[tuple[int, int, int]], length: int, ranking: bool) -> None:
    """检查单行的有效长度、起始标记、候选位置和右侧补齐。

    :param events: 按位置排列的商品索引、行为索引和时间戳三元组。
    :param length: 包含起始或候选标记、排除右侧补齐的有效长度。
    :param ranking: 是否按末位为候选的排序格式校验，关闭时按召回历史校验。
    """
    history_end = length - 1 if ranking else length
    if history_end < 1 or length > len(events):
        raise ValueError('历史长度无效')
    if any(event != (PAD, PAD, 0) for event in events[length:]):
        raise ValueError('右侧补齐位置必须为零')

    start_time = 0
    if ranking:
        item, action, start_time = events[history_end]
        if item <= PAD or action != CANDIDATE:
            raise ValueError('排序末位必须是候选商品')

    history = events[:history_end]
    if history[0][1] == START:
        if history != [(PAD, START, start_time)]:
            raise ValueError('空历史的起始标记无效')
        return

    previous = 0
    for item, action, timestamp in history:
        if item <= PAD or action not in ACTION_IDS.values():
            raise ValueError('历史商品或行为编号无效')
        if timestamp < previous or (ranking and timestamp >= start_time):
            raise ValueError('历史须按时间排序并严格早于候选')
        previous = timestamp
