"""有序 Item 序列协议及 next-item 时间切分。"""
import json
from pathlib import Path
from typing import Optional

from common.samples import Split
from common.schema import FilePath, UserHistories
from tiger.data.schema import HistoryTarget, TargetReference


def validate_sequences(sequences: UserHistories) -> None:
    """校验 next-item 数据为非空 {用户整数 ID: 有序 Item 整数列表}，每用户至少四次交互。

    :param sequences: 从用户 ID 到完整有序序列的映射。
    """
    if not isinstance(sequences, dict) or not sequences:
        raise ValueError('用户序列必须是非空字典')
    for user, items in sequences.items():
        if type(user) is not int or not isinstance(items, list) or len(items) < 4:
            raise ValueError('用户 ID 必须为整数，每用户至少需要四次有序交互')
        if any(type(item) is not int for item in items):
            raise ValueError('交互 item_id 必须为整数')


def split_sequences(
    sequences: UserHistories,
    max_history: Optional[int] = None,
    include_training: bool = True,
) -> tuple[list[HistoryTarget], ...]:
    """将每用户最后一次交互留作测试、倒数第二次留作验证，之前展开 next-item 训练对。

    返回 (training, validation, testing)，每项是 (历史 Item 列表, 下一个 Item)。
    max_history 按 Item 数截断，None 不截断；include_training=False 时跳过训练对构造。
    这是 SID 推荐的序列协议，不使用 HSTU 曝光日志的时间窗口标签。

    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param max_history: 每条样本保留的最近商品数，省略时使用全部前缀。
    :param include_training: 可选，是否为每个用户生成两个留出目标之前的训练样本。
    """
    if max_history is not None and (type(max_history) is not int or max_history <= 0):
        raise ValueError('最大历史长度必须为正整数')
    from common.sequences import slice_history
    references = sequence_references(sequences, include_training=include_training)
    result = []
    for split in Split.ALL:
        examples = []
        for row in references[split]:
            sequence = sequences[row['user_id']]
            length = max_history if max_history is not None else len(sequence)
            examples.append((slice_history(sequence, row['history_end'], length), row['target']))
        result.append(examples)
    return tuple(result)


def save_sequences(path: FilePath, sequences: UserHistories) -> None:
    """将用户序列按固定用户顺序写为版本 1 JSON；拒绝覆盖已有文件。

    :param path: 要新建的用户序列 JSON 文件，拒绝覆盖。
    :param sequences: 从用户 ID 到完整有序序列的映射。
    """
    validate_sequences(sequences)
    payload = dict(version=1, users=[dict(user_id=user, items=sequences[user])
                                    for user in sorted(sequences)])
    # 独立模拟入口也必须原子拒绝已有文件，不能只依赖生成前的 exists 检查。
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(text)


def load_sequences(path: FilePath) -> UserHistories:
    """读取版本 1 JSON，验证用户唯一及序列格式，返回 {user_id: items} 字典。

    :param path: 要读取的文件路径。
    """
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('交互序列必须是 JSON 对象')
    if type(data.get('version')) is not int or data['version'] != 1:
        raise ValueError('不支持的交互序列版本')
    if not isinstance(data.get('users'), list):
        raise ValueError('交互序列必须包含 users 列表')
    rows = data['users']
    sequences = {}
    for row in rows:
        if not isinstance(row, dict) or not {'user_id', 'items'} <= row.keys():
            raise ValueError('用户记录缺少 user_id 或 items')
        user = row['user_id']
        if type(user) is not int or user in sequences:
            raise ValueError('用户 ID 必须为不重复的整数')
        sequences[user] = row['items']
    validate_sequences(sequences)
    return sequences


def sequence_references(
    sequences: UserHistories,
    include_training: bool = True,
) -> dict[str, list[TargetReference]]:
    """固定每用户末两次留出，其余目标属于训练；不复制历史前缀。

    :param sequences: 从用户 ID 到完整有序序列的映射。
    :param include_training: 可选，是否为每个用户生成两个留出目标之前的训练样本。
    :return: 按切分名组织的目标引用，历史仅记录截止位置。
    """
    validate_sequences(sequences)
    splits: dict[str, list[TargetReference]] = {name: [] for name in Split.ALL}
    for user, items in sorted(sequences.items()):
        begin = 1 if include_training else len(items) - 2
        for position in range(begin, len(items)):
            split = Split.TEST if position == len(items) - 1 else (
                Split.VALIDATION if position == len(items) - 2 else Split.TRAIN)
            splits[split].append(dict(user_id=user, position=position,
                                      history_end=position, target=items[position]))
    return splits
