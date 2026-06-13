"""跨算法复用的整数参数校验。"""

from typing import Optional


def integer(value: object, name: str, minimum: Optional[int] = None) -> int:
    """校验配置或 ID 是真正的整数（拒绝 bool），并返回原值；minimum 可限定下界。

    :param value: 待校验的输入值。
    :param name: 需校验的字段名称，用于报错。
    :param minimum: 允许的最小整数，包含边界，省略时不限制下界。
    """
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f'{name} 必须为整数' + (f'且不小于 {minimum}' if minimum is not None else ''))
    return value


