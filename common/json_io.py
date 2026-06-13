"""跨算法复用的 JSON Lines 读写与内容指纹。"""

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NoReturn

from common.schema import FilePath, JsonRow


def fingerprint(value: object) -> str:
    """将 JSON 可序列化内容规范化后计算 SHA-256，用于绑定数据与模型。

    字典键顺序不影响指纹，列表顺序仍有意义；非有限数值会被拒绝。

    :param value: 需要计算内容指纹的可 JSON 序列化对象。
    """
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def read_lines(path: FilePath) -> list[JsonRow]:
    """读取 UTF-8 TXT，返回每行 JSON 对象组成的列表。

    空行、非对象和非有限浮点数（含指数溢出）均报错，并附文件名及行号；空文件返回空列表。

    :param path: 要读取的文件路径。
    """
    rows = []
    def reject_constant(value: str) -> NoReturn:
        """供 JSON 解析器调用，拒绝标准 JSON 不允许的非有限数值。

        :param value: 解析器遇到的非法数值常量文本。
        """
        raise ValueError(f'不允许非有限 JSON 数值：{value}')
    def finite_float(value: str) -> float:
        """解析 JSON 浮点文本，拒绝转换后溢出为无穷大的数值。

        :param value: JSON 数字的原始文本。
        """
        # 合法的指数写法也可能溢出为 inf，parse_constant 只拦截 NaN/Infinity 字面量。
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f'JSON 数值超出有限浮点范围：{value}')
        return parsed
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, parse_constant=reject_constant, parse_float=finite_float)
                if not isinstance(row, dict):
                    raise ValueError('每行必须是 JSON 对象')
            except ValueError as exc:
                raise ValueError(f'{Path(path).name} 第 {number} 行格式错误：{exc}') from exc
            rows.append(row)
    return rows


def write_lines(path: FilePath, rows: Iterable[Mapping[str, object]]) -> None:
    """把字典序列写为一行一个 JSON 对象的 TXT；以独占创建方式拒绝覆盖已有文件。

    :param path: 目标文件路径，已有文件不会被覆盖。
    :param rows: 按写入顺序提供的记录，每条单独占一行。
    """
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


