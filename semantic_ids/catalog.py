"""固定 Item 库的消歧目录；指纹绑定完整映射与各位置容量。"""

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from common.runtime import write_json
from common.schema import FilePath, ItemId
from common.validation import integer

from .vocabulary import SID, RawSID, Vocabulary


class CatalogPayload(TypedDict):
    version: int
    item_ids: tuple[ItemId, ...]
    codes: tuple[RawSID, ...]
    sizes: tuple[int, ...]


class Catalog:
    version = 1

    def __init__(
        self,
        item_ids: Sequence[ItemId],
        codes: Sequence[Sequence[int]],
        sizes: Sequence[int],
    ) -> None:
        """按商品 ID 排序，为原始码相同的商品追加消歧位并建立双向映射。

        :param item_ids: 商品库中的外部 ID，顺序与对应商品数据一致。
        :param codes: 每件商品在各量化层的原始码，顺序须与 item_ids 一致。
        :param sizes: 各量化层的容量，不包含由目录推导的末尾消歧位。
        :raises ValueError: 商品 ID 重复、商品与编码未对齐，或码本容量无效。
        """
        if not item_ids or len(item_ids) != len(codes):
            raise ValueError('Item 与 SID 必须非空且等长')
        if any(type(item) is not int for item in item_ids) or len(set(item_ids)) != len(item_ids):
            raise ValueError('item_id 必须是唯一整数')
        # 相同原始码的商品按 ID 升序分配从 0 开始的消歧位，避免输入顺序影响最终 SID。
        rows = sorted(zip(item_ids, codes))
        self.item_ids: tuple[ItemId, ...] = tuple(item for item, _ in rows)
        self.codes: tuple[RawSID, ...] = tuple(tuple(code) for _, code in rows)
        self.raw_sizes: tuple[int, ...] = tuple(sizes)
        counts: dict[RawSID, int] = defaultdict(int)
        self.item_to_sid: dict[ItemId, SID] = {}
        for item, code in zip(self.item_ids, self.codes):
            self.item_to_sid[item] = (*code, counts[code])
            counts[code] += 1
        # 所有组共用末位词表，容量由碰撞最多的一组决定。
        self.sizes: tuple[int, ...] = (*self.raw_sizes, max(counts.values()))
        self.vocabulary = Vocabulary(self.sizes)
        self.sid_to_item: dict[SID, ItemId] = {sid: item for item, sid in self.item_to_sid.items()}
        encoded = json.dumps(self._payload(), sort_keys=True, separators=(',', ':')).encode()
        self.fingerprint = hashlib.sha256(encoded).hexdigest()

    def _payload(self) -> CatalogPayload:
        """返回计算目录指纹所用的版本、商品 ID、原始码及各层容量。"""
        return dict(version=self.version, item_ids=self.item_ids,
                    codes=self.codes, sizes=self.raw_sizes)

    def save(self, path: FilePath) -> None:
        """将目录内容和指纹写入 JSON 文件。

        :param path: 目标 JSON 文件路径，已有文件将被覆盖。
        """
        write_json(Path(path), dict(self._payload(), fingerprint=self.fingerprint))

    @classmethod
    def load(cls, path: FilePath) -> 'Catalog':
        """从 JSON 重建消歧映射并核对指纹，返回可用于编码的商品目录。

        :param path: 要读取的文件路径。
        :raises ValueError: 目录格式、版本或内容指纹无效。
        """
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('SID 目录必须是 JSON 对象')
        if type(data.get('version')) is not int or data['version'] != cls.version:
            raise ValueError('不支持的 SID 目录版本')
        if (not all(isinstance(data.get(key), list) for key in ('item_ids', 'codes', 'sizes'))
                or not all(isinstance(code, list) for code in data['codes'])
                or not isinstance(data.get('fingerprint'), str)):
            raise ValueError('SID 目录缺少必需字段或字段类型错误')
        result = cls(data['item_ids'], data['codes'], data['sizes'])
        if result.fingerprint != data.get('fingerprint'):
            raise ValueError('SID 目录指纹不匹配，文件可能已损坏')
        return result

    @classmethod
    def from_csv(cls, path: FilePath, sizes: Sequence[int]) -> 'Catalog':
        """按表头中的码本顺序读取商品原始码，返回带消歧位的目录。

        :param path: 首列为商品 ID、其余列按码本顺序排列的 CSV 路径。
        :param sizes: 各量化层的容量，不包含由目录推导的末尾消歧位。
        :raises ValueError: 表头、列数或整数编码无效。
        """
        with Path(path).open(newline='', encoding='utf-8') as stream:
            reader = csv.reader(stream)
            expected = ['item_id'] + [f'sid_{i + 1}' for i in range(len(sizes))]
            if next(reader, None) != expected:
                raise ValueError('SID CSV 表头与码本数量不符')
            rows = []
            for row in reader:
                if len(row) != len(expected):
                    raise ValueError('SID CSV 行长度错误')
                rows.append([int(value) for value in row])
        return cls([row[0] for row in rows], [row[1:] for row in rows], sizes)

    def encode_history(self, history: Sequence[ItemId], max_history: int) -> list[int]:
        """按商品截取最近历史，再把各商品的 SID 编码拼接成一维 token 列表。

        :param history: 从早到晚排列的历史商品 ID。
        :param max_history: 每个请求最多保留的最近历史商品数。
        :raises ValueError: 历史为空、最大长度或商品编码无效。
        :raises KeyError: 截取后的历史中含未知商品。
        """
        integer(max_history, '最大历史长度', 1)
        if not history:
            raise ValueError('历史必须非空，最大历史长度必须为正数')
        # 先按商品数截断，再展开码字，保证窗口起点落在完整商品的开头。
        return [token for item in history[-max_history:]
                for token in self.vocabulary.encode(self.item_to_sid[item])]
