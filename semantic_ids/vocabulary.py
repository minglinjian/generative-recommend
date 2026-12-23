"""为各 SID 位置分配互不重叠的 token 区间。"""
from collections.abc import Sequence

RawSID = tuple[int, ...]  # 量化器输出
SID = tuple[int, ...]  # 目录追加消歧位后的商品编码
TokenSequence = tuple[int, ...]  # 按位置加上词表偏移后的编码


class Vocabulary:
    pad, bos, eos = 0, 1, 2
    sid_offset = max(pad, bos, eos) + 1

    def __init__(self, sizes: Sequence[int]) -> None:
        """在特殊标记之后为各码位分配互不重叠的连续 token 区间。

        :param sizes: 各位置的码字容量，按编码顺序排列。
        :raises ValueError: 容量序列为空或含非正整数。
        """
        if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError('各 SID 位置容量必须为正整数')
        self.sizes: tuple[int, ...] = tuple(sizes)
        self.offsets: list[int] = []
        # 各层占用互不重叠的词表区间，同一个局部编号在不同层会映射到不同的 Token。
        offset = self.sid_offset
        for size in sizes:
            self.offsets.append(offset)
            offset += size
        self.size: int = offset

    def encode(self, sid: Sequence[int]) -> TokenSequence:
        """将一件商品的各位置码字映射到互不重叠的词表区间。

        :param sid: 按码本位置排列的一件商品的码字。
        :return: 加上各位置偏移后的 token 元组，顺序与输入一致。
        :raises ValueError: 码字数量不匹配，或码字不是对应位置范围内的整数。
        """
        if len(sid) != len(self.sizes):
            raise ValueError('SID 长度与词表不符')
        if any(type(code) is not int or not 0 <= code < size
               for code, size in zip(sid, self.sizes)):
            raise ValueError('SID 码字超出对应位置容量')
        return tuple(code + offset for code, offset in zip(sid, self.offsets))

    def decode(self, tokens: Sequence[int]) -> SID:
        """解码一件商品，不接受 BOS、EOS 或补齐位。

        :param tokens: 一件商品的完整编码，长度须等于词表中的位置数。
        :return: 去除词表偏移后的码字元组。
        :raises ValueError: token 数量、类型或所属位置区间不正确。
        """
        if len(tokens) != len(self.sizes):
            raise ValueError('token 数量与词表不符')
        sid = []
        for token, offset, size in zip(tokens, self.offsets, self.sizes):
            if type(token) is not int or not offset <= token < offset + size:
                raise ValueError('token 必须是对应位置区间内的整数')
            sid.append(token - offset)
        return tuple(sid)
