"""加载会话样本，并将整条列表转换为右移的解码输入和监督目标。"""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional, Union, cast, overload

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from common.items.dataset import load_items
from common.json_io import fingerprint, read_lines
from common.samples import Split
from common.schema import ItemId
from common.sequences import load_sequence_samples
from common.validation import integer
from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary

from ..features.context import Source, collate
from ..features.schema import USERS_FILE, FeatureConfig, split_context
from .schema import TASK, CandidateList, Event, Preference, SessionExample, SessionSample, SessionSplits, UserContext


class SessionExamples(Sequence[SessionExample]):
    """只展开当前请求的成熟前缀，商品历史供 TIGER 和消融实验使用。"""
    def __init__(self, data: 'SessionData', rows: Sequence[SessionSample], max_history: int) -> None:
        self.data = data
        self.rows = rows
        self.limit = integer(max_history, '最大历史', 1)

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, index: int) -> SessionExample: ...

    @overload
    def __getitem__(self, index: slice) -> list[SessionExample]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[SessionExample, list[SessionExample]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        row = self.rows[index]
        user = row['user_id']
        events = self.data.sequences[user][:row['history_end']]
        context = split_context(self.data.users[user], row['timestamp'], events, self.data.windows)
        history = watched_items(events, self.data.windows['skip_seconds'])
        return SessionExample(**row, context=context, history=history[-self.limit:])


def watched_items(events: Sequence[Event], skip: int) -> list[int]:
    """仅历史基线需要非空输入，全部跳过时用最近曝光兜底。"""
    return [e['item_id'] for e in events if e['watch'] >= skip] or [events[-1]['item_id']]


class SessionData:
    def __init__(
        self,
        *,
        sequences_file: Path,
        catalog_file: Path,
        train_file: Optional[Path] = None,
        validation_file: Optional[Path] = None,
        test_file: Optional[Path] = None,
        items_file: Optional[Path] = None,
    ) -> None:
        """加载准备好的会话样本，只开放显式指定的切分。

        :param sequences_file: 完整曝光序列，同目录须含清单与用户画像。
        :param catalog_file: 与样本匹配的商品语义目录文件。
        :param train_file: 可选，需要加载的训练样本文件。
        :param validation_file: 可选，需要加载的验证样本文件。
        :param test_file: 可选，需要加载的测试样本文件。
        :param items_file: 可选，与目录匹配的商品向量文件，用于计算覆盖率和多样性。
        """
        directory = sequences_file.parent
        files = {Split.TRAIN: train_file, Split.VALIDATION: validation_file, Split.TEST: test_file}
        selected = {split: path for split, path in files.items() if path is not None}
        self.sequences: dict[int, list[Event]]
        references, self.sequences, manifest = load_sequence_samples(
            directory, TASK, split_files=selected, sequences_file=sequences_file)
        self.references = cast(SessionSplits, references)
        self.identity = fingerprint(manifest)
        self.catalog = Catalog.load(catalog_file)
        meta = manifest['metadata']
        self.metadata = meta
        self.windows: FeatureConfig = meta['windows']
        users = read_lines(directory / USERS_FILE)
        if fingerprint(users) != meta['users']:
            raise ValueError('用户画像与样本清单不匹配')
        self.users = {u['user_id']: u for u in users}
        if self.catalog.fingerprint != meta['catalog']:
            raise ValueError('样本与商品目录指纹不匹配')
        self.size = meta['rules']['size']
        # 只有列表评估需要向量计算覆盖率和多样性。
        if items_file is not None:
            products = load_items(items_file)
            self.features = dict(zip(products['item_ids'].tolist(), products['embeddings']))

    def supervised(self, max_history: int, min_reward: float) -> SessionExamples:
        """按整体奖励筛选训练会话，返回按需展开历史的样本视图。

        :param max_history: 每个请求最多保留的最近历史商品数。
        :param min_reward: 保留会话所需的最低整体奖励，取值在 [0,1]。
        :raises ValueError: 阈值超出范围或没有符合条件的会话。
        """
        if not 0 <= min_reward <= 1:
            raise ValueError('监督奖励阈值须位于 [0,1]')
        refs = [r for r in self.references[Split.TRAIN] if r['reward'] >= min_reward]
        if not refs:
            raise ValueError('没有达到奖励阈值的训练会话')
        return SessionExamples(self, refs, max_history)

    def examples(self, split: str, max_history: int) -> SessionExamples:
        """返回指定切分的会话视图，访问样本时再按最大长度截取历史。

        :param split: 要读取的固定切分名称。
        :param max_history: 每个请求最多保留的最近历史商品数。
        """
        return SessionExamples(self, self.references[split], max_history)


def sources(catalog: Catalog, histories: Sequence[Sequence[ItemId]], max_history: int,
            contexts: Optional[Sequence[UserContext]] = None) -> Source:
    """先按商品数截断历史，再编码并在右侧补齐。

    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param histories: 一批按时间从早到晚排列的商品 ID 序列。
    :param max_history: 每个请求最多保留的最近历史商品数。
    :return: 三路用户特征，省略上下文时只返回商品历史矩阵。
    """
    history = pad_sequence([torch.tensor(catalog.encode_history(h, max_history)) for h in histories],
                           batch_first=True, padding_value=Vocabulary.pad)
    if contexts is None:
        return history
    if len(contexts) != len(histories):
        raise ValueError('用户上下文与请求数量不符')
    return collate(catalog, history, contexts)


def encode_lists(
    catalog: Catalog,
    rows: Sequence[Union[CandidateList, Preference]],
    max_history: int,
    field: str = 'target',
) -> tuple[Source, Tensor]:
    """返回用户输入和未展平的商品编码 [B,列表长度,SID 长度]。

    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param rows: 含历史的监督样本、生成候选或偏好对，须提供 field 指定的列表。
    :param max_history: 每个请求最多保留的最近历史商品数。
    :param field: 可选，要编码的列表字段，监督样本用 target，偏好对用 chosen 或 rejected。
    """
    if not rows:
        raise ValueError('候选列表批次不能为空')
    if any(('context' in r) != ('context' in rows[0]) for r in rows):
        raise ValueError('同一批次不能混用完整上下文和纯商品历史')
    contexts = [r['context'] for r in rows] if 'context' in rows[0] else None
    source = sources(catalog, [r['history'] for r in rows], max_history, contexts)
    # 监督样本读 target，偏好样本由调用方选择 chosen 或 rejected。
    records: Sequence[Mapping[str, object]] = rows
    lists = [cast(list[ItemId], row[field]) for row in records]
    codes = torch.tensor([
        [catalog.vocabulary.encode(catalog.item_to_sid[item]) for item in items]
        for items in lists
    ])
    return source, codes


def batch(
    catalog: Catalog,
    rows: Sequence[Union[CandidateList, Preference]],
    max_history: int,
    field: str = 'target',
) -> tuple[Source, Tensor, Tensor]:
    """返回用户输入、右移输入和目标 [B,T]，T 不含末尾分隔位。

    :param catalog: 商品 ID 与消歧后 SID 的映射及配套词表。
    :param rows: 含历史的监督样本、生成候选或偏好对，须提供 field 指定的列表。
    :param max_history: 每个请求最多保留的最近历史商品数。
    :param field: 可选，要编码的列表字段，监督样本用 target，偏好对用 chosen 或 rejected。
    """
    source, codes = encode_lists(catalog, rows, max_history, field)
    # 每件商品独立插入已知 BOS，前一件的最后一个码字仍保留在上下文中。
    boundary = torch.full_like(codes[:, :, :1], Vocabulary.bos)
    inputs = torch.cat((boundary, codes), dim=2).flatten(1)
    targets = torch.cat((codes, torch.full_like(boundary, Vocabulary.pad)), dim=2).flatten(1)
    return source, inputs[:, :-1], targets[:, :-1]
