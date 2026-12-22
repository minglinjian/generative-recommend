"""按指定切分读取预编码样本及配套商品词表。"""
from typing import Optional

from common.samples import load_inputs
from common.schema import FilePath, JsonRow, SplitFiles
from hstu.data.events import ItemIndex


def load_examples(
    directory: FilePath, split_files: Optional[SplitFiles],
) -> tuple[dict[str, list[JsonRow]], ItemIndex, JsonRow]:
    splits, config = load_inputs(directory, split_files)
    return splits, ItemIndex(config['item_ids']), config
