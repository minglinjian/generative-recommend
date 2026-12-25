"""读取固定历史曝光，按原顺序恢复请求、反馈和历史策略概率。"""
from pathlib import Path
from typing import Optional

from common.json_io import read_lines
from common.validation import integer
from semantic_ids.catalog import Catalog
from .dataset import build_sample
from .schema import FeatureConfig, LoggedExposure, VideoFeedback
from .sessions import validate_video


def validate_policy(videos: list[VideoFeedback], dislikes: list[bool], old: list[list[float]],
                    size: int, width: int) -> None:
    """检查历史策略记录与实际展示顺序的维度及取值。"""
    if not all(isinstance(x, list) and len(x) == size for x in (videos, dislikes, old)):
        raise ValueError('视频、点踩和历史概率必须与每屏长度一致')
    if any(type(d) is not bool for d in dislikes):
        raise ValueError('点踩必须为布尔值')
    for codes in old:
        if (not isinstance(codes, list) or len(codes) != width
                or any(type(p) not in (float, int) or not 0 < p <= 1 for p in codes)):
            raise ValueError('每个视频须提供各码位的历史概率，取值在 (0, 1] 内')


def load_exposures(path: Path, catalog: Catalog, size: Optional[int] = None,
                   windows: Optional[FeatureConfig] = None) -> list[LoggedExposure]:
    rows = read_lines(path)
    if not rows:
        raise ValueError('历史曝光不能为空')
    result: list[LoggedExposure] = []
    width = len(catalog.sizes)
    for index, row in enumerate(rows, 1):
        try:
            if size is None:
                size = integer(len(row['videos']), '每屏长度', 1)
            for key in FeatureConfig.__annotations__:
                integer(row['windows'][key], key, 1)
            if windows is None:
                windows = row['windows']
            if not isinstance(row['profile'], dict) or not isinstance(row['events'], list):
                raise ValueError('用户画像须为对象，历史事件须为数组')
            if row['catalog'] != catalog.fingerprint or row['windows'] != windows:
                raise ValueError('曝光目录或行为窗口不一致')
            videos, dislikes, old = row['videos'], row['dislikes'], row['old']
            validate_policy(videos, dislikes, old, size, width)
            for video in [*row['events'], *videos]:
                if integer(video['item_id'], '商品编号') not in catalog.item_to_sid:
                    raise ValueError('曝光商品不在目录中')
                validate_video(video)
            for event in row['events']:
                integer(event['timestamp'], '历史曝光时间', 0)
                integer(event['mature_at'], '历史反馈成熟时间', 1)
            if len({v['item_id'] for v in videos}) != size:
                raise ValueError('同屏视频不能重复')
            request = build_sample(row['profile'], integer(row['timestamp'], '请求时间', 0),
                                   row['events'], windows)
            result.append(LoggedExposure(**request, events=row['events'], videos=videos,
                                         target=[v['item_id'] for v in videos], dislikes=dislikes, old=old))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path} 第 {index} 行历史曝光字段无效：{exc}') from exc
    return result
