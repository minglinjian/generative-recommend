"""OneRec 请求样本。"""
import pytest

from onerec.data.dataset import build_sample
from semantic_ids.catalog import Catalog


@pytest.fixture
def request_data():
    catalog = Catalog([10, 20, 30, 40, 50], [[0], [0], [1], [1], [2]], [3])
    windows = dict(short_limit=2, long_limit=2, skip_seconds=3)
    events = [dict(item_id=item, duration=30, watch=watch, liked=liked,
                   timestamp=i * 40, mature_at=i * 40 + 35)
              for i, (item, watch, liked) in enumerate([
                  (10, 25, True), (20, 1, False), (30, 15, False),
                  (40, 2, True), (10, 1, False), (50, 20, False)])]
    profile = dict(user_id=81, age_group=2, gender=1, device_type=2, register_timestamp=0)
    return catalog, windows, profile, events


@pytest.fixture
def history_requests(request_data):
    """用已成熟的有效观看生成不同长度的历史。"""
    _, windows, profile, events = request_data
    watched = [dict(event, watch=15) for event in events[:4]]
    return [build_sample(profile, n * 40, watched[:n], windows) for n in range(1, 5)]
