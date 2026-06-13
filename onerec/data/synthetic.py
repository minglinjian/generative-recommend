"""从连续向量模拟短视频曝光和反馈，不使用量化结果生成标签。"""
import torch
from torch.nn.functional import normalize

from common.schema import ItemTensors

from onerec.features.schema import CATEGORIES, DAY

from .schema import Profile, Session, VideoFeedback


def simulate_profiles(users: int, seed: int) -> list[Profile]:
    """先生成用户属性，再由模拟器为同组用户分配一部分共同兴趣。"""
    rng = torch.Generator().manual_seed(seed)
    profiles = []
    for user in range(users):
        fields = {k: int(torch.randint(1, n + 1, (), generator=rng)) for k, n in CATEGORIES.items()}
        days = int(torch.randint(1, 3 * 365, (), generator=rng))
        profiles.append(dict(user_id=user, register_timestamp=-days * DAY, **fields))
    return profiles


def video_durations(count: int, rng: torch.Generator) -> torch.Tensor:
    """同一种子和商品行序下，准备与后续曝光使用相同片长。"""
    return torch.randint(15, 91, (count,), generator=rng)


def playback(similarity: torch.Tensor, position: int, size: int, duration: int,
             rng: torch.Generator) -> tuple[int, bool]:
    """兴趣、列表位置和随机扰动共同决定播放比例与点赞。"""
    noise = torch.randn((), generator=rng)
    fraction = (0.32 + 0.65 * similarity - 0.16 * position / size + 0.24 * noise).clamp(0, 1)
    watch = round(float(fraction) * duration)
    liked = watch > 0 and bool(torch.rand((), generator=rng) < fraction ** 2)
    return watch, liked


def simulate(
    items: ItemTensors,
    profiles: list[Profile],
    sessions: int,
    size: int,
    seed: int,
) -> tuple[list[Session], list[int]]:
    """根据用户长期兴趣与近期观看模拟曝光、播放和点赞。

    :param items: 商品 ID 与逐行对应的连续向量，不包含量化标签。
    :param profiles: 按用户编号排列的模拟画像。
    :param sessions: 每个模拟用户的会话数。
    :param size: 每次请求展示的商品数量。
    :param seed: 控制随机初始化或抽样顺序的种子。
    :return: 原始会话列表及三个切分截止时间，最后两个时段分别留给验证和测试。
    """
    rng = torch.Generator().manual_seed(seed)
    vectors = normalize(items['embeddings'])
    ids = items['item_ids']
    count = len(ids)
    durations = video_durations(count, rng)
    # 每个时段只发一次请求，留足整组视频播放及反馈入库时间。
    interval = size * int(durations.max()) + 60
    rows: list[Session] = []
    # 同年龄段共享一部分随机兴趣方向，仍保留每个用户独立的主兴趣。
    centers = vectors[torch.randint(count, (CATEGORIES['age_group'],), generator=rng)]
    for user, profile in enumerate(profiles):
        personal = vectors[torch.randint(count, (), generator=rng)]
        long_term = normalize(0.7 * personal + 0.3 * centers[profile['age_group'] - 1], dim=0)
        recent = long_term
        for step in range(sessions):
            interest = normalize(0.6 * long_term + 0.4 * recent, dim=0)
            similarity = vectors @ interest
            # 先按兴趣采样，再混入均匀探索，保证低反馈会话也有机会曝光。
            weights = 0.8 * (5 * similarity).softmax(0) + 0.2 / count
            selected = torch.multinomial(weights, size, generator=rng)
            videos: list[VideoFeedback] = []
            for position, index in enumerate(selected):
                duration = int(durations[index])
                watch, liked = playback(similarity[index], position, size, duration, rng)
                videos.append(dict(item_id=int(ids[index]), duration=duration, watch=watch, liked=liked))
                if watch >= duration / 2:
                    recent = vectors[index]
            start = interval * step
            rows.append(dict(user_id=user, session_id=len(rows), timestamp=start,
                             mature_at=start + interval - 1, videos=videos))
    # 最后两个全局时段分别留给验证与测试。
    return rows, [interval * step for step in range(sessions - 2, sessions + 1)]
