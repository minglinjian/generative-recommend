"""生成用于验证训练流程的随机会话和逐码位曝光概率。"""
from collections import Counter
from random import Random

from semantic_ids.catalog import Catalog

from .schema import CATEGORIES, DAY, Profile, Session, VideoFeedback


def simulate_profiles(users: int, seed: int) -> list[Profile]:
    """生成静态用户属性。"""
    rng = Random(seed)
    profiles = []
    for user in range(users):
        fields = {k: rng.randint(1, n) for k, n in CATEGORIES.items()}
        days = rng.randint(1, 3 * 365)
        profiles.append(dict(user_id=user, register_timestamp=-days * DAY, **fields))
    return profiles


def simulate(
    catalog: Catalog,
    profiles: list[Profile],
    sessions: int,
    size: int,
    seed: int,
    skip_seconds: int,
) -> tuple[list[Session], list[int]]:
    """逐屏生成不重复的视频和随机反馈，最后两个时段留给验证和测试。"""
    rng = Random(seed)
    counts = Counter(sid[:i] for sid in catalog.item_to_sid.values() for i in range(len(sid) + 1))
    durations = {item: rng.randint(15, 90) for item in catalog.item_ids}
    # 每屏留足所有视频播完及反馈入库的时间。
    interval = size * max(durations.values()) + 60
    rows: list[Session] = []
    for profile in profiles:
        for step in range(sessions):
            selected = rng.sample(catalog.item_ids, size)
            remaining = counts.copy()
            old = []
            videos: list[VideoFeedback] = []
            dislikes = []
            for item in selected:
                # 均匀抽视频时，下一位概率等于该分支剩余视频数占当前前缀的比例。
                sid = catalog.item_to_sid[item]
                path = [sid[:i] for i in range(len(sid) + 1)]
                old.append([remaining[b] / remaining[a] for a, b in zip(path, path[1:])])
                remaining.subtract(path)

                duration = durations[item]
                watch = rng.randint(0, duration)
                # 只对未跳过的观看随机点赞，快速跳过时可能点踩。
                liked = watch >= skip_seconds and rng.random() < 0.2
                dislikes.append(watch < skip_seconds and rng.random() < 0.3)
                videos.append(dict(item_id=item, duration=duration, watch=watch, liked=liked))
            start = interval * step
            rows.append(dict(user_id=profile['user_id'], session_id=len(rows), timestamp=start,
                             mature_at=start + interval - 1, catalog=catalog.fingerprint, videos=videos, old=old, dislikes=dislikes))
    return rows, [interval * step for step in range(sessions - 2, sessions + 1)]
