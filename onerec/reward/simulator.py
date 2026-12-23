"""从训练期的成熟反馈启动模拟用户，后续仅加入策略实际展示的视频。"""
from pathlib import Path

import torch
from torch.nn.functional import normalize

from common.items.dataset import load_items
from common.json_io import read_lines
from common.samples import INPUT_CONFIG
from onerec.data.dataset import build_sample
from onerec.data.schema import SIMULATOR_FILE, Event, SessionInput, VideoFeedback
from onerec.data.synthetic import playback, video_durations

from .percentile import percentile


class Simulator:
    def __init__(self, directory: Path, seed: int, dislike_rate: float) -> None:
        meta, = read_lines(directory / INPUT_CONFIG)
        if meta['simulation_seed'] is None:
            raise ValueError('模拟曝光需要使用内置模拟会话准备的数据')
        if not 0 <= dislike_rate <= 1:
            raise ValueError('跳过后给出负反馈的概率须在 [0,1] 内')
        products = load_items(directory / 'items.txt')
        ids = products['item_ids'].tolist()
        self.features = dict(zip(ids, normalize(products['embeddings'])))
        # 视频时长要和准备数据时一致，因此复用原种子。反馈采样单独使用本轮传入的种子。
        rng = torch.Generator().manual_seed(meta['simulation_seed'])
        self.durations = dict(zip(ids, video_durations(len(ids), rng).tolist()))
        self.rng = torch.Generator().manual_seed(seed)
        self.skip = meta['windows']['skip_seconds']
        self.dislike_rate = dislike_rate
        self.windows = meta['windows']
        cutoff = meta['train_end']
        initial = read_lines(directory / SIMULATOR_FILE)
        self.profiles = {row['profile']['user_id']: row['profile'] for row in initial}
        self.past = {row['profile']['user_id']: row['events'] for row in initial}
        self.now = {u: cutoff for u in self.past}
        self.users = [user for user in self.past if self.history(user)]
        if not self.users:
            raise ValueError('训练期没有可用于模拟曝光的观看历史')

    def sample(self, user: int, limit: int) -> SessionInput:
        return build_sample(self.profiles[user], self.now[user], self.past[user], self.windows,
                            max_history=limit)

    def history(self, user: int) -> list[int]:
        return [v['item_id'] for v in self.past[user] if v['watch'] >= self.skip]

    def expose(self, user: int, items: list[int]) -> tuple[list[VideoFeedback], list[float], list[bool]]:
        """用已观看商品估计兴趣，整屏打分完成后再更新历史，避免同屏泄漏。"""
        watched = torch.stack([self.features[i] for i in self.history(user)])
        interest = normalize(0.6 * normalize(watched.mean(0), dim=0) + 0.4 * watched[-1], dim=0)
        videos: list[VideoFeedback] = []
        scores, dislikes = [], []
        for position, item in enumerate(items):
            duration = self.durations[item]
            similarity = self.features[item] @ interest
            watch, liked = playback(similarity, position, len(items), duration, self.rng)
            videos.append(dict(item_id=item, watch=watch, duration=duration, liked=liked))
            scores.append(percentile(self.past[user], duration, watch))
            # 只对未点赞的快速跳过另行抽取明确负反馈，普通跳过不等于点踩。
            dislikes.append(watch < self.skip and not liked
                            and bool(torch.rand((), generator=self.rng) < self.dislike_rate))
        # 模拟时钟独立于离线验证和测试，下一屏在本屏全部反馈成熟后才发出。
        start = self.now[user]
        self.now[user] += sum(v['watch'] for v in videos) + 1
        self.past[user].extend(Event(**v, timestamp=start, mature_at=self.now[user]) for v in videos)
        return videos, scores, dislikes
