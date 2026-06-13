"""训练、偏好重放、模拟曝光和在线请求共用的特征协议。"""
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import TypedDict

from common.validation import integer
from onerec.data.schema import Event, Profile, UserContext

HISTORY, PROFILE, FULL = 'history', 'profile', 'full'
MODES = (HISTORY, PROFILE, FULL)
USERS_FILE = 'users.txt'
SHORT_LIMIT = 20
LONG_LIMIT = 100
DAY = 86400
# 类别从 1 开始，0 留给未知值。分桶边界分别使用天、有效观看次数和秒。
CATEGORIES = dict(age_group=6, gender=2, city_level=5, device_type=3)
REGISTRATION = (1, 7, 30, 90, 365, 1095)
ACTIVITY = (1, 5, 10, 20, 50, 100)
SECONDS = (1, 3, 5, 10, 20, 30, 60, 120, 300, 900, 3600, DAY, 7 * DAY)
COMPLETION = (0.1, 0.25, 0.5, 0.75, 0.95, 1.)
PROFILE_GROUPS = (('age_group', 'gender'), ('city_level', 'device_type'),
                  ('register_days', 'activity_level'))
PROFILE_SIZES = {**CATEGORIES, 'register_days': len(REGISTRATION) + 1, 'activity_level': len(ACTIVITY) + 1}
BEHAVIOR_SIZES = dict(duration=len(SECONDS) + 1, watch=len(SECONDS) + 1,
                      completion=len(COMPLETION) + 1, liked=2, skipped=2, elapsed=len(SECONDS) + 1)


class FeatureConfig(TypedDict):
    short_limit: int
    long_limit: int
    skip_seconds: int


def validate_profile(profile: Mapping[str, int], timestamp: int) -> None:
    integer(profile.get('user_id'), '用户 ID')
    for field, size in CATEGORIES.items():
        if integer(profile.get(field, 0), field, 0) > size:
            raise ValueError(f'{field} 超出画像类别范围')
    if 'register_timestamp' in profile and integer(profile['register_timestamp'], '注册时间') > timestamp:
        raise ValueError('注册时间不能晚于请求时间')


def split_context(profile: Profile, timestamp: int, events: Sequence[Event],
                  config: FeatureConfig) -> UserContext:
    """传入截至请求时已成熟的历史。先按曝光划界，再从早期记录里选长期行为。"""
    validate_profile(profile, events[0]['timestamp'] if events else timestamp)
    previous = 0
    for event in events:
        if not previous <= event['timestamp'] < event['mature_at'] <= timestamp:
            raise ValueError('历史必须按时间排序且反馈在请求前成熟')
        previous = event['timestamp']
    boundary = max(0, len(events) - config['short_limit'])
    skip = config['skip_seconds']
    older = [e for e in events[:boundary] if e['watch'] >= skip or e['liked']]
    activity = sum(e['watch'] >= skip for e in events)
    fields = {key: profile.get(key, 0) for key in CATEGORIES}
    fields['activity_level'] = 1 + bisect_right(ACTIVITY, activity)
    fields['register_days'] = 0
    if 'register_timestamp' in profile:
        days = (timestamp - profile['register_timestamp']) // DAY
        fields['register_days'] = 1 + bisect_right(REGISTRATION, days)
    return dict(user_id=profile['user_id'], timestamp=timestamp, profile=fields,
                short=list(events[boundary:]), long=older[-config['long_limit']:], skip_seconds=skip)


def behavior_fields(event: Event, context: UserContext) -> list[int]:
    duration, watch = event['duration'], event['watch']
    values = dict(duration=bisect_right(SECONDS, duration), watch=bisect_right(SECONDS, watch),
                  completion=bisect_right(COMPLETION, watch / duration), liked=int(event['liked']),
                  skipped=int(watch < context['skip_seconds']),
                  elapsed=bisect_right(SECONDS, context['timestamp'] - event['timestamp']))
    return [1 + values[key] for key in BEHAVIOR_SIZES]
