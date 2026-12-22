"""按真实请求边界验证画像、行为编码、候选重放和消融开关。"""
import pytest
import torch

from onerec.data.dataset import build_sample, collate_user_features, encode_lists
from onerec.features.batching import batch, preference_batch
from onerec.data.schema import FULL, HISTORY, PROFILE, PROFILE_GROUPS
from onerec.modules.generation import Generator
from onerec.v1.model import OneRecV1
from onerec.v1.reward.model import RewardModel
from onerec.v2.model import OneRecV2
from onerec.v2.alignment.policy import sample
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


def test_exposure_boundary_and_dynamic_profile(request_data):
    _, windows, profile, events = request_data
    ctx = build_sample(profile, events[-1]['mature_at'], events, windows)['context']
    assert ctx['short'] == events[-2:]  # 跳过也参与短期建模
    assert ctx['long'] == events[2:4]  # 保留短观看但点赞的早期行为，按有效行为截断
    assert ctx['profile']['city_level'] == 0
    early = build_sample(profile, 40, events[:1], windows)['context']
    assert not early['long']
    later = build_sample(profile, 86400, events, windows)['context']
    assert early['profile']['register_days'] < later['profile']['register_days']
    with pytest.raises(ValueError, match='成熟'):
        build_sample(profile, events[-1]['mature_at'] - 1, events, windows)
    with pytest.raises(ValueError, match='注册'):
        build_sample(dict(profile, register_timestamp=300), 240, events, windows)
    with pytest.raises(ValueError, match='类别'):
        build_sample(dict(profile, age_group=100), 240, events, windows)


def test_reward_and_preference_batch_order(request_data):
    """不同历史长度的请求混合组批后，奖励和两侧列表仍逐行对应。"""
    catalog, windows, profile, events = request_data
    rows = []
    for end, target, reward in [(1, [20, 40], 0.8), (6, [30, 50], 0.3)]:
        sample = build_sample(profile, end * 40, events[:end], windows)
        rows.append(dict(**sample, target=target, reward=reward))

    source, codes = encode_lists(catalog, rows, 20)
    pairs = [dict(history=r['history'], context=r['context'], chosen=r['target'],
                  rejected=r['target'][::-1]) for r in rows]
    chosen, rejected = preference_batch(catalog, pairs, 20)
    for side, expected in [(chosen, codes), (rejected, codes.flip(1))]:
        features, inputs, targets = side
        torch.testing.assert_close(features.history, source.history)
        width = codes.size(-1)
        torch.testing.assert_close(inputs[:, 1:width + 1], expected[:, 0])
        torch.testing.assert_close(targets[:, -width:], expected[:, 1])


@pytest.mark.parametrize('family', [OneRecV1, OneRecV2])
def test_context_mask_gradients_and_replay(request_data, family):
    torch.manual_seed(7)
    catalog, windows, profile, events = request_data
    config = dict(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                  session_size=2, windows=windows, feature_mode=FULL, user_ids=[81])
    model = family(**config).eval()
    reward = RewardModel(**config).eval()
    requests = [build_sample(dict(profile, user_id=99), 40, events[:1], windows),
                build_sample(profile, 240, events, windows)]
    histories = [r['history'] for r in requests]
    contexts = [r['context'] for r in requests]
    rows = [dict(**r, target=[20, 40]) for r in requests]
    inputs = batch(catalog, rows, 20)
    _, mask = model.encode(inputs[0])
    assert (~mask).sum(1).tolist() == [len(PROFILE_GROUPS) + 1, len(PROFILE_GROUPS) + 4]
    # 第一条没有长期记录，单独处理和混合补齐后的结果必须相同。
    scores = model.log_probability(*inputs)
    torch.testing.assert_close(scores[:1], model.log_probability(*batch(catalog, rows[:1], 20)))
    values = reward(*encode_lists(catalog, rows, 20))
    torch.testing.assert_close(values[:1], reward(*encode_lists(catalog, rows[:1], 20)))
    (scores.sum() + values.sum()).backward()
    for encoder in (model.user_encoder, reward.user_encoder):
        for parameter in (encoder.profile.fields['age_group'].weight, encoder.profile.identity.weight,
                          encoder.short.item.weight, encoder.long.item.weight, encoder.long.gate.weight):
            assert parameter.grad.abs().sum() > 0
        assert encoder.profile.identity.weight.grad[0].abs().sum() == 0

    generator = Generator(model, catalog)
    choices = generator.recommend(histories, contexts=contexts)
    replay = [dict(row, target=group[0]['items']) for row, group in zip(rows, choices)]
    actual = model.log_probability(*batch(catalog, replay, 20))
    torch.testing.assert_close(actual, torch.tensor([g[0]['score'] for g in choices]))
    if family is OneRecV2:
        exposure = sample(generator, histories, contexts)
        torch.testing.assert_close(exposure.probabilities(model), exposure.old)


@pytest.mark.parametrize('mode', [HISTORY, PROFILE, FULL])
def test_feature_modes_do_not_mix_channels(request_data, mode):
    catalog, windows, profile, events = request_data
    model = OneRecV1(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                   session_size=2, windows=windows, feature_mode=mode).eval()
    original = build_sample(profile, 240, events, windows)
    changed_profile = build_sample(dict(profile, age_group=3), 240, events, windows)
    changed_action = build_sample(profile, 240, [*events[:-1], dict(events[-1], liked=True)], windows)

    def features(request):
        source = collate_user_features(catalog, [request['history']], 20, [request['context']])
        return model.context(source)[0]

    # 三次使用相同批大小和行位置，避免不同矩阵内核的舍入差异。
    initial = features(original)
    assert torch.equal(initial, features(changed_profile)) == (mode == HISTORY)
    assert torch.equal(initial, features(changed_action)) == (mode != FULL)


def test_imported_profile_and_future_exclusion(tmp_path, request_data):
    from common.json_io import read_lines, write_lines
    from common.samples import Split
    from onerec.data.dataset import load_sessions
    from onerec.features.batching import reward_batch
    from onerec.data.prepare import prepare
    from onerec.data.schema import USERS_FILE

    catalog, windows, profile, events = request_data
    catalog.save(tmp_path / 'catalog.json')
    write_lines(tmp_path / 'items.txt', [dict(item_id=i, embedding=[i / 50, 1.]) for i in catalog.item_ids])
    rows = []
    for i, event in enumerate(events):
        video = event.copy()
        rows.append(dict(user_id=profile['user_id'], session_id=i, timestamp=video.pop('timestamp'),
                         mature_at=video.pop('mature_at'), videos=[video]))
    write_lines(tmp_path / 'events.txt', rows)
    write_lines(tmp_path / 'profiles.txt', [profile])
    directory = tmp_path / 'data'
    prepare(directory, tmp_path / 'catalog.json', tmp_path / 'items.txt', source=tmp_path / 'events.txt',
            profiles=tmp_path / 'profiles.txt', session_size=1, min_reward=0, cutoffs=[160, 200, 240], **windows)
    train_file = directory / 'requests_train.txt'
    examples = load_sessions(train_file)
    first = examples[0]
    assert first['history'] == [events[0]['item_id']]
    assert first['target'] == [events[1]['item_id']]
    assert first['context']['short'] == events[:1]
    _, _, rewards = reward_batch(read_lines(directory / 'reward_train.txt'))
    torch.testing.assert_close(rewards, torch.tensor([r['reward'] for r in examples]))
    # 画像缺失城市等级，注册不足一天，请求前有一次有效观看。
    assert first['context']['profile'] == dict(
        age_group=2, gender=1, city_level=0, device_type=2, register_days=1, activity_level=2,
    )
    source, _, _ = batch(catalog, [first], 1)
    assert source.profile.tolist() == [[2, 1, 0, 2, 1, 2]]
    # 同一请求离线带标签、线上只给历史，两侧输入必须一致。
    request = build_sample(profile, first['timestamp'], events[:first['history_end']], windows, max_history=1)
    assert request == dict(history=first['history'], context=first['context'])
    assert read_lines(directory / f'{Split.TRAIN}.txt')[0]['profile'] == source.profile[0].tolist()
    assert read_lines(directory / 'request.txt')[0]['events'] == events[:-1]
    # 训练无需回查用户或会话日志。
    (directory / USERS_FILE).unlink()
    (directory / 'sessions.txt').unlink()
    assert load_sessions(train_file)[0] == first
