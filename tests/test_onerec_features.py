"""按真实请求边界验证画像、行为编码、候选重放和特征分支。"""
import pytest
import torch

from onerec.data.dataset import build_sample, collate_user_features, encode_lists
from onerec.features.batching import batch, preference_batch
from onerec.data.schema import PROFILE_GROUPS
from onerec.modules.generation import Generator
from onerec.v1.model import OneRecV1
from onerec.reward.model import RewardModel
from onerec.v2.model import OneRecV2
from onerec.training.policy import sample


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

    source, codes = encode_lists(catalog, rows)
    pairs = [dict(history=r['history'], context=r['context'], chosen=r['target'],
                  rejected=r['target'][::-1]) for r in rows]
    chosen, rejected = preference_batch(catalog, pairs)
    for side, expected in [(chosen, codes), (rejected, codes.flip(1))]:
        features, inputs, targets = side
        torch.testing.assert_close(features.short, source.short)
        width = codes.size(-1)
        torch.testing.assert_close(inputs[:, 1:width + 1], expected[:, 0])
        torch.testing.assert_close(targets[:, -width:], expected[:, 1])


def test_reward_averages_item_scores(request_data):
    """每个位置先独立映射到奖励区间，再按列表取均值。"""
    torch.manual_seed(7)
    catalog, windows, profile, events = request_data
    model = RewardModel(catalog.vocabulary.size, len(catalog.sizes), 2, windows).eval()
    row = build_sample(profile, 240, events, windows)
    source, codes = encode_lists(catalog, [dict(**row, target=[20, 40])])
    states = []
    model.sequence.register_forward_hook(lambda module, inputs, result: states.append(result[0]))
    actual = model(source, codes)
    first, second = states[0].unbind(dim=1)
    expected = (model.head(first) + model.head(second)) / 2
    torch.testing.assert_close(actual, expected.squeeze(-1))


@pytest.mark.parametrize('family', [OneRecV1, OneRecV2])
def test_context_mask_gradients_and_replay(request_data, family):
    torch.manual_seed(7)
    catalog, windows, profile, events = request_data
    config = dict(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                  session_size=2, windows=windows, user_ids=[81])
    model = family(**config).eval()
    reward = RewardModel(**config).eval()
    requests = [build_sample(dict(profile, user_id=99), 40, events[:1], windows),
                build_sample(profile, 240, events, windows)]
    histories = [r['history'] for r in requests]
    contexts = [r['context'] for r in requests]
    rows = [dict(**r, target=[20, 40]) for r in requests]
    inputs = batch(catalog, rows)
    _, mask = model.encode(inputs[0])
    assert (~mask).sum(1).tolist() == [len(PROFILE_GROUPS) + 1, len(PROFILE_GROUPS) + 4]
    # 第一条没有长期记录，单独处理和混合补齐后的结果必须相同。
    scores = model.log_probability(*inputs)
    torch.testing.assert_close(scores[:1], model.log_probability(*batch(catalog, rows[:1])))
    values = reward(*encode_lists(catalog, rows))
    torch.testing.assert_close(values[:1], reward(*encode_lists(catalog, rows[:1])))
    (scores.sum() + values.sum()).backward()
    for encoder in (model.user_encoder, reward.user_encoder):
        for parameter in (encoder.profile.fields['age_group'].weight, encoder.profile.identity.weight,
                          encoder.short.item.weight, encoder.long.item.weight, encoder.long.gate.weight):
            assert parameter.grad.abs().sum() > 0
        assert encoder.profile.identity.weight.grad[0].abs().sum() == 0

    generator = Generator(model, catalog)
    choices = generator.recommend(histories, contexts=contexts)
    replay = [dict(row, target=group[0]['items']) for row, group in zip(rows, choices)]
    actual = model.log_probability(*batch(catalog, replay))
    torch.testing.assert_close(actual, torch.tensor([g[0]['score'] for g in choices]))
    if family is OneRecV2:
        exposure = sample(generator, contexts)
        torch.testing.assert_close(exposure.probabilities(model), exposure.old)


@pytest.mark.parametrize('channel', ['profile', 'short', 'long'])
def test_feature_change_affects_only_its_branch(request_data, channel):
    catalog, windows, profile, events = request_data
    model = OneRecV1(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                     session_size=2, windows=windows).eval()

    def features(context):
        source = collate_user_features(catalog, [context])
        tokens, _ = model.context(source)
        return tokens.split([len(PROFILE_GROUPS), source.short.size(1), source.long.size(1)], dim=1)

    original = build_sample(profile, 240, events, windows)['context']
    changed = build_sample(profile, 240, events, windows)['context']
    if channel == 'profile':
        changed['profile']['age_group'] = 3
    else:
        # 只改变一次点赞，保持行为窗口、曝光顺序及动态画像不变。
        first = changed[channel][0]
        changed[channel][0] = dict(first, liked=not first['liked'])
    for name, before, after in zip(('profile', 'short', 'long'), features(original), features(changed)):
        assert torch.equal(before, after) == (name != channel)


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
    source, _, _ = batch(catalog, [first])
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
