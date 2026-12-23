"""曝光日志、延迟监督及可读合成数据的业务边界。"""
import json

import pytest

from common.samples import split_paths
from hstu.data.cli import event_paths
from hstu.data.events import EventLog, ItemIndex
from common.json_io import write_lines
from hstu.inputs import collate_examples
from hstu.data.synthetic import generate


def write_fixture(path):
    path.mkdir(exist_ok=True)
    write_lines(path / 'items.txt', [{'item_id': 10}, {'item_id': 90}])
    write_lines(path / 'meta.txt', [dict(version=1, windows=dict(click=2, favorite=10, purchase=20),
                                       train_end=50, validation_end=80, observed_until=110)])
    write_lines(path / 'requests.txt', [dict(request_id=i, user_id=7, timestamp=t, candidates=[10, 90])
                                      for i, t in enumerate([1, 35, 49, 55, 85])])
    write_lines(path / 'feedback.txt', [
        dict(request_id=0, item_id=10, action='click', timestamp=2),
        dict(request_id=0, item_id=10, action='purchase', timestamp=40),
        dict(request_id=1, item_id=90, action='purchase', timestamp=36),
        dict(request_id=1, item_id=10, action='favorite', timestamp=45),
    ])
    return path


def test_temporal_labels_and_observation_boundaries(tmp_path):
    log = EventLog.load(**event_paths(write_fixture(tmp_path)))
    rows = log.examples('train', 20)
    assert len(rows) == 3
    assert rows[0]['labels'] == [[1, 0, 0], [0, 0, 0]]  # 窗口外购买不是正例
    assert rows[1]['mask'] == [[True, True, False]] * 2
    assert rows[1]['labels'][1][2] == 0  # 已出现但未成熟的正例也隐藏
    assert rows[1]['labels'][0][1] == 1  # 窗口右端包含
    assert all(e['timestamp'] < 35 for e in rows[1]['history'])
    assert any(e['action'] == 'purchase' for e in rows[2]['history'])
    assert len(log.examples('validation', 20)) == 1
    assert len(log.examples('test', 20)) == 1


def test_future_feedback_cannot_change_training_features(tmp_path):
    write_fixture(tmp_path)
    before = EventLog.load(**event_paths(tmp_path)).examples('train', 20)
    with (tmp_path / 'feedback.txt').open('a') as stream:
        stream.write(json.dumps(dict(request_id=2, item_id=90, action='purchase', timestamp=75)) + '\n')
    after = EventLog.load(**event_paths(tmp_path)).examples('train', 20)
    assert before == after


def test_empty_history_sparse_ids_and_padding(tmp_path):
    log = EventLog.load(**event_paths(write_fixture(tmp_path)))
    assert log.index.encode(10) == 1
    assert log.index.encode(90) == 2
    assert log.index.fingerprint == ItemIndex([90, 10]).fingerprint
    from hstu.ranking.data.prepare import prepare
    from hstu.ranking.data.dataset import load_data
    prepare(tmp_path / 'prepared', **event_paths(tmp_path), max_history=3)
    dataset = load_data(tmp_path / 'prepared', split_files=split_paths(tmp_path / 'prepared'))[0]['train']
    batch = collate_examples([dataset[0], dataset[2]])
    assert batch['lengths'].tolist() == [2, 4]  # 起始 token + 候选；三条历史 + 候选
    assert batch['item_ids'][0].tolist() == [0, 1, 0, 0]
    assert batch['actions'][0, 0].item() != 0  # 起始 token 不属于 padding
    with pytest.raises(KeyError, match='99'):
        log.index.encode(99)


@pytest.mark.parametrize('change', ['unknown', 'early', 'duplicate', 'nan', 'boundary'])
def test_invalid_logs_are_rejected(tmp_path, change):
    write_fixture(tmp_path)
    filename = 'feedback.txt'
    if change == 'unknown':
        row = dict(request_id=0, item_id=100, action='click', timestamp=2)
    elif change == 'early':
        row = dict(request_id=0, item_id=90, action='click', timestamp=0)
    elif change == 'duplicate':
        row = dict(request_id=0, item_id=10, action='click', timestamp=3)
    elif change == 'nan':
        row = dict(request_id=0, item_id=90, action='click', timestamp=float('nan'))
    else:
        filename = 'requests.txt'
        row = dict(request_id=6, user_id=7, timestamp=110, candidates=[10])
    with (tmp_path / filename).open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    with pytest.raises(ValueError):
        EventLog.load(**event_paths(tmp_path))


def test_synthetic_reproducible_and_delayed(tmp_path):
    paths = [tmp_path / 'a', tmp_path / 'b']
    for path in paths:
        generate(path, n_users=3, n_items=12, days=60, candidates=3, seed=9)
    for filename in ['items.txt', 'requests.txt', 'feedback.txt', 'meta.txt']:
        assert (paths[0] / filename).read_bytes() == (paths[1] / filename).read_bytes()
    log = EventLog.load(**event_paths(paths[0]))
    assert all(log.examples(split, 10) for split in ('train', 'validation', 'test'))
    assert {event['action'] for event in log.feedback} == {'click', 'favorite', 'purchase'}
    requests = {r['request_id']: r for r in log.requests}
    assert any(f['timestamp'] - requests[f['request_id']]['timestamp'] > 86400 for f in log.feedback)
    with pytest.raises(ValueError, match='非空'):
        generate(paths[0])


def test_same_second_exposure_precedes_feedback_without_leaking():
    log = EventLog(dict(
        items=[dict(item_id=10)],
        requests=[dict(request_id=i, user_id=7, timestamp=t, candidates=[10])
                  for i, t in enumerate([10, 20])],
        feedback=[dict(request_id=0, item_id=10, action=action, timestamp=10)
                  for action in ['purchase', 'click', 'favorite']],
        meta=[dict(version=1, windows=dict(click=2, favorite=3, purchase=7),
                   train_end=50, validation_end=80, observed_until=100)]))
    examples = log.examples('train', 10)
    assert examples[0]['history'] == []
    assert [event['action'] for event in examples[1]['history']] == ['exposure', 'click', 'favorite', 'purchase']
