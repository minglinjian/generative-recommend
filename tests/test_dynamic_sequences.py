"""离线样本、历史上限、时间隔离与按需张量编码。"""

import pytest

from hstu.data.cli import event_paths
from common.sample_checks import check_samples
from common.json_io import read_lines, write_lines
from common.sequences import build_sample, slice_history
from common.samples import Split, split_paths
from hstu.data.checks import validate_references
from hstu.data.events import EventLog
from hstu.retrieval.data.prepare import click_references
from hstu.ranking.data.prepare import prepare as prepare_rank
from hstu.retrieval.data.prepare import prepare as prepare_recall
from hstu.ranking.data.dataset import load_data as load_rank
from hstu.retrieval.data.dataset import load_data as load_recall
from semantic_ids.catalog import Catalog
from tiger.data.sequences import save_sequences
from tiger.data.prepare import prepare as prepare_tiger
from tiger.data.dataset import load_data as load_tiger


def test_tiger_windows_are_encoded_during_preparation(tmp_path):
    catalog = Catalog([10, 20, 30, 40, 50], [[i] for i in range(5)], [5])
    catalog.save(tmp_path / 'catalog.json')
    save_sequences(tmp_path / 'users.json', {7: [10, 20, 30, 40, 50, 10]})
    for limit in (2, 4):
        data = tmp_path / str(limit)
        prepare_tiger(data, tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json', max_history=limit)
        samples, _, config = load_tiger(data, split_files=split_paths(data), catalog_file=data / 'catalog.json')
        assert config['max_history'] == limit
        assert samples[Split.TEST][0]['source'] == list(catalog.encode_history([10, 20, 30, 40, 50], limit))
        assert samples[Split.TEST][0]['target'] == 10
        assert samples[Split.VALIDATION][0]['target'] == 50


def event_data(path):
    path.mkdir()
    write_lines(path / 'items.txt', [dict(item_id=10), dict(item_id=20)])
    write_lines(path / 'meta.txt', [dict(version=1, windows=dict(click=2, favorite=3, purchase=7),
                                       train_end=50, validation_end=80, observed_until=100)])
    write_lines(path / 'requests.txt', [dict(request_id=i, user_id=7, timestamp=t, candidates=[10, 20])
                                      for i, t in enumerate([0, 10, 49, 79, 85])])
    write_lines(path / 'feedback.txt', [dict(request_id=i, item_id=item, action=action, timestamp=t)
                                      for i, item, action, t in [(0, 10, 'click', 0),
                                          (1, 10, 'click', 11), (1, 20, 'click', 11),
                                          (1, 10, 'purchase', 18), (2, 20, 'click', 50),
                                          (3, 10, 'click', 80), (3, 20, 'click', 100)]])


@pytest.mark.parametrize('prepare,load', [(prepare_rank, load_rank), (prepare_recall, load_recall)])
def test_hstu_prepared_history_and_fixed_time_boundaries(tmp_path, prepare, load):
    event_data(tmp_path / 'raw')
    prepare(tmp_path / 'data', **event_paths(tmp_path / 'raw'), max_history=4)
    datasets, _, config = load(tmp_path / 'data', split_files=split_paths(tmp_path / 'data'))
    assert config['max_history'] == 4
    for split in Split.ALL:
        rows = read_lines(tmp_path / 'data' / f'{split}.txt')
        assert len(datasets[split]) == len(rows)
        for row, sample in zip(rows, datasets[split]):
            assert 'history' not in row
            for field in ('item_ids', 'actions', 'timestamps'):
                assert sample[field].tolist() == row[field]
            if load is load_recall:
                assert len(row['timestamps']) <= 4
                assert all(t < row['timestamp'] for t, item in zip(row['timestamps'], row['item_ids']) if item)
            else:
                assert len(row['timestamps']) <= 5
                assert all(t < row['timestamps'][-1] for t, item in
                           zip(row['timestamps'][:-1], row['item_ids']) if item)
    if load is load_recall:
        examples = datasets[Split.TRAIN].examples
        assert examples[0]['item_ids'] == [0]
        assert examples[1]['item_ids'] == examples[2]['item_ids']
        assert datasets[Split.TEST].examples[-1]['timestamp'] == 100
        assert datasets[Split.VALIDATION].examples[0]['timestamp'] == 50
    else:
        rows = datasets[Split.TRAIN].rows
        assert rows[0]['item_ids'][:-1] == rows[1]['item_ids'][:-1] == [0]
        assert [r['item_id'] for r in rows[:2]] == [10, 20]
        assert rows[0]['request_id'] == rows[1]['request_id']


@pytest.mark.parametrize('length', [0, -1, True, 1.5])
def test_invalid_history_lengths(length):
    with pytest.raises(ValueError, match='历史长度'):
        slice_history([10, 20], 1, length)


def test_history_and_target_tampering_are_rejected(tmp_path):
    event_data(tmp_path / 'raw')
    prepare_recall(tmp_path / 'data', **event_paths(tmp_path / 'raw'), max_history=2)
    sequence_path = tmp_path / 'data/test.txt'
    original = sequence_path.read_text()
    rows = read_lines(sequence_path)
    rows[0]['target'] = 1 - rows[0]['target']
    sequence_path.unlink()
    write_lines(sequence_path, rows)
    with pytest.raises(ValueError, match='指纹'):
        check_samples(tmp_path / 'data', split_files=split_paths(tmp_path / 'data'))
    sequence_path.write_text(original)
    log = EventLog.load(**event_paths(tmp_path / 'raw'))
    splits = {s: click_references(log, s) for s in Split.ALL}
    row = splits[Split.TRAIN][1]
    row['history_end'] = row['position'] + 1
    with pytest.raises(ValueError, match='同秒'):
        validate_references(splits, log, retrieval=True)


def test_debug_function_uses_same_half_open_window():
    sequences = {7: [10, 20, 30, 40]}
    reference = dict(user_id=7, position=3, history_end=3, target=40)
    assert build_sample(reference, sequences, 2)['history'] == [20, 30]
    assert sequences[7] == [10, 20, 30, 40]
    assert slice_history(sequences[7], 0, 2) == []


def test_tiger_dataset_does_not_reencode(tmp_path, monkeypatch):
    from tiger.data.dataset import SequenceDataset
    Catalog([10, 20], [[0], [1]], [2]).save(tmp_path / 'catalog.json')
    save_sequences(tmp_path / 'users.json', {7: [10, 20, 10, 20, 10]})
    prepare_tiger(tmp_path / 'data', tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json')
    calls = []
    original = Catalog.encode_history

    def record(self, history, max_history):
        calls.append(len(history))
        return original(self, history, max_history)

    monkeypatch.setattr(Catalog, 'encode_history', record)
    data = tmp_path / 'data'
    pairs, catalog, _ = load_tiger(data, split_files=split_paths(data), catalog_file=data / 'catalog.json')
    dataset = SequenceDataset(pairs['test'])
    assert calls == []
    dataset[0]
    assert calls == []
