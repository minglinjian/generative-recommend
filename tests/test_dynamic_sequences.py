"""完整序列复用、动态窗口、时间隔离、调试导出与固定模型评估。"""

import pytest

from common.sample_checks import check_samples
from common.json_io import read_lines, write_lines
from common.sequences import build_sample, export_samples, slice_history, load_sequence_samples
from common.samples import Split, save_samples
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


def test_tiger_windows_share_fixed_targets_and_export(tmp_path):
    catalog = Catalog([10, 20, 30, 40, 50], [[i] for i in range(5)], [5])
    catalog.save(tmp_path / 'catalog.json')
    save_sequences(tmp_path / 'users.json', {7: [10, 20, 30, 40, 50, 10]})
    prepare_tiger(tmp_path / 'data', tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json')
    short, _, manifest = load_tiger(tmp_path / 'data', max_history=2)
    long, _, same_manifest = load_tiger(tmp_path / 'data', max_history=4)
    assert manifest == same_manifest and 'max_history' not in manifest['metadata']
    assert read_lines(tmp_path / 'data/sequences.txt') == [dict(user_id=7, sequence=[10, 20, 30, 40, 50, 10])]
    assert short['test'][0] == ([40, 50], 10)
    assert long['test'][0] == ([20, 30, 40, 50], 10)
    assert long['validation'][0] == ([10, 20, 30, 40], 50)
    for split in short:
        references = read_lines(tmp_path / 'data' / f'{split}.txt')
        assert all('history' not in row for row in references)
        assert short[split].examples.references == long[split].examples.references
        assert short[split].examples.sequences is short['train'].examples.sequences
    assert export_samples(long['test'].examples, tmp_path / 'debug.txt') == 1
    assert read_lines(tmp_path / 'debug.txt')[0]['history'] == [20, 30, 40, 50]
    with pytest.raises(FileExistsError):
        export_samples(long['test'].examples, tmp_path / 'debug.txt')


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
def test_hstu_dynamic_history_and_fixed_time_boundaries(tmp_path, prepare, load):
    event_data(tmp_path / 'raw')
    prepare(tmp_path / 'raw', tmp_path / 'data')
    short, _, manifest = load(tmp_path / 'data', max_history=1)
    long, _, other = load(tmp_path / 'data', max_history=100)
    assert manifest == other and 'max_history' not in manifest['metadata']
    assert len(read_lines(tmp_path / 'data/sequences.txt')) == 1
    for split in short:
        assert short[split].examples.references == long[split].examples.references
        assert long[split].examples.sequences is long['train'].examples.sequences
        for a, b in zip(short[split].examples, long[split].examples):
            assert a['history'] == b['history'][-1:]
            assert all(e['timestamp'] < b['timestamp'] for e in b['history'])
        assert all('history' not in row for row in read_lines(tmp_path / 'data' / f'{split}.txt'))
    assert long['train'].examples[0]['history'] == []
    export_samples(long['test'].examples, tmp_path / 'debug.txt', limit=1)
    assert read_lines(tmp_path / 'debug.txt') == long['test'].examples[:1]
    if load is load_recall:
        # 同秒点击对应同一历史边界，观察结束时刻仍可作为测试目标。
        examples = long['train'].examples
        assert examples[1]['history'] == examples[2]['history']
        assert long['test'].examples[-1]['timestamp'] == 100
        assert long['validation'].examples[0]['timestamp'] == 50
    else:
        assert short['test'].rows[0]['labels'].tolist() == long['test'].rows[0]['labels'].tolist()
        assert short['test'][0]['item_ids'].numel() < long['test'][0]['item_ids'].numel()


@pytest.mark.parametrize('length', [0, -1, True, 1.5])
def test_invalid_history_lengths(length):
    with pytest.raises(ValueError, match='历史长度'):
        slice_history([10, 20], 1, length)


def test_sequence_and_target_tampering_are_rejected(tmp_path):
    event_data(tmp_path / 'raw')
    prepare_recall(tmp_path / 'raw', tmp_path / 'data')
    sequence_path = tmp_path / 'data/sequences.txt'
    original = sequence_path.read_text()
    sequence_path.write_text(original.replace('"item_id": 10', '"item_id": 20', 1))
    with pytest.raises(ValueError, match='指纹'):
        check_samples(tmp_path / 'data')
    sequence_path.write_text(original)
    log = EventLog.load(tmp_path / 'raw')
    splits = {s: click_references(log, s) for s in Split.ALL}
    row = splits[Split.TRAIN][1]
    row['history_end'] = row['position'] + 1
    with pytest.raises(ValueError, match='同秒'):
        validate_references(splits, log, retrieval=True)


def test_dataset_encodes_only_on_access(tmp_path, monkeypatch):
    import hstu.retrieval.data.dataset as module
    event_data(tmp_path / 'raw')
    prepare_recall(tmp_path / 'raw', tmp_path / 'data')
    calls = []
    original = module.encode_history

    def record(history, index, max_history):
        calls.append(len(history))
        return original(history, index, max_history)

    monkeypatch.setattr(module, 'encode_history', record)
    datasets, _, _ = module.load_data(tmp_path / 'data', max_history=2)
    assert calls == []
    datasets['test'][0]
    assert calls == [2]


def test_debug_function_uses_same_half_open_window():
    sequences = {7: [10, 20, 30, 40]}
    reference = dict(user_id=7, position=3, history_end=3, target=40)
    assert build_sample(reference, sequences, 2)['history'] == [20, 30]
    assert sequences[7] == [10, 20, 30, 40]
    assert slice_history(sequences[7], 0, 2) == []


def test_expanded_data_requires_preparation(tmp_path):
    rows = [dict(user_id=7, history=[10], target=20)]
    save_samples(tmp_path / 'data', 'sid_next_item',
                 {split: rows for split in ('train', 'validation', 'test')}, {})
    with pytest.raises(ValueError, match='重新准备'):
        load_sequence_samples(tmp_path / 'data', 'sid_next_item')


def test_ranking_encoding_is_lazy(tmp_path, monkeypatch):
    import hstu.ranking.data.dataset as module
    event_data(tmp_path / 'raw')
    prepare_rank(tmp_path / 'raw', tmp_path / 'data')
    calls = []
    original = module.encode_candidate

    def record(history, *args):
        calls.append(len(history))
        return original(history, *args)

    monkeypatch.setattr(module, 'encode_candidate', record)
    datasets, _, _ = module.load_data(tmp_path / 'data', max_history=2)
    assert calls == []
    datasets['test'][0]
    assert calls == [2]


def test_tiger_encoding_is_lazy(tmp_path, monkeypatch):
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
    pairs, catalog, _ = load_tiger(tmp_path / 'data', max_history=2)
    dataset = SequenceDataset(pairs['test'], catalog, max_history=2)
    assert calls == []
    dataset[0]
    assert calls == [2]
