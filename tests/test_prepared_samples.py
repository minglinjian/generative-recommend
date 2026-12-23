"""固定样本落盘、任务隔离与训练阶段的数据边界。"""

import pytest
import torch

from hstu.data.cli import event_paths
from common.sample_checks import check_samples
from common.samples import Split, load_samples, split_paths
from hstu.data.events import EventLog
from common.json_io import read_lines, write_lines
from common.items.prepare import prepare_items
from common.items.dataset import load_prepared_items
from hstu.ranking.data.prepare import prepare as prepare_rank
from hstu.retrieval.data.prepare import prepare as prepare_recall
from hstu.retrieval.data.dataset import load_data as load_recall
from hstu.ranking.train import train as train_rank
from hstu.retrieval.train import train as train_recall
from hstu.data.synthetic import generate


def test_quantization_txt_roundtrip_and_three_way_split(tmp_path):
    prepare_items(tmp_path/'a', n_items=100, input_dim=8)
    prepare_items(tmp_path/'b', n_items=100, input_dim=8)
    parts, manifest = load_prepared_items(tmp_path/'a', split_files=split_paths(tmp_path/'a'))
    assert {s: len(rows['item_ids']) for s, rows in parts.items()} == dict(train=80, validation=10, test=10)
    ids = [i for part in parts.values() for i in part['item_ids'].tolist()]
    assert sorted(ids) == list(range(100))
    source = {r['item_id']: r['embedding'] for r in read_lines(tmp_path/'a/items.txt')}
    for split, part in parts.items():
        assert (tmp_path/'a'/f'{split}.txt').read_bytes() == (tmp_path/'b'/f'{split}.txt').read_bytes()
        raw = torch.tensor([source[i] for i in part['item_ids'].tolist()])
        expected = (raw - torch.tensor(manifest['mean'])) / torch.tensor(manifest['std'])
        torch.testing.assert_close(part['embeddings'], expected)
    with pytest.raises(ValueError, match='非空'):
        prepare_items(tmp_path/'a', n_items=100)
    with pytest.raises(ValueError, match='任务'):
        load_samples(tmp_path/'a', 'hstu_ranking', split_files=split_paths(tmp_path/'a'))
    (tmp_path/'a/test.txt').write_text('{}\n')
    with pytest.raises(ValueError, match='指纹'):
        check_samples(tmp_path/'a', split_files=split_paths(tmp_path/'a'))


def test_loading_uses_supplied_data_without_rechecking_fingerprints(tmp_path):
    prepare_items(tmp_path / 'data', n_items=40, input_dim=8)
    rows = read_lines(tmp_path / 'data' / f'{Split.TEST}.txt')
    rows[0]['embedding'][0] += .25
    replacement = tmp_path / 'replacement.txt'
    write_lines(replacement, rows)
    files = {Split.TEST: replacement}

    parts, _ = load_prepared_items(tmp_path / 'data', split_files=files)
    assert set(parts) == {Split.TEST}
    torch.testing.assert_close(parts[Split.TEST]['embeddings'][0], torch.tensor(rows[0]['embedding']))
    with pytest.raises(ValueError, match='指纹'):
        check_samples(tmp_path / 'data', split_files={**split_paths(tmp_path / 'data'), **files})


def test_duplicate_items_are_rejected_before_splitting(tmp_path):
    source = tmp_path / 'items.txt'
    write_lines(source, [dict(item_id=i, embedding=[1., 2.]) for i in [*range(10), 0]])
    with pytest.raises(ValueError, match='交叉'):
        prepare_items(tmp_path / 'bad', source=source)


def test_recall_strict_click_boundary_and_same_second(tmp_path):
    raw = tmp_path/'raw'
    raw.mkdir()
    write_lines(raw/'items.txt', [dict(item_id=10), dict(item_id=20)])
    write_lines(raw/'meta.txt', [dict(version=1, train_end=50, validation_end=80, observed_until=100,
                                    windows=dict(click=2, favorite=3, purchase=4))])
    write_lines(raw/'requests.txt', [dict(request_id=i, user_id=1, timestamp=t, candidates=[10, 20])
                                    for i, t in enumerate([10, 49, 79])])
    write_lines(raw/'feedback.txt', [dict(request_id=i, item_id=item, action='click', timestamp=t)
                                    for i, item, t in [(0, 10, 11), (0, 20, 11), (1, 10, 50), (2, 20, 80)]])
    prepare_recall(tmp_path/'samples', **event_paths(raw), max_history=3)
    splits, _ = load_samples(tmp_path/'samples', 'hstu_retrieval', split_files=split_paths(tmp_path/'samples'))
    assert [r['timestamp'] for r in splits['train']] == [11, 11]
    assert splits['validation'][0]['timestamp'] == 50
    assert splits['test'][0]['timestamp'] == 80
    encoded, _, _ = load_recall(tmp_path/'samples', split_files=split_paths(tmp_path/'samples'))
    splits = {s: ds.examples for s, ds in encoded.items()}
    assert splits['train'][0]['timestamps'] == splits['train'][1]['timestamps']
    for rows in splits.values():
        for row in rows:
            assert len(row['timestamps']) <= 3
            assert all(e < row['timestamp'] for e in row['timestamps'])
    assert encoded['train'][0]['target'] == 0
    assert encoded['train'][1]['target'] == 1


def test_hstu_training_requires_only_prepared_files(tmp_path, monkeypatch):
    generate(tmp_path/'raw', n_users=4, n_items=12, days=60, candidates=3)
    prepare_rank(tmp_path/'rank', **event_paths(tmp_path/'raw'), max_history=8)
    prepare_recall(tmp_path/'recall', **event_paths(tmp_path/'raw'), max_history=8)

    def forbidden(*args, **kwargs):
        raise AssertionError('训练阶段不得读取原始日志或重新切分')

    monkeypatch.setattr(EventLog, 'load', forbidden)
    monkeypatch.setattr(EventLog, 'examples', forbidden)
    for trainer, name in [(train_rank, 'rank'), (train_recall, 'recall')]:
        summary = trainer(tmp_path/name, tmp_path/(name+'-run'), split_files=split_paths(tmp_path/name),
                          epochs=1, d_model=8, num_layers=1)
        assert summary['best_epoch'] == 1
        state = torch.load(tmp_path/(name+'-run')/'best.pt', weights_only=True)
        assert state['model_config']['max_history'] == state['training_config']['max_history'] == 8
        assert 'data_manifest' not in state


def test_ranking_prepared_labels_match_candidates():
    from hstu.data.checks import validate_supervision
    request = dict(request_id=1, timestamp=100, history=[], candidates=[1, 2], labels=[[1, 0, 0]], mask=[[True]*3])
    with pytest.raises(ValueError, match='数量'):
        validate_supervision(request)


def test_rqvae_rejects_too_few_prepared_training_items(tmp_path):
    from rqvae.train import train
    prepare_items(tmp_path/'data', n_items=50)
    with pytest.raises(ValueError, match='64'):
        train(tmp_path/'data', tmp_path/'run', split_files=split_paths(tmp_path/'data'), epochs=1)
    assert not (tmp_path/'run').exists()
