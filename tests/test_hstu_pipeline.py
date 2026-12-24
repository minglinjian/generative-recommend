"""指标手算、端到端重载及外部候选排序。"""
import json
import math

import pytest
import torch

from common.samples import split_paths
from hstu.data.cli import event_paths
from common.sample_checks import check_samples
from hstu.data.events import EventLog, ItemIndex
from common.ranking.metrics import multitask_metrics
from hstu.data.synthetic import generate
from hstu.ranking.train import train
from hstu.ranking.data.prepare import prepare
from hstu.ranking.checkpoint import load_ranker
from hstu.ranking.export import rank_request
from hstu.ranking.evaluate import evaluate_checkpoint


def test_metrics_ties_censoring_and_request_ndcg():
    probabilities = [[.5, .2, .1], [.5, .3, .2], [.9, .4, .3], [.1, .5, .4]]
    labels = [[1, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0]]
    mask = [[True] * 3, [True] * 3, [True] * 3, [True, False, False]]
    result = multitask_metrics(probabilities, labels, mask, [1, 1, 2, 2], [10, 20, 10, 20], [1, 1, 1])
    assert result['click']['auc'] == .875
    assert result['click']['ndcg@10'] == 1
    assert result['favorite']['valid_count'] == 3
    assert result['favorite']['evaluated_requests'] == 0
    assert result['combined']['evaluated_requests'] == 1
    assert result['combined']['ndcg@10'] == pytest.approx(1 / math.log2(3))
    assert result['click']['positive_rate'] == .5


def test_degenerate_metrics_and_invalid_inputs():
    result = multitask_metrics([[.2] * 3], [[0] * 3], [[True, False, True]], [1], [10], [1, 1, 1])
    assert result['click']['auc'] is None
    assert result['click']['ndcg@10'] is None
    assert result['favorite']['logloss'] is None
    assert result['combined']['evaluated_requests'] == 0
    for weights in ([0, 0, 0], [-1, 1, 1], [float('nan'), 1, 1]):
        with pytest.raises(ValueError):
            multitask_metrics([[.2] * 3], [[0] * 3], [[True] * 3], [1], [10], weights)


def test_training_reload_data_binding_and_ranking(tmp_path):
    data, output = tmp_path / 'data', tmp_path / 'run'
    generate(data, n_users=4, n_items=12, days=60, candidates=3, seed=42)
    samples = tmp_path / 'samples'
    files = split_paths(samples)
    prepare(samples, **event_paths(data), max_history=8)
    summary = train(samples, output, split_files=files, epochs=2, d_model=8, nhead=2, num_layers=1, batch_size=32)
    assert (output / 'best.pt').exists()
    result = evaluate_checkpoint(output / 'best.pt', samples, split_files=files)
    assert result and 'test' not in summary
    assert evaluate_checkpoint(output / 'best.pt', samples, 'validation', split_files=files) == summary['validation']
    model, state = load_ranker(output / 'best.pt')
    index = ItemIndex(state['item_ids'])
    example = EventLog.load(**event_paths(data)).examples('test', 8)[0]
    request = {key: example[key] for key in ('timestamp', 'history', 'candidates')}
    before = rank_request(model, index, request, [1, 1, 1], batch_size=1)
    reordered = dict(request, candidates=list(reversed(request['candidates'])))
    after = rank_request(model, index, reordered, [1, 1, 1], batch_size=3)
    assert [r['item_id'] for r in before] == [r['item_id'] for r in after]
    for left, right in zip(before, after):
        assert left['score'] == pytest.approx(right['score'], abs=1e-6)
        assert all(0 < value < 1 for value in left['probabilities'].values())
    assert model.training  # 临时推理不改变调用方模式
    assert len(rank_request(model, index, dict(request, history=[]), [0, 0, 1])) == 3
    with pytest.raises(KeyError, match='99'):
        rank_request(model, index, dict(request, candidates=[99]), [1, 1, 1])
    with pytest.raises(ValueError, match='非空'):
        train(samples, output, split_files=files, epochs=1)
    path = tmp_path / 'samples/test.txt'
    lines = path.read_text().splitlines()
    item = json.loads(lines[0])
    item['request_id'] += 1
    lines[0] = json.dumps(item)
    path.write_text('\n'.join(lines) + '\n')
    with pytest.raises(ValueError, match='指纹'):
        check_samples(samples, split_files=files)
    bad = torch.load(output / 'best.pt', weights_only=True)
    bad['item_ids'] = bad['item_ids'][1:]
    torch.save(bad, tmp_path / 'bad.pt')
    with pytest.raises(ValueError):
        load_ranker(tmp_path / 'bad.pt')


def test_large_finite_metrics_do_not_trigger_floating_point_errors():
    import numpy as np
    probabilities = np.random.default_rng(42).random((640, 3))
    labels = np.tile([[1, 0, 1], [0, 1, 0]], (320, 1))
    with np.errstate(all='raise'):
        result = multitask_metrics(probabilities, labels, np.ones((640, 3), dtype=bool),
                                   [i // 4 for i in range(640)], [i % 4 for i in range(640)])
    assert math.isfinite(result['combined']['ndcg@10'])


@pytest.mark.parametrize('contents', [b'', b'broken checkpoint'])
def test_corrupt_checkpoint_has_clear_error(tmp_path, contents):
    checkpoint = tmp_path / 'broken.pt'
    checkpoint.write_bytes(contents)
    with pytest.raises(ValueError, match='checkpoint'):
        load_ranker(checkpoint)


def test_mapping_checked_once_when_loading_weights(tmp_path):
    from hstu.ranking.model import HSTURanker

    model = HSTURanker(3, 4, 8, 2, 1, 0)
    index = ItemIndex([1, 2, 3])
    state = dict(version=1, model_type='hstu_multitask', model_config=model.config,
                 model_state=model.state_dict(), item_ids=index.item_ids, item_fingerprint=index.fingerprint)
    path = tmp_path / 'model.pt'
    torch.save(state, path)
    # 单请求推理无需训练日志或评估基线。
    loaded, _ = load_ranker(path)
    results = rank_request(loaded, index, dict(timestamp=100, history=[], candidates=[1]))
    assert results[0]['item_id'] == 1
    state['item_ids'] = [10, 20, 30]
    torch.save(state, path)
    with pytest.raises(ValueError, match='指纹'):
        load_ranker(path)


@pytest.mark.parametrize('name', ['items.weight', 'actions.weight', 'head.weight', 'head.bias'])
def test_pytorch_reports_incompatible_weights(tmp_path, name):
    from hstu.ranking.model import HSTURanker

    model = HSTURanker(3, 4, 8, 2, 1, 0)
    index = ItemIndex([1, 2, 3])
    weights = model.state_dict()
    weights[name] = weights[name][:-1]
    path = tmp_path / 'bad.pt'
    torch.save(dict(version=1, model_type='hstu_multitask', model_config=model.config,
                    model_state=weights, item_ids=index.item_ids, item_fingerprint=index.fingerprint), path)
    with pytest.raises(RuntimeError, match=name):
        load_ranker(path)


def test_prepare_removes_unlabeled_training_candidates(tmp_path):
    from common.json_io import write_lines
    raw = tmp_path / 'raw'
    raw.mkdir()
    write_lines(raw / 'items.txt', [dict(item_id=10), dict(item_id=20)])
    write_lines(raw / 'meta.txt', [dict(version=1, windows=dict(click=2, favorite=3, purchase=7),
                                      train_end=50, validation_end=80, observed_until=100)])
    write_lines(raw / 'requests.txt', [dict(request_id=i, user_id=1, timestamp=t, candidates=[10, 20])
                                      for i, t in enumerate([10, 49, 60, 90])])
    # 第 49 秒曝光在训练截止前没有任何成熟目标；其事件仍可用于后续历史。
    write_lines(raw / 'feedback.txt', [dict(request_id=i, item_id=10, action=a, timestamp=t)
                                      for i, t in [(0, 11), (2, 61), (3, 91)]
                                      for a in ['click', 'favorite', 'purchase']])
    from common.json_io import read_lines
    prepare(tmp_path / 'data', **event_paths(raw), max_history=3)
    result = train(tmp_path / 'data', tmp_path / 'model', split_files=split_paths(tmp_path / 'data'),
                   epochs=1, d_model=8, num_layers=1)
    assert result['candidate_counts'] == dict(train=2, validation=2)
    assert result['training_candidate_count'] == 2
    assert all(all(row['mask']) for row in read_lines(tmp_path / 'data/train.txt'))
