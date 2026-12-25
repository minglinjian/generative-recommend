"""MTGR 数学、跨层隔离、时点特征及完整 CLI 流程回归。"""
import copy
import json
import math
import subprocess
import sys

import pytest
import torch

from hstu.data.cli import event_paths
from common.sample_checks import check_samples
from common.samples import Split, split_paths
from common.json_io import read_lines, write_lines
from common.ranking import ACTIONS
from hstu.data.checks import validate_supervision
from common.ranking.losses import masked_loss
from mtgr.backbone import GroupLayerNorm, MTGRBlock
from mtgr.data.dataset import MODEL_INPUTS, collate_windows, load_data
from mtgr.data.prepare import prepare, validate_request_features
from mtgr.data.synthetic import generate
from mtgr.metrics import evaluate_model
from mtgr.checkpoint import load_ranker
from mtgr.inference import rank_request, request_dataset
from mtgr.features import fit_features
from mtgr.masking import attention_mask
from mtgr.model import MTGRRanker
from mtgr.train import train
from mtgr.schema import TokenGroup


def test_daily_requests_and_delayed_feedback(tmp_path):
    """同日两次请求共用窗口，反馈只能来自已曝光的商品。"""
    meta = generate(tmp_path, n_users=1, n_items=8, days=20)
    requests = read_lines(tmp_path / 'requests.txt')
    assert len(requests) == 40
    for first, second in zip(requests[::2], requests[1::2]):
        assert first['timestamp'] // 86400 == second['timestamp'] // 86400
        assert first['timestamp'] < second['timestamp']
    feedback = read_lines(tmp_path / 'feedback.txt')
    for event in feedback:
        request = requests[event['request_id']]
        assert event['item_id'] in request['candidates']
        assert 0 < event['timestamp'] - request['timestamp'] <= meta['windows'][event['action']]
        assert event['timestamp'] <= meta['observed_until']
    assert any(e['request_id'] % 2 == 0 and e['timestamp'] < requests[e['request_id'] + 1]['timestamp']
               for e in feedback)


@pytest.fixture
def prepared(tmp_path):
    """两个请求共享窗口；反馈延迟、重复曝光、空历史及跨切分均真实存在。"""
    source = tmp_path / 'source'
    source.mkdir()
    items = [dict(item_id=10, category=2, price=10.), dict(item_id=20, category=5, price=20.),
             dict(item_id=30, category=9, price=30.)]
    requests, feedback = [], []
    for user in (7, 9):
        for timestamp in (10, 20, 120, 220, 320, 420, 520):
            rid = len(requests)
            requests.append(dict(user_id=user, request_id=rid, timestamp=timestamp, candidates=[10, 20, 30]))
            for action, delay in [('click', 1), ('favorite', 2), ('purchase', 3)]:
                feedback.append(dict(request_id=rid, item_id=10 if user == 7 else 20,
                                     action=action, timestamp=timestamp + delay))
    meta = dict(version=1, windows=dict(click=2, favorite=4, purchase=8),
                train_end=300, validation_end=400, observed_until=525)
    for name, rows in [('items', items), ('requests', requests), ('feedback', feedback), ('meta', [meta])]:
        write_lines(source / f'{name}.txt', rows)
    directory = tmp_path / 'data'
    prepare(directory, **event_paths(source), window_seconds=100, max_history=4)
    return directory


def first_request(prepared, split):
    # 独立从原始日志构造推理请求，验证单请求与离线窗口一致。
    from hstu.data.events import EventLog
    from mtgr.data.prepare import target_features
    source = prepared.parent / 'source'
    log = EventLog.load(**event_paths(source))
    row = log.references(split)[0]
    history = log.histories[row['user_id']][:row['history_end']]
    prices = {r['item_id']: r['price'] for r in read_lines(source / 'items.txt')}
    start = row['timestamp'] // 100 * 100
    return dict(row, history=history, window_start=start,
                profile=[math.log1p(sum(e['timestamp'] < start and e['action'] == a for e in history))
                         for a in ACTIONS],
                features=[target_features(history, item, row['timestamp'], prices[item])
                          for item in row['candidates']])


def test_reject_hidden_feedback_before_training(prepared):
    tokens = read_lines(prepared / 'test.txt')[-1]['tokens']
    targets = [t for t in tokens if t['groups'] == TokenGroup.TARGET]
    request = dict(candidates=[t['external_items'] for t in targets],
                   mask=[t['mask'] for t in targets], labels=[t['labels'] for t in targets])
    purchase = ACTIONS.index('purchase')
    assert not request['mask'][1][purchase]
    request['labels'][1][purchase] = 1
    with pytest.raises(ValueError, match='未成熟'):
        validate_supervision(request)


def model_batch(prepared):
    datasets, index, _ = load_data(prepared, split_files=split_paths(prepared))
    model = MTGRRanker(len(index.item_ids), fit_features(datasets['train']), max_history=4,
                       d_model=8, nhead=2, num_layers=3, dropout=0)
    return model.eval(), collate_windows([datasets['train'][0], datasets['train'][1]])


def test_dynamic_mask_explicit_matrix():
    groups = torch.tensor([[1, 2, 3, 3, 3, 4, 4, 0]])
    times = torch.tensor([[0, 0, 10, 20, 20, 15, 30, 0]])
    expected = torch.tensor([
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(attention_mask(groups, times)[0], expected)


def test_group_norm_separate_affine_parameters():
    norm = GroupLayerNorm(2)
    with torch.no_grad():
        for i, layer in enumerate(norm.norms, 1):
            layer.weight.fill_(i)
            layer.bias.fill_(i / 10)
    x = torch.tensor([[[1., 3.]] * 5])
    result = norm(x, torch.tensor([[1, 2, 3, 4, 0]]))
    for i in range(1, 5):
        expected = torch.tensor([-1., 1.]) / math.sqrt(1 + 1e-6) * i + i / 10
        torch.testing.assert_close(result[0, i - 1], expected)
    assert result[0, 4].eq(0).all()


def test_block_scalar_formula_gates_before_output_normalization():
    layer = MTGRBlock(2, 1, 0, attention_scale=1)
    with torch.no_grad():
        layer.uvqk.weight.copy_(torch.eye(2).repeat(4, 1))
        layer.uvqk.bias.zero_()
        layer.output.weight.copy_(torch.eye(2))
        layer.output.bias.zero_()
    x = torch.tensor([[[1., 3.]]])
    normalized = torch.tensor([-1., 1.]) / math.sqrt(1 + 1e-6)
    projected = normalized.sigmoid() * normalized
    score = projected.square().sum()
    gated = projected.square() * (score * score.sigmoid())
    expected = x[0, 0] + (gated - gated.mean()) / torch.sqrt(gated.var(unbiased=False) + 1e-6)
    result = layer(x, torch.tensor([[4]]), torch.ones(1, 1, 1, dtype=torch.bool))
    torch.testing.assert_close(result[0, 0], expected)


def test_multilayer_future_and_candidate_isolation(prepared):
    torch.manual_seed(11)
    model, batch = model_batch(prepared)
    inputs = {key: batch[key].clone() for key in MODEL_INPUTS}
    inputs['numerics'].requires_grad_()
    logits = model(**inputs)
    targets = torch.where(batch['groups'][0] == TokenGroup.TARGET)[0]
    first = targets[0]
    logits[0, first].sum().backward()
    # 候选不能经静态/实时中间节点间接影响其他候选；未来反馈也不能影响早期目标。
    forbidden = ((batch['groups'][0] == TokenGroup.TARGET) | (batch['timestamps'][0] >= batch['timestamps'][0, first]))
    forbidden[first] = False
    assert inputs['numerics'].grad[0, forbidden].eq(0).all()
    changed = {key: value.detach().clone() for key, value in inputs.items()}
    changed['numerics'][0, forbidden] += 1000
    torch.testing.assert_close(logits[0, first], model(**changed)[0, first])
    # 候选重排不改变分数（无位置偏置）；原请求身份仍由数据侧保存。
    permutation = torch.arange(batch['groups'].shape[1])
    permutation[targets] = targets.flip(0)
    permuted = {key: value.detach()[:, permutation] for key, value in inputs.items()}
    torch.testing.assert_close(model(**permuted), logits.detach()[:, permutation])


def test_padding_and_batch_independence(prepared):
    model, batch = model_batch(prepared)
    inputs = {key: batch[key] for key in MODEL_INPUTS}
    result = model(**inputs)
    torch.testing.assert_close(result[:1], model(**{key: value[:1] for key, value in inputs.items()}))
    padded = {key: torch.cat([value, torch.zeros_like(value[:, :3])], dim=1) for key, value in inputs.items()}
    actual = model(**padded)
    torch.testing.assert_close(actual[:, :result.shape[1]], result)
    assert actual[:, result.shape[1]:].eq(0).all()


def test_time_features_grouping_and_mature_labels(prepared):
    datasets, _, manifest = load_data(prepared, split_files=split_paths(prepared))
    first = datasets['train'].windows[0]['tokens']
    targets = [t for t in first if t['groups'] == TokenGroup.TARGET]
    assert len({t['request_ids'] for t in targets}) == 2
    assert [t['numerics'][0] for t in first if t['groups'] == TokenGroup.PROFILE] == [0., 0., 0.]
    assert targets[0]['numerics'][2:4] == [0., 0.]
    assert targets[3]['numerics'][2:4] == pytest.approx([math.log(2), math.log(2)])
    row = datasets['train'][0]
    assert row['groups'].eq(TokenGroup.TARGET).sum() == 6
    assert row['groups'].eq(3).sum() > 0
    assert not row['mask'][row['groups'] != TokenGroup.TARGET].any()
    # 测试尾部购买虽已发生，但窗口未成熟，仍必须排除正例。
    tail = datasets['test'][-1]
    assert not tail['mask'][tail['groups'] == TokenGroup.TARGET, 2].any()
    assert manifest['max_history'] == 4
    prepare(prepared.parent / 'short', **event_paths(prepared.parent / 'source'), window_seconds=100, max_history=1)
    short, _, _ = load_data(prepared.parent / 'short', split_files=split_paths(prepared.parent / 'short'))
    assert short['train'][1]['groups'].eq(2).sum() == 1
    assert datasets['train'][1]['groups'].eq(2).sum() == 4
    limited, _, _ = load_data(prepared, split_files=split_paths(prepared), max_tokens=4)
    with pytest.raises(ValueError, match='max_tokens'):
        limited['train'][0]


def test_training_only_features_and_unknown_category(prepared):
    datasets, index, _ = load_data(prepared, split_files=split_paths(prepared))
    state = fit_features(datasets['train'])
    untouched = copy.deepcopy(state)
    datasets['validation'].windows[0]['tokens'][-1]['numerics'][0] = 1e6
    assert fit_features(datasets['train']) == untouched
    model = MTGRRanker(len(index.item_ids), state, d_model=8, nhead=2, num_layers=1, dropout=0)
    batch = collate_windows([datasets['train'][0]])
    batch['categories'].fill_(9999)
    assert torch.isfinite(model(**{key: batch[key] for key in MODEL_INPUTS})).all()


def test_masked_task_gradients():
    logits = torch.randn(4, 3, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [0, 0, 0], [1, 0, 1], [0, 0, 1]], dtype=torch.bool)
    masked_loss(logits, torch.zeros_like(logits), mask).backward()
    assert logits.grad[~mask].eq(0).all()
    assert logits.grad[mask].ne(0).all()


def test_training_reload_evaluation_export_cli(prepared, tmp_path, monkeypatch):
    output = tmp_path / 'model'

    def forbidden(*args, **kwargs):
        raise AssertionError('训练期间不得重新聚合用户窗口')

    with monkeypatch.context() as patch:
        patch.setattr('mtgr.data.windows.WindowBuilder.build', forbidden)
        result = train(prepared, output, split_files=split_paths(prepared), epochs=2, batch_size=2,
                       d_model=8, nhead=2, num_layers=2, dropout=0)
    model, state = load_ranker(output / 'best.pt')
    datasets, _, _ = load_data(prepared, split_files=split_paths(prepared))
    testing = evaluate_model(model, datasets['test'], state['baseline'], batch_size=1)
    assert 'test' not in result
    assert testing['model']['request_count'] == 4
    assert 1 <= result['best_epoch'] <= 2
    request = first_request(prepared, Split.TEST)
    request_file = tmp_path / 'request.txt'
    write_lines(request_file, [request])
    scores = rank_request(model, state, request)
    # 推理不重新计算训练样本指纹，也不依赖评估基线。
    inference_state = dict(model_config=state['model_config'], input_config=state['input_config'])
    assert rank_request(model, inference_state, request) == scores
    assert {row['item_id'] for row in scores} == {10, 20, 30}
    assert all(0 <= row['score'] <= 1 for row in scores)
    export = subprocess.run([sys.executable, '-m', 'mtgr.export', '--checkpoint', str(output / 'best.pt'),
                             '--request', str(request_file)], capture_output=True, text=True, check=True)
    assert json.loads(export.stdout) == scores
    evaluation = subprocess.run([sys.executable, '-m', 'mtgr.evaluate', '--checkpoint', str(output / 'best.pt'),
                                 '--test-file', str(prepared / 'test.txt')], capture_output=True, text=True, check=True)
    assert json.loads(evaluation.stdout)['loss'] == pytest.approx(testing['loss'], abs=1e-6)
    with pytest.raises(ValueError, match='非空'):
        train(prepared, output, split_files=split_paths(prepared), epochs=1, d_model=8, nhead=2)
    oversized = copy.deepcopy(request)
    oversized['features'][0][0] = 1e40
    with pytest.raises(ValueError, match='float32'):
        validate_request_features(oversized)
    mismatched = copy.deepcopy(state)
    mismatched['input_config']['item_ids'][-1] += 1
    torch.save(mismatched, tmp_path / 'mismatched.pt')
    with pytest.raises(ValueError, match='商品'):
        load_ranker(tmp_path / 'mismatched.pt')
    state['model_type'] = 'hstu_multitask'
    torch.save(state, tmp_path / 'wrong.pt')
    with pytest.raises(ValueError, match='类型'):
        load_ranker(tmp_path / 'wrong.pt')


def test_synthetic_pipeline_and_fingerprint(tmp_path):
    source, data = tmp_path / 'raw', tmp_path / 'prepared'
    generate(source, n_users=2, n_items=8, days=40)
    prepare(data, **event_paths(source))
    datasets, _, _ = load_data(data, split_files=split_paths(data))
    assert any(len({t['request_ids'] for t in w['tokens'] if t['groups'] == TokenGroup.TARGET}) > 1
               for w in datasets['train'].windows)
    assert fit_features(datasets['train'])['categories']
    rows = read_lines(data / 'train.txt')
    rows[0]['tokens'][-1]['numerics'][0] += .1
    (data / 'train.txt').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    with pytest.raises(ValueError, match='指纹'):
        check_samples(data, split_files=split_paths(data))


def test_aggregated_and_single_request_scores_match(prepared):
    """未来事件和其他候选即使被整个删除，也不改变保留目标的多层结果。"""
    torch.manual_seed(19)
    model, batch = model_batch(prepared)
    inputs = {key: batch[key][:1] for key in MODEL_INPUTS}
    original = model(**inputs)
    target = torch.where(inputs['groups'][0] == TokenGroup.TARGET)[0][0]
    when = inputs['timestamps'][0, target]
    keep = ((inputs['groups'][0] == 1) | (inputs['groups'][0] == 2)
            | ((inputs['groups'][0] == 3) & (inputs['timestamps'][0] < when)))
    keep[target] = True
    reduced = model(**{key: value[:, keep] for key, value in inputs.items()})
    torch.testing.assert_close(reduced[0, -1], original[0, target], atol=1e-6, rtol=1e-5)
    datasets, _, manifest = load_data(prepared, split_files=split_paths(prepared))
    request = first_request(prepared, Split.TRAIN)
    state = dict(input_config=manifest, model_config=model.config)
    single = collate_windows([request_dataset(request, state)[0]])
    actual = model(**{key: single[key] for key in MODEL_INPUTS})[single['groups'] == TokenGroup.TARGET]
    first_targets = torch.where(inputs['groups'][0] == TokenGroup.TARGET)[0][:len(request['candidates'])]
    torch.testing.assert_close(actual, original[0, first_targets], atol=1e-6, rtol=1e-5)
