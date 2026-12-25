"""蒸馏数学、因果隔离及独立 Student 完整流程。"""
import copy
import json
import subprocess
import sys
import pytest
import torch
from hstu.data.cli import event_paths
from common.json_io import read_lines, write_lines
from common.ranking import ACTIONS
from common.samples import Split, split_paths
from distillation.epoch import train_epoch
from mtgr.data.prepare import prepare
from mtgr.model import MTGRRanker
from tests.test_mtgr import first_request, prepared
from mtgr.data.dataset import load_data, collate_windows, MODEL_INPUTS
from mtgr.features import fit_features
from mtgr.train import train as train_teacher
from din.model import DINRanker
from din.checkpoint import load_ranker
from din.train import train as train_baseline
from distillation.train import train
from distillation.losses import logit_loss, feature_loss, relation_loss


def test_losses_and_teacher_gradient():
    teacher = torch.tensor([[1., 0., -1.], [-1., 2., 0.], [.5, .5, .5]], requires_grad=True)
    student = teacher.detach().clone().requires_grad_()
    ids = torch.tensor([1, 1, 2])
    assert abs(logit_loss(student, teacher, 2.).item()) < 1e-6
    relation, skipped = relation_loss(student, teacher, ids)
    assert abs(relation.item()) < 1e-6 and skipped == 1
    loss = logit_loss(-student, teacher) + feature_loss(student, teacher) + relation
    loss.backward()
    assert teacher.grad is None and student.grad is not None
    for metric in ('mse', 'cosine'):
        assert abs(feature_loss(student, teacher, metric).item()) < 1e-6
    with pytest.raises(ValueError):
        logit_loss(student, teacher, 0)


def test_relation_grouping_and_permutation():
    s, t = torch.randn(5, 3), torch.randn(5, 3)
    ids = torch.tensor([1, 1, 2, 2, 2])
    actual, _ = relation_loss(s, t, ids)
    a, _ = relation_loss(s[:2], t[:2], ids[:2])
    b, _ = relation_loss(s[2:], t[2:], ids[2:])
    torch.testing.assert_close(actual, (a+b)/2)
    order = torch.tensor([4, 0, 2, 1, 3])
    torch.testing.assert_close(actual, relation_loss(s[order], t[order], ids[order])[0])


@pytest.mark.parametrize('candidates,weight,steps', [(1, 1., 0), (3, 0., 0), (3, 1., 1)])
def test_relation_without_mature_labels(prepared, tmp_path, candidates, weight, steps):
    """训练截止前一秒曝光，所有反馈窗口都未结束，只有多候选请求可提供排序信号。"""
    source = tmp_path / 'source'
    requests = read_lines(source / 'requests.txt')
    requests.append(dict(user_id=7, request_id=len(requests), timestamp=299,
                         candidates=[10, 20, 30][:candidates]))
    path = tmp_path / 'requests.txt'
    write_lines(path, requests)
    directory = tmp_path / 'late'
    files = event_paths(source)
    files['requests'] = path
    prepare(directory, **files, window_seconds=10)
    datasets, index, _ = load_data(directory, split_files=split_paths(directory))
    training = datasets[Split.TRAIN]
    position = next(i for i, window in enumerate(training.windows) if window['tokens'][-1]['timestamps'] == 299)
    batch = collate_windows([training[position]])
    assert not batch['mask'].any()
    features = fit_features(training)
    student = DINRanker(len(index.item_ids), features)
    teacher = MTGRRanker(len(index.item_ids), features).eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=.001)
    before = copy.deepcopy(student.state_dict())
    config = dict(method='relation', temperature=1., feature_metric='mse', weight=weight)
    result = train_epoch(student, [batch], optimizer, teacher, None, config)
    assert result['steps'] == steps and result['skipped_batches'] == 1 - steps
    assert result['singleton_requests'] == int(candidates == 1)
    if not steps:
        assert not optimizer.state
        for name, value in student.state_dict().items():
            assert torch.equal(value, before[name])


def test_din_causality_and_empty_history(prepared):
    datasets, index, _ = load_data(prepared, split_files=split_paths(prepared))
    model = DINRanker(len(index.item_ids), fit_features(datasets['train']), dropout=0).eval()
    row = datasets['train'][0]
    batch = collate_windows([row])
    inputs = {k:batch[k] for k in MODEL_INPUTS}
    expected = model(**inputs)
    assert torch.isfinite(expected).all()
    changed = copy.deepcopy(inputs)
    # 第一个请求发生于 10；窗口内较晚行为不得影响它。
    future = (changed['timestamps'] >= 10) & changed['groups'].eq(3)
    changed['numerics'][future] += 100
    early = inputs['groups'].eq(4) & inputs['timestamps'].eq(10)
    torch.testing.assert_close(model(**changed)[early], expected[early])
    order = torch.arange(row['groups'].numel()-1, -1, -1)
    shuffled = {k:v[:, order] for k,v in inputs.items()}
    torch.testing.assert_close(model(**shuffled), expected[:, order])


@pytest.mark.parametrize('method,metric', [('none','mse'), ('logit','mse'), ('feature','mse'),
                                           ('feature','cosine'), ('relation','mse')])
def test_training_and_independent_reload(prepared, tmp_path, method, metric):
    output = tmp_path / 'student'
    if method == 'none':
        result = train_baseline(prepared, output, split_files=split_paths(prepared), epochs=1, d_model=4)
    else:
        teacher_dir = tmp_path / 'teacher'
        train_teacher(prepared, teacher_dir, split_files=split_paths(prepared),
                      epochs=1, d_model=8, nhead=2, num_layers=1)
        checkpoint = teacher_dir / 'best.pt'
        before = checkpoint.read_bytes()
        result = train(prepared, output, split_files=split_paths(prepared),
                       teacher_checkpoint=checkpoint,
                       method=method, feature_metric=metric, epochs=1, d_model=4)
        assert checkpoint.read_bytes() == before
        checkpoint.unlink()
    model, state = load_ranker(output / 'best.pt')
    assert result['best_epoch'] == 1 and state['model_type'] == 'din'
    datasets, _, _ = load_data(prepared, split_files=split_paths(prepared))
    inputs = {k:v for k,v in collate_windows([datasets['test'][0]]).items() if k in MODEL_INPUTS}
    model.eval()
    assert torch.isfinite(model(**inputs)).all()

    if method == 'none':
        history, = read_lines(output / 'history.jsonl')
        assert len(history['training_loss']) == len(history['valid_counts']) == len(ACTIONS)
        assert state['training_config']['teacher_checkpoint'] is None
        evaluated = subprocess.run([sys.executable, '-m', 'din.evaluate', '--checkpoint',
                                    str(output / 'best.pt'), '--test-file', str(prepared / 'test.txt')],
                                   check=True, capture_output=True, text=True)
        assert json.loads(evaluated.stdout)['loss'] > 0 and 'test' not in result
        request = first_request(prepared, Split.TEST)
        request_path = tmp_path / 'request.txt'
        request_path.write_text(json.dumps(request)+'\n')
        exported = subprocess.run([sys.executable, '-m', 'din.export', '--checkpoint',
                                  str(output / 'best.pt'), '--request', str(request_path)],
                                 check=True, capture_output=True, text=True)
        assert len(json.loads(exported.stdout)) == len(request['candidates'])


def test_teacher_input_contract(prepared, tmp_path):
    """同形状的商品索引或不同的窗口不能直接交给历史教师。"""
    teacher = tmp_path / 'teacher'
    train_teacher(prepared, teacher, split_files=split_paths(prepared),
                  epochs=1, d_model=8, nhead=2, num_layers=1)
    config, = read_lines(prepared / 'config.txt')
    changes = dict(item_ids=[i + 100 for i in config['item_ids']], max_history=config['max_history'] + 1,
                   window_seconds=config['window_seconds'] + 1, feature_version=config['feature_version'] + 1,
                   feature_state=dict(config['feature_state'], means=[0.] * len(config['feature_state']['means'])),
                   item_fingerprint='错误指纹')
    for field, value in changes.items():
        directory = tmp_path / field
        directory.mkdir()
        write_lines(directory / 'config.txt', [{**config, field: value}])
        with pytest.raises(ValueError, match=field):
            train(directory, tmp_path / 'student', split_files=split_paths(prepared),
                  teacher_checkpoint=teacher / 'best.pt', method='logit', epochs=1)
    assert not (tmp_path / 'student').exists()
