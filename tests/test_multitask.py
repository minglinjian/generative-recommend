"""算法性质与三种任务组合的完整流程验证。"""
import pytest
import torch
from common.samples import split_paths
from multitask.data.prepare import prepare
from multitask.data.dataset import load_data
from multitask.train import train
from multitask.export import export
from multitask.methods import METHODS, create_method
from multitask.methods.base import shared_gradients
from multitask.methods.mgda import minimum_norm_weights
from multitask.methods.pcgrad import project_conflicts
from multitask.model import MultiTaskModel
from multitask.losses import task_losses

from common.sample_checks import check_samples

def test_mgda_analytic_solutions():
    for gradients, expected in [([[1., 0.], [0., 2.]], [.8, .2]),
                                 ([[1., 0.], [-1., 0.]], [.5, .5]),
                                 ([[0., 0.], [2., 1.]], [1., 0.])]:
        gradients = torch.tensor(gradients)
        weights, gap = minimum_norm_weights(gradients)
        assert torch.allclose(weights, torch.tensor(expected), atol=1e-5)
        assert gap < 1e-7
        assert (gradients @ (weights @ gradients) >= -1e-6).all()
    weights, gap = minimum_norm_weights(torch.zeros(3, 4))
    assert torch.isfinite(weights).all() and gap == 0


def test_pcgrad_conflicts_and_zero_gradient():
    gradients = torch.tensor([[1., 0.], [-1., 1.], [0., 0.]])
    projected = project_conflicts(gradients, torch.Generator().manual_seed(3))
    assert torch.allclose(projected[0], torch.tensor([.5, .5]))
    assert torch.allclose(projected[1], torch.tensor([0., 1.]))
    assert torch.equal(projected[2], gradients[2])


def test_dwa_epoch_history():
    strategy = create_method('dwa', ['binary'] * 2)
    for previous in ([4., 4.], [2., 4.]):
        losses = torch.tensor([1., 2.], requires_grad=True)
        assert torch.equal(strategy.backward(losses, [], None), torch.ones(2))
        strategy.end_epoch(torch.tensor(previous))
    losses = torch.tensor([1., 2.], requires_grad=True)
    weights = strategy.backward(losses, [], None)
    assert weights[1] > weights[0]
    assert weights.sum() == pytest.approx(2.)


def test_uwl_mixed_coefficients_and_gradient():
    strategy = create_method('uwl', ['binary', 'regression'])
    losses = torch.tensor([2., 4.], requires_grad=True)
    weights = strategy.backward(losses, [], None)
    assert torch.equal(weights, torch.tensor([1., .5]))
    assert torch.equal(losses.grad, weights)
    assert torch.all(strategy.log_variance > 0)


@pytest.mark.parametrize('method', ['gradnorm', 'pcgrad', 'mgda'])
def test_shared_and_head_gradient_semantics(method):
    torch.manual_seed(9)
    model = MultiTaskModel(4, 2, 3)
    losses = task_losses(model(torch.randn(6, 4)), torch.randn(6, 2), ['regression'] * 2)
    parameters = list(model.shared.parameters())
    gradients = shared_gradients(losses, parameters)
    heads = list(model.heads.parameters())
    expected = torch.autograd.grad(losses.sum(), heads, retain_graph=True)
    strategy = create_method(method, ['regression'] * 2)
    strategy.backward(losses, parameters, gradients)
    for parameter, gradient in zip(heads, expected):
        assert torch.allclose(parameter.grad, gradient)
    if method == 'gradnorm':
        assert strategy.weights.sum().item() == pytest.approx(2.)
        assert (strategy.weights > 0).all()
        assert not torch.equal(strategy.weights.detach(), torch.ones(2))


@pytest.mark.parametrize('mode', ['binary', 'regression', 'mixed'])
@pytest.mark.parametrize('method', list(METHODS))
def test_complete_pipeline(tmp_path, mode, method):
    data = tmp_path / 'data'
    prepare(data, mode=mode, n_samples=60)
    datasets, manifest = load_data(data, split_files=split_paths(data))
    result = train(data, tmp_path / 'model', split_files=split_paths(data), method=method, epochs=3, batch_size=16)
    assert len(result['validation']['losses']) == 3
    assert torch.isfinite(torch.tensor(result['validation']['losses'])).all()
    predictions = export(tmp_path / 'model/best.pt', data / 'test.txt', tmp_path / 'predictions.txt')
    assert len(predictions) == len(datasets['test'])
    for row in predictions:
        for kind, value in zip(manifest['task_types'], row['predictions']):
            assert kind != 'binary' or 0 <= value <= 1


def test_reproducibility_and_tampering(tmp_path):
    prepare(tmp_path / 'a', n_samples=30)
    prepare(tmp_path / 'b', n_samples=30)
    assert (tmp_path / 'a/train.txt').read_bytes() == (tmp_path / 'b/train.txt').read_bytes()
    first = train(tmp_path / 'a', tmp_path / 'first', split_files=split_paths(tmp_path / 'a'),
                  method='pcgrad', epochs=2)
    second = train(tmp_path / 'a', tmp_path / 'second', split_files=split_paths(tmp_path / 'a'),
                   method='pcgrad', epochs=2)
    assert first == second
    path = tmp_path / 'a/train.txt'
    path.write_text(path.read_text().replace('features', 'modified', 1))
    with pytest.raises(ValueError, match='指纹'):
        check_samples(tmp_path / 'a', split_files=split_paths(tmp_path / 'a'))
    with pytest.raises(KeyError, match='features'):
        load_data(tmp_path / 'a', split_files=split_paths(tmp_path / 'a'))
