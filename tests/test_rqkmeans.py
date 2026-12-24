"""平衡求解、稳定离散编码与独立目录闭环。"""
import pytest
import torch

from common.sample_checks import check_samples
from common.samples import load_samples, save_samples, split_paths
from rqkmeans.sinkhorn import sinkhorn
from rqkmeans.model import BalancedRQKMeans
from rqkmeans.data.prepare import prepare
from common.items.dataset import load_items
from common.items.dataset import load_prepared_items


def test_sinkhorn_marginals_and_bias():
    cost = torch.tensor([[0., 2.], [0.1, 1.], [1., 0.], [2., 0.]])
    p, bias, info = sinkhorn(cost, epsilon=0.3)
    assert torch.allclose(p.sum(1), torch.ones(4, dtype=p.dtype), atol=1e-6)
    assert torch.allclose(p.sum(0), torch.full((2,), 2., dtype=p.dtype), atol=1e-5)
    assert torch.equal(p.argmax(1), (-cost / 0.3 + bias).argmax(1))
    assert info['converged']


def test_sinkhorn_rejects_nonconvergence_and_invalid_input():
    with pytest.raises(RuntimeError, match='未收敛'):
        sinkhorn(torch.tensor([[0., 100.], [0., 1.], [0., 2.]]), epsilon=.01,
                 max_iterations=1)
    with pytest.raises(ValueError):
        sinkhorn(torch.tensor([[float('nan')]]))
    with pytest.raises(ValueError):
        sinkhorn(torch.zeros(2, 2), epsilon=0)


def test_stable_codes_and_degenerate_data():
    torch.set_num_threads(1)
    x = torch.randn(90, 5, generator=torch.Generator().manual_seed(4))
    model = BalancedRQKMeans(num_codebooks=2, codebook_size=4, iterations=8).fit(x)
    codes = model.encode(x)
    assert torch.equal(codes, torch.cat([model.encode(b) for b in x.split(7)]))
    assert torch.equal(codes.flip(0), model.encode(x.flip(0)))
    same = BalancedRQKMeans(num_codebooks=2, codebook_size=4, iterations=8).fit(x)
    assert torch.equal(codes, same.encode(x))
    assert model.reconstruct(x).shape == x.shape
    identical = torch.ones(12, 5)
    degenerate = BalancedRQKMeans(codebook_size=3).fit(identical)
    assert len(torch.unique(degenerate.encode(identical), dim=0)) == 1
    assert torch.allclose(degenerate.reconstruct(identical), identical.double())


def test_pipeline(tmp_path):
    from rqkmeans.train import train
    from rqkmeans.checkpoint import load_model
    from rqkmeans.export import export
    from semantic_ids.catalog import Catalog
    source = tmp_path / 'data'
    prepare(source, n_items=100, input_dim=8)
    data = load_prepared_items(source, split_files=split_paths(source))[0]
    out = tmp_path / 'fit'
    train(source, out, split_files=split_paths(source), codebook_size=4, num_codebooks=2, iterations=5)
    model, state = load_model(out / 'model.pt')
    from common.items.dataset import load_items
    raw = load_items(source / 'items.txt')['embeddings'][data['train']['item_ids']]
    torch.testing.assert_close(state['mean'], raw.mean(0))
    export(out / 'model.pt', source / 'items.txt', tmp_path / 'export', batch_size=7)
    catalog = Catalog.load(tmp_path / 'export' / 'catalog.json')
    assert len(catalog.item_ids) == 100
    assert catalog.raw_sizes == (4, 4)
    with pytest.raises(ValueError):
        export(out / 'model.pt', source / 'items.txt', tmp_path / 'export')
    (source / 'validation.txt').write_text((source / 'train.txt').read_text())
    with pytest.raises(ValueError, match='指纹'):
        check_samples(source, split_files=split_paths(source))


def test_checkpoint_reload_and_version(tmp_path):
    from rqkmeans.train import train
    from rqkmeans.checkpoint import load_model
    from rqkmeans.export import encode_items
    out = tmp_path / 'fit'
    prepare(tmp_path / "data", n_items=80)
    train(tmp_path / "data", out, split_files=split_paths(tmp_path / "data"), codebook_size=4, iterations=3)
    model, state = load_model(out / 'model.pt')
    items = load_items(tmp_path / 'data' / 'items.txt')
    codes = encode_items(model, items['embeddings'], state['mean'], state['std'], 1)
    reloaded, other = load_model(out / 'model.pt')
    assert torch.equal(codes, encode_items(reloaded, items['embeddings'], other['mean'], other['std'], 80))
    state['version'] = 999
    torch.save(state, out / 'bad.pt')
    with pytest.raises(ValueError, match='版本'):
        load_model(out / 'bad.pt')


def test_symmetric_exact_solution():
    p, bias, _ = sinkhorn(torch.zeros(5, 3))
    assert torch.allclose(p, torch.full_like(p, 1 / 3))
    assert torch.allclose(bias, torch.zeros_like(bias))


def test_validation_values_do_not_change_fit(tmp_path):
    from rqkmeans.train import train
    from rqkmeans.checkpoint import load_model
    prepare(tmp_path / 'data', n_items=80, input_dim=4)
    train(tmp_path / 'data', tmp_path / 'a', split_files=split_paths(tmp_path / 'data'),
          codebook_size=4, iterations=3)
    splits, manifest = load_samples(tmp_path / 'data', 'item_quantization', split_files=split_paths(tmp_path / 'data'))
    for row in splits['validation'] + splits['test']:
        row['embedding'] = [v + 100 for v in row['embedding']]
    save_samples(tmp_path / 'changed', 'item_quantization', splits, manifest['metadata'],
                 input_config=load_prepared_items(tmp_path / 'data', split_files=split_paths(tmp_path / 'data'))[1])
    train(tmp_path / 'changed', tmp_path / 'b', split_files=split_paths(tmp_path / 'changed'),
          codebook_size=4, iterations=3)
    a, _ = load_model(tmp_path / 'a' / 'model.pt')
    b, _ = load_model(tmp_path / 'b' / 'model.pt')
    assert all(torch.equal(x, y) for x, y in zip(a.centers + a.biases, b.centers + b.biases))


def test_encoding_overflow_is_rejected():
    model = BalancedRQKMeans(num_codebooks=1, codebook_size=2, epsilon=1).fit(
        torch.arange(4, dtype=torch.float64)[:, None])
    with pytest.raises(ValueError, match='数值范围'):
        model.encode(torch.tensor([[1e308]], dtype=torch.float64))


@pytest.mark.parametrize('damage', ['algorithm', 'shape', 'nan'])
def test_corrupt_checkpoint_is_rejected(tmp_path, damage):
    from rqkmeans.train import train
    from rqkmeans.checkpoint import load_model
    prepare(tmp_path / 'data', n_items=80)
    train(tmp_path / 'data', tmp_path / 'fit', split_files=split_paths(tmp_path / 'data'),
          codebook_size=4, iterations=2)
    path = tmp_path / 'fit' / 'model.pt'
    state = torch.load(path, weights_only=True)
    if damage == 'algorithm':
        state['algorithm'] = 'rqvae'
    elif damage == 'shape':
        state['centers'][0] = state['centers'][0][:1]
    else:
        state['biases'][0][0] = float('nan')
    torch.save(state, path)
    if damage == 'nan':
        # 加载时不扫描码本，分数溢出时停止离散分配。
        model, _ = load_model(path)
        with pytest.raises(ValueError, match='数值范围'):
            model.encode(torch.zeros_like(state['mean']).unsqueeze(0))
    else:
        with pytest.raises(ValueError):
            load_model(path)


def test_zero_width_embeddings_fail_before_distance_computation():
    with pytest.raises(ValueError, match='Embedding 维度'):
        BalancedRQKMeans(codebook_size=2).fit(torch.empty(4, 0))


def test_degenerate_entropy_serializes_positive_zero():
    import json
    import math
    from rqkmeans.metrics import sid_statistics
    entropy = sid_statistics(torch.zeros((4, 2), dtype=torch.long), 4)['normalized_entropy']
    assert entropy == [0., 0.]
    assert all(math.copysign(1., value) == 1. for value in entropy)
    assert '-0.0' not in json.dumps(entropy)
