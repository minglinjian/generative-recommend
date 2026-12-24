import csv
import json

import pytest
import torch

from common.samples import split_paths
from common.items.preprocessing import fit_standardizer
from common.items.dataset import load_items
from common.items.dataset import load_prepared_items
from rqvae.data.prepare import prepare
from rqvae.checkpoint import load_model
from rqvae.export import encode_items, export
from rqvae.train import train
from common.runtime import resolve_device


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp('rqvae')
    prepare(path / "data", n_items=320)
    summary = train(path / "data", path / "run", split_files=split_paths(path / "data"),
                    epochs=3, batch_size=256, kmeans_iterations=3)
    return path, summary


def test_training_checkpoint_and_metrics(trained):
    path, summary = trained
    checkpoint = torch.load(path / 'run' / 'best.pt', weights_only=True)
    parts, _ = load_prepared_items(path / 'data', split_files=split_paths(path / 'data'))
    embeddings = load_items(path / 'data/items.txt')['embeddings']
    expected_mean, expected_std = fit_standardizer(embeddings[parts['train']['item_ids']])
    torch.testing.assert_close(checkpoint['mean'], expected_mean)
    torch.testing.assert_close(checkpoint['std'], expected_std)
    history = [json.loads(line) for line in (path / 'run' / 'history.jsonl').read_text().splitlines()]
    best_row = min(history, key=lambda row: row['validation']['reconstruction'])
    assert checkpoint['epoch'] == best_row['epoch']
    assert summary['best_validation']['reconstruction'] == pytest.approx(best_row['validation']['reconstruction'])
    assert summary['best_validation']['reconstruction'] < summary['initial_validation']['reconstruction']
    for row in history:
        assert all(torch.isfinite(torch.tensor(list(row[split].values()))).all() for split in ('train', 'validation'))
    assert summary['num_train'] == 256 and summary['num_validation'] == 32 and 'num_test' not in summary


def test_encoding_roundtrip_batching_and_state(trained, tmp_path):
    path, _ = trained
    model, checkpoint = load_model(path / 'run' / 'best.pt')
    data = load_items(path / 'data' / 'items.txt')
    before = {key: value.clone() for key, value in model.state_dict().items()}
    batch = encode_items(model, data['embeddings'], checkpoint['mean'], checkpoint['std'], batch_size=256)
    single = encode_items(model, data['embeddings'], checkpoint['mean'], checkpoint['std'], batch_size=1)
    assert batch.shape == (320, 3)
    assert torch.equal(batch, single)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    torch.save(checkpoint, tmp_path / 'copied.pt')
    loaded, state = load_model(tmp_path / 'copied.pt')
    assert torch.equal(batch, encode_items(loaded, data['embeddings'], state['mean'], state['std']))
    result = export(path / 'run' / 'best.pt', path / 'data' / 'items.txt', tmp_path / 'export')
    with (tmp_path / 'export' / 'semantic_ids.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 320
    assert [int(row['item_id']) for row in rows] == list(range(320))
    assert [[int(row[f'sid_{i}']) for i in (1, 2, 3)] for row in rows] == batch.tolist()
    assert all(sum(counts) == 320 for counts in result['codebook_counts'])


@pytest.mark.parametrize('kwargs', [{'epochs': 0}, {'batch_size': 0}, {'learning_rate': float('nan')}, {'kmeans_iterations': 0}])
def test_invalid_training_arguments(tmp_path, kwargs):
    with pytest.raises(ValueError):
        train(tmp_path / "missing-data", tmp_path / "run", split_files=split_paths(tmp_path / "missing-data"),
              **kwargs)
    assert not list(tmp_path.iterdir())


def test_unavailable_device_is_clear():
    with pytest.raises(ValueError):
        resolve_device('invalid-device')
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            resolve_device('cuda')


def test_reject_overwriting_training_artifacts(trained):
    path, _ = trained
    with pytest.raises(ValueError):
        train(path / "data", path / "run", split_files=split_paths(path / "data"), epochs=1)


def test_encoding_rejects_invalid_batch(trained):
    path, _ = trained
    model, checkpoint = load_model(path / 'run' / 'best.pt')
    with pytest.raises(ValueError):
        encode_items(model, torch.zeros(1, 128), checkpoint['mean'], checkpoint['std'], batch_size=0)


def test_inference_and_evaluation_restore_mixed_training_modes(trained):
    from rqvae.train import evaluate

    path, _ = trained
    model, checkpoint = load_model(path / 'run' / 'best.pt')
    model.train()
    model.decoder.eval()
    modes = [module.training for module in model.modules()]
    encode_items(model, torch.zeros(3, 128), checkpoint['mean'], checkpoint['std'])
    assert [module.training for module in model.modules()] == modes
    evaluate(model, torch.zeros(3, 128))
    assert [module.training for module in model.modules()] == modes


def test_mode_restoration_on_inference_error(trained):
    path, _ = trained
    model, checkpoint = load_model(path / 'run' / 'best.pt')
    model.train()
    modes = [module.training for module in model.modules()]
    # 缺少一列时，标准化的张量运算直接报错，仍须恢复调用前的模式。
    width = checkpoint['mean'].numel() - 1
    with pytest.raises(RuntimeError):
        encode_items(model, torch.zeros(3, width), checkpoint['mean'], checkpoint['std'])
    assert [module.training for module in model.modules()] == modes


def test_output_directory_has_only_one_writer(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event
    from common.runtime import reserve_output_dir

    ready, rejected = Barrier(2), Event()

    def writer():
        ready.wait()
        try:
            with reserve_output_dir(tmp_path):
                assert rejected.wait(timeout=5)
                (tmp_path / 'result.txt').write_text('完整产物')
            return True
        except ValueError:
            rejected.set()
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: writer(), range(2)))
    assert sorted(results) == [False, True]
    assert [path.name for path in tmp_path.iterdir()] == ['result.txt']


@pytest.mark.parametrize('num_codebooks', [2, 4])
def test_export_respects_checkpoint_codebook_count(tmp_path, num_codebooks):
    from common.json_io import write_lines
    from rqvae.model import RQVAE, compute_loss
    from semantic_ids.catalog import Catalog

    torch.manual_seed(7)
    embeddings = torch.randn(16, 4)
    mean, std = fit_standardizer(embeddings)
    normalized = (embeddings - mean) / std
    model = RQVAE(input_dim=4, hidden_dim=8, latent_dim=4,
                  num_codebooks=num_codebooks, codebook_size=4)
    model.quantizer.initialize_codebooks(model.encoder(normalized).detach(), iterations=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    optimizer.zero_grad()
    compute_loss(model(normalized), normalized)['total'].backward()
    optimizer.step()
    checkpoint = tmp_path / 'model.pt'
    torch.save(dict(model_config=model.config, model_state=model.state_dict(),
                    mean=mean, std=std, epoch=1), checkpoint)
    source = tmp_path / 'items.txt'
    write_lines(source, [dict(item_id=10 * i, embedding=row) for i, row in enumerate(embeddings.tolist())])

    result = export(checkpoint, source, tmp_path / 'output')
    with (tmp_path / 'output/semantic_ids.csv').open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['item_id'] + [f'sid_{i + 1}' for i in range(num_codebooks)]
    assert all(len(row) == num_codebooks + 1 for row in rows[1:])
    assert len(result['codebook_counts']) == len(result['prefix_unique_counts']) == num_codebooks
    catalog = Catalog.load(tmp_path / 'output/catalog.json')
    expected = encode_items(model, embeddings, mean, std).tolist()
    assert [list(code) for code in catalog.codes] == expected
    assert [[int(value) for value in row[1:]] for row in rows[1:]] == expected
