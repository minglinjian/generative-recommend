import json

import pytest

from common.samples import split_paths
from rqvae.train import train as train_rqvae
from rqvae.data.prepare import prepare as prepare_items
from rqvae.export import export
from tiger.data.prepare import prepare
from tiger.data.dataset import load_data
from semantic_ids.catalog import Catalog
from tiger.train import train
from tiger.checkpoint import load_recommender
from tiger.evaluate import evaluate_model


def test_training_reload_and_independent_evaluation(tmp_path):
    rq_dir, run_dir = tmp_path / 'rq', tmp_path / 'rec'
    prepare_items(tmp_path / 'items', n_items=80)
    train_rqvae(tmp_path / 'items', rq_dir, split_files=split_paths(tmp_path / 'items'),
                epochs=2, kmeans_iterations=2)
    export(rq_dir / 'best.pt', tmp_path / 'items/items.txt', tmp_path / 'codes')
    prepare(tmp_path / 'samples', tmp_path / 'codes/catalog.json', items=tmp_path / 'items/items.txt',
            n_users=8, min_length=5, max_length=7, max_history=2)
    samples = tmp_path / 'samples'
    catalog_file = (samples / 'catalog.json').rename(tmp_path / 'mapping.json')
    files = split_paths(samples)
    result = train(samples, run_dir, split_files=files, catalog_file=catalog_file, epochs=2,
                   batch_size=8, eval_batch_size=4, beam_width=10,
                   d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.)
    assert result['best_epoch'] in (1, 2)
    assert result['validation']['valid_item_rate'] == 1
    assert result['validation']['mean_returned'] == 10
    generator, state = load_recommender(run_dir / 'best.pt', run_dir / 'catalog.json')
    testing = load_data(samples, split_files=files, catalog_file=catalog_file)[0]['test']
    independent = evaluate_model(generator, testing, batch_size=3, beam_width=10)
    assert independent['valid_item_rate'] == 1
    # 非默认训练搜索宽度应由独立评估命令自动沿用。
    import subprocess
    import sys
    validation = (tmp_path / 'samples/validation.txt').rename(tmp_path / 'valid.txt')
    testing_file = (tmp_path / 'samples/test.txt').rename(tmp_path / 'samples/heldout.txt')
    cli = subprocess.run([sys.executable, '-m', 'tiger.evaluate',
                          '--checkpoint', str(run_dir / 'best.pt'),
                          '--catalog', str(run_dir / 'catalog.json'),
                          '--validation-file', str(validation), '--test-file', str(testing_file),
                          '--batch-size', '3'], capture_output=True, text=True, check=True)
    assert json.loads(cli.stdout)['model'] == independent
    first = generator.recommend_encoded([testing[0]['source']], top_k=10, beam_width=10)
    reloaded, _ = load_recommender(run_dir / 'best.pt', run_dir / 'catalog.json')
    assert first == reloaded.recommend_encoded([testing[0]['source']], top_k=10, beam_width=10)
    assert state['model_config']['max_history'] == state['training_config']['max_history'] == 2
    assert 'data_manifest' not in state
    assert state['catalog_fingerprint'] == generator.catalog.fingerprint
    assert len((run_dir / 'history.jsonl').read_text().splitlines()) == 2
    assert 'test' not in json.loads((run_dir / 'summary.json').read_text())
    wrong = Catalog([1, 2], [[0], [1]], [2])
    wrong.save(tmp_path / 'wrong.json')
    with pytest.raises(ValueError, match='目录'):
        load_recommender(run_dir / 'best.pt', tmp_path / 'wrong.json')
    with pytest.raises(ValueError, match='非空'):
        train(samples, run_dir, split_files=files, catalog_file=catalog_file)


def test_prepared_imported_sequences_train_with_small_catalog(tmp_path):
    from tiger.data.sequences import save_sequences
    catalog = Catalog([10, 20, 30], [[0], [1], [1]], [2])
    catalog.save(tmp_path / 'catalog.json')
    save_sequences(tmp_path / 'sequences.json', {1: [10, 20, 30, 10, 20], 2: [20, 10, 30, 20, 10]})
    prepare(tmp_path / 'samples', tmp_path / 'catalog.json', sequences_path=tmp_path / 'sequences.json')
    samples = tmp_path / 'samples'
    result = train(samples, tmp_path / 'run', split_files=split_paths(samples),
                   catalog_file=samples / 'catalog.json', epochs=1, d_model=8,
                   nhead=2, num_layers=1, dim_feedforward=16, beam_width=10)
    assert result['validation']['mean_returned'] == 3


@pytest.mark.parametrize('extra', [dict(items='unused.txt'), dict(seed=42), dict(n_users=1000),
                                   dict(min_length=20), dict(max_length=50)])
def test_imported_sequences_reject_simulation_arguments(tmp_path, extra):
    with pytest.raises(ValueError, match='导入已有序列'):
        prepare(tmp_path / 'data', tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json', **extra)
    assert not (tmp_path / 'data').exists()


def test_imported_sequences_do_not_record_unused_generator_parameters(tmp_path):
    from tiger.data.sequences import save_sequences
    Catalog([10, 20], [[0], [1]], [2]).save(tmp_path / 'catalog.json')
    save_sequences(tmp_path / 'users.json', {1: [10, 20, 10, 20]})
    manifest = prepare(tmp_path / 'data', tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json')
    meta = manifest['metadata']
    assert meta['source_mode'] == 'imported'
    assert 'seed' not in meta and 'generator' not in meta
