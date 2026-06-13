"""准备数据后省略输出目录，训练应写入独立 model 子目录。"""
import sys

import pytest

from common.sample_checks import check_samples


@pytest.mark.parametrize('task', ['tiger', 'rqkmeans'])
def test_default_model_directory_does_not_conflict_with_data(tmp_path, monkeypatch, task):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / 'artifacts' / task / 'data'
    if task == 'tiger':
        from semantic_ids.catalog import Catalog
        from tiger.data.sequences import save_sequences
        from tiger.data.prepare import prepare
        from tiger.train import main
        Catalog([10, 20], [[0], [1]], [2]).save(tmp_path / 'catalog.json')
        save_sequences(tmp_path / 'users.json', {1: [10, 20, 10, 20]})
        prepare(data_dir, tmp_path / 'catalog.json', sequences_path=tmp_path / 'users.json')
        options = ['--epochs', '1', '--d-model', '8', '--nhead', '2', '--num-layers', '1',
                   '--dim-feedforward', '16', '--beam-width', '10']
    else:
        from rqkmeans.data.prepare import prepare
        from rqkmeans.train import main
        prepare(data_dir, n_items=80, input_dim=4)
        options = ['--codebook-size', '4', '--iterations', '2']
    before = (data_dir / 'meta.txt').read_bytes()
    monkeypatch.setattr(sys, 'argv', [task + '.train', *options])
    main()
    assert (data_dir.parent / 'model' / 'summary.json').is_file()
    assert (data_dir / 'meta.txt').read_bytes() == before


def test_custom_sample_files_and_manifest(tmp_path, monkeypatch):
    """同一清单允许文件改名，但不能交换测试和验证切分。"""
    from common.samples import Split
    from multitask.data.prepare import prepare
    from multitask.train import main

    directory = tmp_path / 'data'
    prepare(directory, n_samples=60)
    paths = {split: (directory / f'{split}.txt').rename(directory / f'{split}-rows.txt')
             for split in Split.ALL}
    output = tmp_path / 'model'
    options = ['multitask.train', '--output-dir', str(output), '--epochs', '1',
               '--train-file', str(paths[Split.TRAIN]), '--validation-file', str(paths[Split.VALIDATION])]
    with pytest.raises(ValueError, match='指纹'):
        check_samples(directory, split_files={**paths, Split.TEST: paths[Split.VALIDATION]})
    monkeypatch.setattr(sys, 'argv', [*options, '--test-file', str(paths[Split.TEST])])
    main()
    assert (output / 'best.pt').is_file()


def test_event_files_and_sequences_by_path(tmp_path, monkeypatch):
    """原始日志可分别指定，训练也必须读取改名后的序列文件。"""
    from hstu.ranking.data.prepare import main as prepare
    from hstu.ranking.train import main as train
    from hstu.data.synthetic import generate

    events = tmp_path / 'events'
    generate(events, n_users=4, n_items=32, days=60)
    data = tmp_path / 'prepared'
    options = ['hstu.ranking.data.prepare', '--output-dir', str(data)]
    for name in ('items', 'requests', 'feedback', 'meta'):
        path = (events / f'{name}.txt').rename(tmp_path / f'raw-{name}.txt')
        options.extend(['--meta-file' if name == 'meta' else '--' + name, str(path)])
    monkeypatch.setattr(sys, 'argv', options)
    prepare()
    history = (data / 'sequences.txt').rename(data / 'history.txt')
    output = tmp_path / 'model'
    monkeypatch.setattr(sys, 'argv', ['hstu.ranking.train', '--output-dir', str(output),
                                     '--train-file', str(data / 'train.txt'),
                                     '--validation-file', str(data / 'validation.txt'),
                                     '--test-file', str(data / 'test.txt'),
                                     '--sequences-file', str(history), '--epochs', '1'])
    train()
    assert (output / 'best.pt').is_file()

    from hstu.ranking.evaluate import main as evaluate
    validation = (data / 'validation.txt').rename(tmp_path / 'valid.txt')
    testing = (data / 'test.txt').rename(tmp_path / 'heldout.txt')
    monkeypatch.setattr(sys, 'argv', ['hstu.ranking.evaluate', '--checkpoint', str(output / 'best.pt'),
                                     '--sequences-file', str(history), '--split', 'validation',
                                     '--validation-file', str(validation), '--test-file', str(testing)])
    evaluate()
