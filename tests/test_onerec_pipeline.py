"""在同一份准备数据上验证监督、奖励、迭代对齐和导出。"""
import json
import math
import sys
import pytest
import torch

from common.json_io import read_lines, write_lines
from common.samples import Split
from onerec import evaluate, export
from onerec.cli import DATA, DEFAULT_MIN_REWARD, training_parser
from onerec.data.dataset import SessionData, encode_lists
from onerec.data.prepare import prepare
from onerec.epoch import run_epoch
from onerec.experiment import REWARD, restore
from onerec.generation import Generator
from onerec.v1 import train
from onerec.v1.alignment import train as align
from onerec.v1.model import OneRecV1
from onerec.v1.reward import train as reward
from onerec.v2 import train as train_v2
from onerec.v2.alignment import train as gbpo
from onerec.v2.reward import evaluate as check_rewards
from onerec.v2.model import OneRecV2
from semantic_ids.catalog import Catalog


def test_training_defaults_and_help(tmp_path):
    parser = training_parser('训练会话模型')
    args = parser.parse_args(['--output-dir', str(tmp_path)])
    assert args.train_file == DATA / f'{Split.TRAIN}.txt'
    assert args.validation_file == DATA / f'{Split.VALIDATION}.txt'
    assert args.sequences_file == DATA / 'sequences.txt'
    assert args.catalog == DATA / 'catalog.json'
    help_text = parser.format_help()
    assert '训练请求' in help_text and str(args.train_file) in help_text
    assert '--test-file' not in help_text and '--data-dir' not in help_text


def test_pipeline(tmp_path, monkeypatch, capsys):
    def run(module, *options):
        monkeypatch.setattr(sys, 'argv', [module.__name__, *map(str, options)])
        module.main()

    ids = [10, 20, 30, 40, 50, 60]
    catalog = Catalog(ids, [[i // 2] for i in range(len(ids))], [3])
    catalog.save(tmp_path / 'catalog.json')
    write_lines(tmp_path / 'items.txt', [dict(item_id=i, embedding=[i / 60, 1 - i / 60]) for i in ids])
    directory = tmp_path / 'data'
    prepare(directory, tmp_path / 'catalog.json', tmp_path / 'items.txt', users=4, sessions=6, session_size=2)
    # 改名后仍须读取明确指定的文件，不能悄悄回到目录下的默认文件。
    sequences = (directory / 'sequences.txt').rename(directory / 'histories.txt')
    catalog_file = (directory / 'catalog.json').rename(directory / 'mapping.json')
    train_file = (directory / f'{Split.TRAIN}.txt').rename(tmp_path / 'requests.txt')
    validation = directory / f'{Split.VALIDATION}.txt'
    inputs = dict(sequences_file=sequences, catalog_file=catalog_file,
                  train_file=train_file, validation_file=validation)
    data = SessionData(**inputs)
    assert set(data.references) == {Split.TRAIN, Split.VALIDATION}
    shared = ['--sequences-file', sequences, '--catalog', catalog_file]
    common = [*shared, '--train-file', train_file, '--validation-file', validation, '--epochs', 1]
    model = tmp_path / 'moe'
    rm = tmp_path / 'reward'
    aligned = tmp_path / 'aligned'
    run(train, *common, '--output-dir', model, '--experts', 3, '--top-k', 2)
    run(reward, *common, '--output-dir', rm)
    with pytest.raises(ValueError, match='任务'):
        restore(rm / 'best.pt', catalog)
    original = (model / 'best.pt').read_bytes()
    # 每轮第一次更新前两份权重一致，第二个 epoch 仍使用该轮开始时的快照。
    align_epoch = align.align_epoch
    snapshots = []

    def verify_epoch(policy, reference, *args, **kwargs):
        assert not reference.training and not any(p.requires_grad for p in reference.parameters())
        if len(snapshots) % 2 == 0:
            for name, value in policy.state_dict().items():
                assert torch.equal(reference.state_dict()[name], value)
        snapshot = {name: value.clone() for name, value in reference.state_dict().items()}
        snapshots.append(snapshot)
        metrics = align_epoch(policy, reference, *args, **kwargs)
        for name, value in reference.state_dict().items():
            assert torch.equal(snapshot[name], value)
        return metrics

    monkeypatch.setattr(align, 'align_epoch', verify_epoch)
    options = [*common, '--output-dir', aligned, '--checkpoint', model / 'best.pt',
               '--reward', rm / 'best.pt', '--rounds', 2, '--epochs', 2]
    with pytest.raises(ValueError, match='DPO 权重'):
        run(align, *options, '--dpo-weight', 'nan')
    run(align, *options, '--dpo-weight', 0.3)
    records = read_lines(aligned / 'history.jsonl')
    assert len(records) == len(snapshots) == 4
    # 首批 NTP 应与同一权重在真实监督会话上计算的交叉熵一致。
    initial = restore(model / 'best.pt', catalog)
    sessions = data.supervised(initial.config['max_history'], DEFAULT_MIN_REWARD)
    expected = run_epoch(initial, catalog, [list(sessions)])
    assert records[0]['ntp_loss'] == pytest.approx(expected['token_ce'])
    assert any(not torch.equal(snapshots[0][k], snapshots[2][k]) for k in snapshots[0])
    for index, record in enumerate(records):
        if index % 2 == 0:
            # 小样本每个 epoch 只有一次更新，轮首 DPO 差值应归零。
            assert record['dpo_loss'] == pytest.approx(math.log(2))
        else:
            for name, value in snapshots[index].items():
                assert torch.equal(snapshots[index - 1][name], value)
        assert record['ntp_loss'] > 0
        assert record['loss'] == pytest.approx(record['ntp_loss'] + 0.3 * record['dpo_loss'])
    assert (model / 'best.pt').read_bytes() == original
    training = {r['session_id']: r for r in data.examples(Split.TRAIN, initial.config['max_history'])}
    scorer = restore(rm / 'best.pt', catalog, REWARD, data)
    for iteration in (1, 2):
        pairs = read_lines(aligned / f'pairs_{iteration}.txt')
        assert pairs and all(p['session_id'] in training and p['chosen'] != p['rejected']
                             and p['chosen_reward'] > p['rejected_reward'] for p in pairs)
        assert all(p['context'] == training[p['session_id']]['context'] for p in pairs)
        for field in ('chosen', 'rejected'):
            scores = scorer(*encode_lists(catalog, pairs, scorer.config['max_history'], field))
            torch.testing.assert_close(scores, torch.tensor([p[field + '_reward'] for p in pairs]))
    # V2 从同一准备目录启动，曝光前只能看到训练期已经成熟的观看记录。
    v2 = tmp_path / 'v2'
    policy = tmp_path / 'gbpo'
    run(train_v2, *common, '--experts', 3, '--output-dir', v2)
    # 生成权重必须标明架构，且架构要与模型配置一致。
    invalid = tmp_path / 'invalid_architecture.pt'
    for directory_model, family in [(model, OneRecV1), (v2, OneRecV2)]:
        checkpoint = directory_model / 'best.pt'
        assert isinstance(restore(checkpoint, catalog), family)
        state = torch.load(checkpoint, weights_only=True)
        assert state.pop('architecture') == family.architecture
        torch.save(state, invalid)
        with pytest.raises(ValueError, match='架构'):
            restore(invalid, catalog)
        state['architecture'] = OneRecV1.architecture if family is OneRecV2 else OneRecV2.architecture
        torch.save(state, invalid)
        with pytest.raises(ValueError, match='架构'):
            restore(invalid, catalog)
    preview = tmp_path / 'preview'
    with pytest.raises(ValueError, match='V2'):
        run(check_rewards, *shared, '--checkpoint', model / 'best.pt', '--output-dir', preview)
    with pytest.raises(ValueError, match='V1'):
        run(align, *options, '--checkpoint', v2 / 'best.pt')
    before = (v2 / 'best.pt').read_bytes()
    run(check_rewards, *shared, '--checkpoint', v2 / 'best.pt', '--output-dir', preview)
    assert before == (v2 / 'best.pt').read_bytes()
    run(gbpo, *common, '--checkpoint', v2 / 'best.pt', '--output-dir', policy, '--updates', 2, '--epochs', 3)
    trained = restore(policy / 'best.pt', catalog)
    assert isinstance(trained, OneRecV2)
    assert torch.equal(trained.blocks[0].ffn.bias, torch.load(
        policy / 'best.pt', weights_only=True)['model_state']['blocks.0.ffn.bias'])
    exposures = read_lines(policy / 'exposures-1.jsonl')
    assert exposures == read_lines(preview / 'exposures.jsonl')
    counts = json.loads((preview / 'evaluation.json').read_text())
    values = [v for row in exposures for v in row['advantages']]
    assert counts == dict(users=len(exposures), videos=len(values), positive=values.count(1),
                          negative=values.count(-1), neutral=values.count(0))
    rules = data.metadata['rules']
    sessions = read_lines(directory / 'sessions.txt')
    assert len(exposures) == 4
    for row in exposures:
        history = [v['item_id'] for r in sessions if r['user_id'] == row['user_id']
                   and r['mature_at'] <= rules['cutoffs'][0]
                   for v in r['videos'] if v['watch'] >= rules['skip_seconds']]
        assert row['history'] == history[-trained.config['max_history']:]
        assert len(row['old']) == len(row['videos']) == data.size
    rounds = read_lines(policy / 'history.jsonl')
    # 小批量分位数可能并列。没有有效优势的批次不得触发 AdamW 或路由偏置更新。
    assert any(r['updates'] for r in rounds)
    for record in rounds:
        assert record['updates'] == (2 if record['positive'] + record['negative'] else 0)
    for first, second in zip(exposures, read_lines(policy / 'exposures-2.jsonl')):
        assert second['context']['timestamp'] > first['context']['timestamp']
        recent = second['context']['short'][-data.size:]
        assert [e['item_id'] for e in recent] == [v['item_id'] for v in first['videos']]
    run(export, '--catalog', catalog_file, '--checkpoint', policy / 'best.pt',
        '--request', directory / 'request.txt')
    test = SessionData(sequences_file=sequences, catalog_file=catalog_file,
                       test_file=directory / f'{Split.TEST}.txt')
    row = test.examples(Split.TEST, trained.config['max_history'])[0]
    expected_lists = Generator(trained, catalog).recommend([row['history']], contexts=[row['context']])
    assert json.loads(capsys.readouterr().out)['recommendations'] == expected_lists[0]
    assert (model / 'best.pt').read_bytes() == original
    # 评估只读取指定的测试样本和商品向量。
    test_file = (directory / f'{Split.TEST}.txt').rename(tmp_path / 'requests-test.txt')
    items = (directory / 'items.txt').rename(tmp_path / 'vectors.txt')
    run(evaluate, *shared, '--test-file', test_file, '--items', items, '--checkpoint', aligned / 'best.pt')
    assert json.loads(capsys.readouterr().out)['complete'] == 1
    run(export, '--catalog', catalog_file, '--checkpoint', aligned / 'best.pt',
        '--history', 10, 30, '--filter-history')
    assert not set(json.loads(capsys.readouterr().out)['recommendations'][0]['items']) & {10, 30}
    # 准备完成后，训练只依赖样本、序列、清单与目录。
    (directory / 'sessions.txt').rename(tmp_path / 'raw.txt')
    prepared = SessionData(**inputs)
    assert prepared.references[Split.TRAIN] == data.references[Split.TRAIN]
