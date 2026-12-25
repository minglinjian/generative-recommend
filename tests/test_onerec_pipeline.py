"""在同一份准备数据上验证监督、奖励、迭代对齐和导出。"""
import json
import math
import sys
import pytest
import torch

from common.json_io import read_lines, write_lines
from common.samples import Split
from onerec.eval import evaluate, export
from onerec.data.exposures import load_exposures
from onerec.data.dataset import encode_lists, input_fingerprint, load_sessions
from onerec.data.prepare import DEFAULT_MIN_REWARD, prepare
from onerec.training.checkpoint import POLICY, REWARD, VERSION, restore
from onerec.training.cli import DATA, training_parser
from onerec.training.metrics import validate
from onerec.modules.generation import Generator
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
    assert not hasattr(args, 'sequences_file')
    assert not hasattr(args, 'catalog')
    help_text = parser.format_help()
    assert '训练样本' in help_text and str(args.train_file) in help_text
    assert '--test-file' not in help_text and '--data-dir' not in help_text


def test_pipeline(tmp_path, monkeypatch, capsys, request_data):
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
    assert not (directory / 'sequences.txt').exists()
    catalog_file = (directory / 'catalog.json').rename(directory / 'mapping.json')
    train_file = (directory / f'{Split.TRAIN}.txt').rename(directory / 'requests.txt')
    validation = directory / f'{Split.VALIDATION}.txt'
    exposure_file = directory / 'requests_train.txt'
    signature = input_fingerprint(read_lines(directory / "config.txt")[0], catalog.fingerprint)
    training_rows = load_sessions(exposure_file, signature)
    size = len(training_rows[0]['target'])
    # 各训练入口只读取准备好的输入文件。
    manifest = (directory / 'meta.txt').rename(tmp_path / 'simulation-meta.txt')
    shared = ['--catalog', catalog_file]
    common = ['--train-file', train_file, '--validation-file', validation, '--epochs', 1]
    # 商品与码本容量相同，只有商品到 SID 的映射不同。
    other = Catalog(ids, catalog.codes[::-1], catalog.raw_sizes)
    other.save(tmp_path / 'other.json')
    foreign = tmp_path / 'foreign'
    prepare(foreign, tmp_path / 'other.json', tmp_path / 'items.txt', users=4, sessions=6, session_size=2)
    with pytest.raises(ValueError, match='商品目录或输入配置'):
        run(train, *common, '--validation-file', foreign / 'validation.txt', '--output-dir', tmp_path / 'invalid')
    mixed = tmp_path / 'mixed.txt'
    write_lines(mixed, [read_lines(directory / 'test.txt')[0], read_lines(foreign / 'test.txt')[0]])
    with pytest.raises(ValueError, match='第 2 行.*商品目录或输入配置'):
        evaluate.load_evaluation_data(catalog, mixed, directory / 'items.txt', read_lines(directory / 'config.txt')[0])
    config, = read_lines(directory / 'config.txt')
    with pytest.raises(ValueError, match='输入配置'):
        evaluate.load_evaluation_data(catalog, directory / 'test.txt', directory / 'items.txt',
                                      dict(config, max_history=config['max_history'] + 1))
    model = tmp_path / 'moe'
    rm = tmp_path / 'reward'
    aligned = tmp_path / 'aligned'
    def forbidden(*args, **kwargs):
        raise AssertionError('训练期间不得从原始曝光重新构造会话')

    with monkeypatch.context() as patch:
        patch.setattr('onerec.data.dataset.build_sample', forbidden)
        patch.setattr(Catalog, 'encode_history', forbidden)
        run(train, *common, '--output-dir', model, '--experts', 3, '--top-k', 2)
        run(reward, *common, '--train-file', directory / 'reward_train.txt', '--output-dir', rm)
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
    options = [*common, *shared, '--exposures-file', exposure_file, '--output-dir', aligned, '--checkpoint', model / 'best.pt',
               '--reward', rm / 'best.pt', '--rounds', 2, '--epochs', 2]
    with pytest.raises(ValueError, match='DPO 权重'):
        run(align, *options, '--dpo-weight', 'nan')
    run(align, *options, '--dpo-weight', 0.3)
    records = read_lines(aligned / 'history.jsonl')
    assert len(records) == len(snapshots) == 4
    # 首批 NTP 应与同一权重在真实监督会话上计算的交叉熵一致。
    initial = restore(model / 'best.pt', catalog)
    sessions = read_lines(train_file)
    assert len(sessions) == sum(r['reward'] >= DEFAULT_MIN_REWARD for r in training_rows)
    assert all('reward' not in row and 'context' not in row for row in sessions)
    expected = validate(initial, [sessions])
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
    training = {r['session_id']: r for r in training_rows}
    scorer = restore(rm / 'best.pt', catalog, REWARD)
    for iteration in (1, 2):
        pairs = read_lines(aligned / f'pairs_{iteration}.txt')
        assert pairs and all(p['session_id'] in training and p['chosen'] != p['rejected']
                             and p['chosen_reward'] > p['rejected_reward'] for p in pairs)
        assert all(p['context'] == training[p['session_id']]['context'] for p in pairs)
        for field in ('chosen', 'rejected'):
            scores = scorer(*encode_lists(catalog, pairs, field))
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
    with pytest.raises(ValueError, match='V1'):
        run(align, *options, '--checkpoint', v2 / 'best.pt')
    before = (v2 / 'best.pt').read_bytes()
    path = directory / 'exposures.jsonl'
    offline = [*shared, '--train-file', path, '--batch-size', 4]
    run(check_rewards, *offline, '--output-dir', preview)
    rows = load_exposures(path, catalog)
    assert [r['target'] for r in rows] == [r['target'] for r in training_rows]
    assert [r['context'] for r in rows] == [r['context'] for r in training_rows]
    first = read_lines(path)[0]
    for index, change in enumerate([dict(old=[]), dict(old=[[0] * len(catalog.sizes)] * size),
                   dict(dislikes=[]), dict(videos=[first['videos'][0]] * size),
                   dict(timestamp=first['events'][0]['timestamp']), dict(catalog='错误目录')]):
        invalid_log = tmp_path / f'invalid-{index}.jsonl'
        write_lines(invalid_log, [{**first, **change}])
        with pytest.raises(ValueError, match='历史曝光'):
            load_exposures(invalid_log, catalog)

    assert before == (v2 / 'best.pt').read_bytes()
    run(gbpo, *offline, '--validation-file', validation, '--checkpoint', v2 / 'best.pt', '--output-dir', policy, '--updates', 2, '--epochs', 3)
    trained = restore(policy / 'best.pt', catalog)
    assert isinstance(trained, OneRecV2)
    assert torch.equal(trained.blocks[0].ffn.bias, torch.load(
        policy / 'best.pt', weights_only=True)['model_state']['blocks.0.ffn.bias'])
    exposures = read_lines(preview / 'exposures.jsonl')
    assert [r['videos'] for r in exposures] == [r['videos'] for r in rows]
    counts = json.loads((preview / 'evaluation.json').read_text())
    values = [v for row in exposures for v in row['advantages']]
    assert counts == dict(users=4, videos=len(values), positive=values.count(1),
                          negative=values.count(-1), neutral=values.count(0))
    rules = read_lines(manifest)[0]['metadata']['rules']
    sessions = read_lines(directory / 'sessions.txt')
    assert len(exposures) == len(training_rows) == 12
    raw = {r['session_id']: r for r in sessions}
    for row, request in zip(read_lines(path), training_rows):
        session = raw[request['session_id']]
        assert session['mature_at'] <= rules['cutoffs'][0]
        assert all(e['mature_at'] <= session['timestamp'] for e in row['events'])
        for key in ('videos', 'old', 'dislikes'):
            assert row[key] == session[key]
        remaining = set(ids)
        for video, probabilities in zip(row['videos'], row['old']):
            item = video['item_id']
            # 两个视频共享一个原始码，抽走一个后消歧概率也要随之改变。
            count = sum(catalog.item_to_sid[i][:-1] == catalog.item_to_sid[item][:-1] for i in remaining)
            assert probabilities == pytest.approx([count / len(remaining), 1 / count])
            remaining.remove(item)
    rounds = read_lines(policy / 'history.jsonl')
    # 小批量分位数可能并列。没有有效优势的批次不得触发 AdamW 或路由偏置更新。
    active = sum(any(v for row in exposures[i:i + 4] for v in row['advantages']) for i in range(0, 12, 4))
    assert active > 0
    for record in rounds:
        assert record['updates'] == 2 * active
        assert (record['positive'], record['negative']) == (counts['positive'], counts['negative'])
    run(export, '--catalog', catalog_file, '--checkpoint', policy / 'best.pt',
        '--request', directory / 'request.txt')
    row = load_sessions(directory / f'{Split.TEST}.txt', signature)[0]
    expected_lists = Generator(trained, catalog).recommend([row['history']], contexts=[row['context']])
    assert json.loads(capsys.readouterr().out)['recommendations'] == expected_lists[0]
    assert (model / 'best.pt').read_bytes() == original
    # 评估只读取指定的测试样本和商品向量。
    test_file = (directory / f'{Split.TEST}.txt').rename(tmp_path / 'requests-test.txt')
    items = (directory / 'items.txt').rename(tmp_path / 'vectors.txt')
    run(evaluate, *shared, '--test-file', test_file, '--items', items, '--checkpoint', aligned / 'best.pt')
    assert json.loads(capsys.readouterr().out)['complete'] == 1
    monkeypatch.chdir(tmp_path)
    DATA.mkdir(parents=True)
    catalog.save(DATA / 'catalog.json')
    _, _, profile, events = request_data
    write_lines(tmp_path / 'filter.txt', [dict(profile=profile, timestamp=120, events=events[:3])])
    run(export, '--checkpoint', aligned / 'best.pt',
        '--request', tmp_path / 'filter.txt', '--filter-history')
    assert not set(json.loads(capsys.readouterr().out)['recommendations'][0]['items']) & {10, 30}
    # 准备完成后，训练只依赖样本、清单与目录。
    (directory / 'sessions.txt').rename(tmp_path / 'raw.txt')
    assert load_sessions(exposure_file, signature) == training_rows


def test_restore_unknown_architecture_raises(tmp_path, request_data):
    catalog = Catalog([10, 20, 30], [[0], [1], [2]], [3])
    model = OneRecV1(vocab_size=64, sid_length=3, session_size=4, windows=request_data[1])
    state = dict(version=VERSION, task=POLICY, catalog=catalog.fingerprint,
                 architecture='unknown', model_config=model.config,
                 model_state={k: v.detach().cpu() for k, v in model.state_dict().items()})
    torch.save(state, tmp_path / 'bad.pt')
    with pytest.raises(ValueError, match='架构'):
        restore(tmp_path / 'bad.pt', catalog)


def test_evaluation_rejects_mismatched_items(tmp_path):
    catalog = Catalog([10, 20], [[0], [1]], [2])
    items = tmp_path / 'items.txt'
    write_lines(items, [dict(item_id=i, embedding=[1., 0.]) for i in (10, 30)])
    with pytest.raises(ValueError, match='商品向量与目录不一致'):
        evaluate.load_evaluation_data(catalog, tmp_path / 'test.txt', items, {})


def test_import_policy_feedback(tmp_path, request_data):
    """外部会话的历史概率按原值保留，缺少部分记录时拒绝生成日志。"""
    catalog, _, profile, events = request_data
    catalog.save(tmp_path / 'catalog.json')
    write_lines(tmp_path / 'items.txt', [dict(item_id=i, embedding=[1., i / 50]) for i in catalog.item_ids])
    sessions = []
    for i, event in enumerate(events):
        video = event.copy()
        sessions.append(dict(user_id=profile['user_id'], session_id=i, timestamp=video.pop('timestamp'),
                             mature_at=video.pop('mature_at'), videos=[video]))
    for session in sessions[1:4]:
        session.update(old=[[0.3, 0.6]], dislikes=[False])

    def build(name):
        write_lines(tmp_path / name, sessions)
        prepare(tmp_path / 'prepared', tmp_path / 'catalog.json', tmp_path / 'items.txt',
                source=tmp_path / name, cutoffs=[160, 200, 240], session_size=1, min_reward=0)

    with pytest.raises(ValueError, match='历史策略目录指纹'):
        build('unsigned.txt')
    for session in sessions[1:4]:
        session['catalog'] = catalog.fingerprint
    other = Catalog(catalog.item_ids, catalog.codes[::-1], catalog.raw_sizes)
    sessions[2]['catalog'] = other.fingerprint
    with pytest.raises(ValueError, match='历史策略目录指纹'):
        build('wrong-catalog.txt')
    sessions[2]['catalog'] = catalog.fingerprint
    sessions[1].pop('dislikes')
    with pytest.raises(ValueError, match='同时提供'):
        build('partial.txt')
    sessions[1].pop('old')
    sessions[1].pop('catalog')
    with pytest.raises(ValueError, match='全部提供'):
        build('missing.txt')
    sessions[1].update(catalog=catalog.fingerprint, old=[[0.2, 0.4]], dislikes=[True])
    build('complete.txt')
    logs = load_exposures(tmp_path / 'prepared/exposures.jsonl', catalog)
    assert [r['old'] for r in logs] == [r['old'] for r in sessions[1:4]]
    assert [r['dislikes'] for r in logs] == [[True], [False], [False]]
