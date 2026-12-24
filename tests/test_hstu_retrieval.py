"""点击时间隔离、学习能力和向量产物验证。"""
import pytest
import torch
from common.samples import split_paths
from hstu.data.cli import event_paths
from torch.nn import functional as F
from hstu.audit import audit_batch
from hstu.data.synthetic import generate
from hstu.data.events import EventLog
from common.json_io import write_lines
from hstu.retrieval.data.dataset import collate
from hstu.retrieval.data.prepare import prepare
from hstu.retrieval.data.dataset import load_data
from hstu.retrieval.model import HSTURetriever, INPUTS
from hstu.retrieval.train import train
from hstu.retrieval.checkpoint import load_model
from hstu.retrieval.export import export


def test_training_and_export(tmp_path):
    generate(tmp_path/'data', n_users=4, n_items=8, candidates=4, days=40)
    log = EventLog.load(**event_paths(tmp_path/'data'))
    prepare(tmp_path / 'samples', **event_paths(tmp_path / 'data'), max_history=8)
    rows = load_data(tmp_path / 'samples', split_files=split_paths(tmp_path / 'samples'))[0]['train']
    # 每条样本历史严格早于对应点击，包含曝光及后续多行为。
    targets = [(u, e) for u, events in sorted(log.histories.items()) for e in events
               if e['action'] == 'click' and e['timestamp'] < log.meta['train_end']]
    assert len(rows) == len(targets)
    for row, (_, target) in zip(rows, targets):
        assert row['timestamps'].max() < target['timestamp']
        assert row['target'] == log.index.encode(target['item_id'])-1
    result = train(tmp_path/'samples', tmp_path/'model', split_files=split_paths(tmp_path/'samples'),
                   epochs=2, d_model=8, num_layers=1)
    assert result['history'][-1]['validation']['cross_entropy'] > 0
    model, _ = load_model(tmp_path/'model/best.pt')
    batch = collate(rows[:4])
    audit_batch(batch, ranking=False)
    inputs = {k: batch[k] for k in INPUTS}
    torch.testing.assert_close(model(**inputs), model.encode_users(**inputs) @ model.encode_items().T / .1)
    # 同一历史单独编码与放入批次时结果一致。
    one = collate(rows[:1])
    torch.testing.assert_close(model.encode_users(**inputs)[:1], model.encode_users(**{k: one[k] for k in INPUTS}))
    write_lines(tmp_path/'requests.txt', [dict(user_id=1, timestamp=100, history=[])])
    users, items = export(tmp_path/'model/best.pt', tmp_path/'requests.txt', tmp_path/'vectors')
    assert users.shape == (1, 8) and items.shape == (8, 8)
    torch.testing.assert_close(items.norm(dim=-1), torch.ones(8))
    torch.testing.assert_close(users.norm(dim=-1), torch.ones(1))


def test_nonfinite_loss_stops_before_optimizer_step(monkeypatch):
    from hstu.retrieval.epoch import train_epoch

    model = HSTURetriever(3, max_history=2, d_model=8, num_layers=1, dropout=0)
    optimizer = torch.optim.Adam(model.parameters())
    batch = dict(item_ids=torch.tensor([[1]]), actions=torch.tensor([[2]]),
                 timestamps=torch.tensor([[10]]), lengths=torch.tensor([1]), targets=torch.tensor([1]))
    monkeypatch.setattr(model, 'forward', lambda **inputs: torch.full((1, 3), float('nan')))
    with pytest.raises(RuntimeError, match='损失非有限'):
        train_epoch(model, [batch], optimizer)
    assert not optimizer.state


def test_gradients_and_learning():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = HSTURetriever(3, max_history=2, d_model=8, num_layers=1, dropout=0)
    inputs = dict(item_ids=torch.tensor([[1], [2]]), actions=torch.tensor([[2], [3]]),
                  timestamps=torch.tensor([[10], [20]]), lengths=torch.tensor([1, 1]))
    targets = torch.tensor([1, 2])
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    initial = F.cross_entropy(model(**inputs), targets).item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(**inputs), targets)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    assert loss.item() < initial*.1
