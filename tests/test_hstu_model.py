"""核心数学、掩码隔离和多目标监督验证。"""
import math

import pytest
import torch
from torch.nn import functional as F

from hstu.audit import audit_batch
from hstu.backbone import HSTUBlock
from hstu.ranking.model import HSTURanker
from common.ranking.losses import masked_loss


def test_single_layer_matches_hand_computed_silu_gating():
    layer = HSTUBlock(d_model=2, nhead=1, max_length=4, dropout=0)
    with torch.no_grad():
        layer.uvqk.weight.copy_(torch.eye(2).repeat(4, 1))
        layer.output.weight.copy_(torch.eye(2))
        layer.output.bias.zero_()
        layer.position_bias.zero_()
        layer.time_bias.zero_()
    x = torch.tensor([[[1., -1.], [-1., 1.]]])
    actual = layer(x, torch.tensor([[10, 20]]), torch.ones(1, 2, dtype=torch.bool))
    normalized = [torch.tensor([1., -1.]) / math.sqrt(1 + 1e-6),
                  torch.tensor([-1., 1.]) / math.sqrt(1 + 1e-6)]
    projected = [v * torch.sigmoid(v) for v in normalized]
    expected = []
    for i in range(2):
        aggregate = torch.zeros(2)
        for j in range(i + 1):
            dot = (projected[i] * projected[j]).sum()
            aggregate += dot * torch.sigmoid(dot) / 4 * projected[j]
        norm = (aggregate - aggregate.mean()) / torch.sqrt(aggregate.var(unbiased=False) + 1e-6)
        expected.append(x[0, i] + projected[i] * norm)
    torch.testing.assert_close(actual[0], torch.stack(expected))


def test_layer_causal_padding_and_fixed_denominator():
    torch.manual_seed(2)
    layer = HSTUBlock(8, 2, 6, 0).eval()
    x = torch.randn(1, 3, 8)
    times = torch.tensor([[10, 20, 30]])
    valid = torch.ones(1, 3, dtype=torch.bool)
    before = layer(x, times, valid)
    changed = x.clone()
    changed[:, 2] *= 100
    torch.testing.assert_close(before[:, :2], layer(changed, times, valid)[:, :2])
    padded = torch.cat([x, torch.randn(1, 2, 8) * 100], 1)
    result = layer(padded, torch.tensor([[10, 20, 30, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool))
    torch.testing.assert_close(before, result[:, :3])
    assert result[:, 3:].eq(0).all()


def batch():
    return dict(item_ids=torch.tensor([[1, 2, 3], [2, 1, 4]]),
                actions=torch.tensor([[1, 2, 5], [1, 4, 5]]),
                timestamps=torch.tensor([[10, 20, 30], [10, 20, 30]]), lengths=torch.tensor([3, 3]))


def test_ranker_batch_independence_time_and_actions():
    torch.manual_seed(9)
    model = HSTURanker(4, max_history=4, d_model=8, nhead=2, num_layers=2, dropout=0).eval()
    inputs = batch()
    result = model(**inputs)
    single = {key: value[:1] for key, value in inputs.items()}
    torch.testing.assert_close(result[:1], model(**single))
    padded = dict(inputs)
    for key in ('item_ids', 'actions', 'timestamps'):
        padded[key] = F.pad(inputs[key], (0, 2))
    torch.testing.assert_close(result, model(**padded))
    changed = dict(inputs, timestamps=torch.tensor([[1, 2, 30000], [1, 2, 30000]]))
    assert not torch.allclose(result, model(**changed), atol=1e-6)
    changed = dict(inputs, actions=torch.tensor([[1, 4, 5], [1, 2, 5]]))
    assert not torch.allclose(result, model(**changed), atol=1e-6)
    with pytest.raises(ValueError):
        audit_batch(dict(inputs, lengths=torch.tensor([0, 3])), ranking=True)


def test_masked_multitask_loss_and_gradients():
    logits = torch.tensor([[0., 2., -1.], [1., 0., 2.]], requires_grad=True)
    labels = torch.tensor([[1., 0., 0.], [0., 1., 1.]])
    mask = torch.tensor([[1, 0, 1], [1, 0, 0]], dtype=torch.bool)
    actual = masked_loss(logits, labels, mask)
    expected = (F.binary_cross_entropy_with_logits(logits[:, 0], labels[:, 0])
                + F.binary_cross_entropy_with_logits(logits[:1, 2], labels[:1, 2])) / 2
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad[~mask].eq(0).all()
    assert logits.grad[mask].ne(0).all()
    with pytest.raises(ValueError, match='有效'):
        masked_loss(logits, labels, torch.zeros_like(mask))
    with pytest.raises(RuntimeError, match='损失非有限'):
        masked_loss(torch.full_like(logits, float('nan')), labels, mask)


def test_small_exposure_patterns_are_learnable():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = HSTURanker(4, 4, 8, 2, 1, 0)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    targets = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    inputs = batch()
    mask = torch.ones_like(targets, dtype=torch.bool)
    initial = masked_loss(model(**inputs), targets, mask).item()
    for _ in range(60):
        optimizer.zero_grad()
        loss = masked_loss(model(**inputs), targets, mask)
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * .1
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize('change', [
    dict(actions=[[5, 2, 5]]),
    dict(item_ids=[[0, 2, 3]]),
    dict(actions=[[6, 2, 5]], item_ids=[[0, 2, 3]]),
    dict(actions=[[1, 6, 5]], item_ids=[[1, 0, 3]]),
    dict(timestamps=[[20, 10, 30]]),
    dict(timestamps=[[10, 30, 30]]),
    dict(timestamps=[[10, 40, 30]]),
])
def test_audit_rejects_invalid_history_protocol(change):
    inputs = dict(item_ids=torch.tensor([[1, 2, 3]]), actions=torch.tensor([[1, 2, 5]]),
                  timestamps=torch.tensor([[10, 20, 30]]), lengths=torch.tensor([3]))
    inputs.update({key: torch.tensor(value) for key, value in change.items()})
    with pytest.raises(ValueError, match='历史'):
        audit_batch(inputs, ranking=True)


def test_ranker_accepts_start_and_same_second_past_events():
    from hstu.data.events import ItemIndex
    from hstu.inputs import collate_examples, encode_candidate
    index = ItemIndex([10, 20])
    history = [dict(item_id=10, action=action, timestamp=10) for action in ['exposure', 'click']]
    batch = collate_examples([encode_candidate([], 20, 20, index, 3),
                              encode_candidate(history, 20, 20, index, 3)])
    model = HSTURanker(2, max_history=3, d_model=8, num_layers=1)
    assert torch.isfinite(model(**batch)).all()
    batch['timestamps'][0, 0] = 19
    with pytest.raises(ValueError, match='起始标记'):
        audit_batch(batch, ranking=True)
