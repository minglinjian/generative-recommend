"""检查 V2 的共享历史、模拟曝光与策略更新。"""
import torch
import pytest

from onerec.modules.generation import Generator
from onerec.modules.moe import BalancedMoE
from onerec.training.advantages import advantages
from onerec.reward.percentile import percentile
from onerec.v2.model import OneRecV2
from onerec.training.losses import gbpo
from onerec.training.policy import replay
from onerec.data.dataset import collate_user_features
from semantic_ids.vocabulary import Vocabulary


def test_history_mask_and_policy_replay(request_data, history_requests):
    torch.manual_seed(42)
    catalog, windows, _, _ = request_data
    model = OneRecV2(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                     session_size=3, windows=windows, num_layers=2, nhead=4, kv_heads=2, experts=3, top_k=2)
    assert not hasattr(model, 'encoder')
    contexts = [r['context'] for r in history_requests[:2]]
    model.eval()
    rows = [dict(r, target=[10, 20, 50], old=[[2/5, 1/2], [1/4, 1.], [1/3, 1.]])
            for r in history_requests[:2]]
    exposure = replay(Generator(model, catalog), rows)
    current = exposure.probabilities(model)
    # 逐步解码与一次性重放应给出相同的条件概率。
    memory, padding = model.encode(exposure.source)
    for i, mask in enumerate(exposure.allowed.unbind(1)):
        end = i + i // len(catalog.sizes) + 1
        logits = model.decode(exposure.inputs[:, :end], memory, padding)[:, -1]
        expected = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        torch.testing.assert_close(current.flatten(1)[:, i], expected[:, exposure.inputs[0, end]])
    torch.testing.assert_close(exposure.old, torch.tensor([row['old'] for row in rows]))
    assert current.requires_grad and not exposure.old.requires_grad
    # 同一个短历史单独推理与补齐后批量推理应一致。
    source = collate_user_features(catalog, contexts[:1])
    inputs = exposure.inputs[:, :-1]
    torch.testing.assert_close(model(source, inputs[:1]), model(exposure.source, inputs)[:1])
    assert exposure.source.short[0, -1, 0] == Vocabulary.pad
    with pytest.raises(ValueError, match='KV'):
        OneRecV2(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                 session_size=3, windows=windows, nhead=4, kv_heads=3)


def test_bias_only_changes_selection(request_data):
    layer = BalancedMoE(4, 8, 2, 1, 0.)
    layer.bias.copy_(torch.tensor([-0.1, 0.1]))
    gates, indices = layer.select(torch.tensor([[0.55, 0.45]]))
    assert indices.item() == 1 and gates.item() == pytest.approx(0.45)
    model = OneRecV2(vocab_size=10, sid_length=2, session_size=2, windows=request_data[1], experts=2, bias_step=0.01)
    expert = model.blocks[0].ffn
    expert.usage = torch.tensor([0.8, 0.2])
    model.balance_experts()
    torch.testing.assert_close(expert.bias, torch.tensor([-0.01, 0.01]))


def test_duration_rank_and_negative_priority():
    history = [dict(duration=duration, watch=watch, item_id=i, liked=False)
               for i, (duration, watch) in enumerate([(45, 30), (60, 50), (90, 20)])]
    assert percentile(history, 55, 30) == 0.5
    assert percentile(history, 55, 55) == 1.
    assert percentile(history, 15, 1) == 0.5
    scores = torch.tensor([[0.1, 0.2, 0.3, 0.9], [0.1, 0.2, 0.3, 1.]])
    assert advantages(scores, scores == 1).tolist() == [[0, 0, 0, 1], [0, 0, 0, -1]]


def test_gbpo_stops_denominator_gradient():
    current = torch.tensor([[[0.8, 0.3], [0.2, 0.7], [0.5, 0.5]]], requires_grad=True)
    old = torch.tensor([[[0.4, 0.6], [0.1, 0.6], [0.3, 0.8]]], requires_grad=True)
    gbpo(current, old, torch.tensor([[1., -1., 0.]])).backward()
    assert old.grad is None
    expected = torch.tensor([[[-1 / 0.8, -1 / 0.6], [1 / 0.8, 1 / 0.6], [0., 0.]]]) / 6
    torch.testing.assert_close(current.grad, expected)
