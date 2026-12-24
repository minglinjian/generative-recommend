"""用消歧码碰撞、跨界反馈和不同历史长度验证列表生成。"""
import math

import pytest
import torch

from common.samples import Split
from onerec.training.losses import dpo, ntp_loss
from onerec.features.batching import batch
from onerec.data.sessions import WEIGHTS, build_samples
from onerec.modules.generation import Generator
from onerec.eval.metrics import metrics
from onerec.v1.model import OneRecV1
from onerec.v2.model import OneRecV2
from onerec.modules.moe import SparseMoE
from semantic_ids.vocabulary import Vocabulary


def test_cross_boundary_feedback_and_skips(request_data):
    catalog, _, _, _ = request_data

    def session(start, end):
        return dict(user_id=1, session_id=start, timestamp=start, mature_at=end, videos=[
            dict(item_id=10, duration=15, watch=10, liked=True),
            dict(item_id=20, duration=20, watch=1, liked=False)])
    rows = [session(0, 19), session(20, 41), session(42, 61), session(62, 81)]
    splits, histories = build_samples(rows, catalog, 2, [40, 62, 90], WEIGHTS, 60, 3)
    assert not splits[Split.TRAIN]
    assert splits[Split.VALIDATION][0]['history_end'] == 4
    assert splits[Split.TEST][0]['history_end'] == 6
    assert [e['item_id'] for e in histories[1]] == [10, 20] * 4
    assert histories[1][1]['watch'] == 1
    with pytest.raises(ValueError, match='重叠'):
        build_samples(rows + [session(80, 99)], catalog, 2, [40, 62, 100], WEIGHTS, 60, 3)


@pytest.mark.parametrize('experts', [0, 3])
def test_beam_score_matches_teacher_forcing(request_data, history_requests, experts):
    catalog, windows, _, _ = request_data
    model = OneRecV1(catalog.vocabulary.size, len(catalog.sizes), 2, windows=windows, experts=experts, dropout=0.)
    generator = Generator(model, catalog)
    requests = history_requests[::2]
    histories = [r['history'] for r in requests]
    contexts = [r['context'] for r in requests]
    choices = generator.recommend(histories, contexts=contexts, beam_width=3, filter_history=True)
    assert model.training
    model.eval()
    for request, group in zip(requests, choices):
        for choice in group:
            assert len(set(choice['items'])) == 2
            assert not set(choice['items']).intersection(request['history'])
            tensors = batch(catalog, [dict(**request, target=choice['items'])])
            source, inputs, labels = tensors
            assert inputs[0, ::3].tolist() == [Vocabulary.bos] * 2
            assert labels[0, 2] == Vocabulary.pad
            assert model.log_probability(*tensors).item() == pytest.approx(choice['score'], abs=1e-5)
    with pytest.raises(ValueError, match='不足'):
        last = history_requests[-1]
        generator.recommend([last['history']], contexts=[last['context']], filter_history=True)


@pytest.mark.parametrize('model_type', [OneRecV1, OneRecV2])
def test_causal_mask_and_history_padding(model_type, request_data, history_requests):
    catalog, windows, _, _ = request_data
    model = model_type(vocab_size=catalog.vocabulary.size, sid_length=len(catalog.sizes),
                       session_size=2, windows=windows).eval()
    rows = [dict(**history_requests[0], target=[20, 30]), dict(**history_requests[1], target=[20, 40])]
    source, inputs, _ = batch(catalog, rows)
    first = model(source, inputs)
    # 搜索复用一次编码，逐步解码应与训练时整段前向计算一致。
    memory, padding = model.encode(source)
    for end in range(1, inputs.size(1) + 1):
        logits = model.decode(inputs[:, :end], memory, padding)
        torch.testing.assert_close(logits[:, -1], first[:, end - 1])
    inputs[0, -1] = inputs[1, -1]
    torch.testing.assert_close(model(source, inputs)[0, :-1], first[0, :-1])
    single, _, _ = batch(catalog, rows[:1])
    torch.testing.assert_close(model(single, inputs[:1])[0, :-1], first[0, :-1])


def test_ntp_loss_excludes_item_boundaries(request_data, history_requests):
    catalog, windows, _, _ = request_data
    model = OneRecV1(catalog.vocabulary.size, len(catalog.sizes), 2, windows=windows).eval()
    rows = [dict(**history_requests[0], target=[20, 30]), dict(**history_requests[1], target=[20, 40])]
    source, inputs, targets = batch(catalog, rows)
    logits = model(source, inputs)
    expected = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, ignore_index=Vocabulary.pad)
    actual = ntp_loss(model.log_probability(source, inputs, targets), targets)
    torch.testing.assert_close(actual, expected)


def test_sparse_routing_and_gradients():
    moe = SparseMoE(8, 12, 4, 2, 0.)
    x = torch.randn(3, 5, 8, requires_grad=True)
    output = moe(x)
    assert moe.usage.sum().item() == pytest.approx(1.)
    assert moe.usage.max() <= 0.5
    (output.square().mean() + moe.balance).backward()
    assert moe.router.weight.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError, match='专家'):
        SparseMoE(8, 12, 2, 3, 0.)


def test_dpo_prefers_higher_relative_likelihood():
    pos = torch.tensor([-12.], requires_grad=True)
    neg = torch.tensor([-15.], requires_grad=True)
    loss, logits = dpo(pos, neg, pos.detach(), neg.detach(), 0.1)
    assert loss.item() == pytest.approx(math.log(2))
    assert logits.item() == 0
    loss.backward()
    assert pos.grad < 0 < neg.grad


def test_order_and_diversity():
    rows = [dict(target=[10, 20], relevance=[1., 0.])]
    scores = metrics(rows, [[20, 10]], {10: torch.tensor([1., 0.]), 20: torch.tensor([0., 1.])}, 2)
    assert scores['recall'] == 1 and scores['precision'] == 0.5
    assert scores['ndcg'] == pytest.approx(1 / math.log2(3))
    assert scores['diversity'] == pytest.approx(1.)
    assert scores['position_hit'] == 0


def test_ndcg_counts_only_first_occurrence():
    rows = [dict(target=[10, 20, 30], relevance=[1., 0.5, 0.])]
    scores = metrics(rows, [[10, 10, 20]], {i: torch.ones(2) for i in (10, 20, 30)}, 3)
    assert scores['ndcg'] == pytest.approx((1 + 0.5 / 2) / (1 + 0.5 / math.log2(3)))
    assert scores['duplicate_rate'] == pytest.approx(1 / 3)
