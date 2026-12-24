import pytest
import torch

from semantic_ids.catalog import Catalog
from tiger.data.dataset import SequenceDataset, collate_examples
from tiger.model import GenerativeRecommender
from tiger.generation import Generator


def tiny_model(catalog):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    return GenerativeRecommender(catalog.vocabulary.size, len(catalog.sizes),
                                max_history=3, d_model=16, nhead=2,
                                num_layers=1, dim_feedforward=32, dropout=0.)


def encoded_dataset(examples, catalog, max_history=20):
    from tiger.data.dataset import encode_target
    return SequenceDataset([encode_target(catalog, history, item, max_history) for history, item in examples])


def test_causal_and_source_padding_invariance():
    catalog = Catalog([10, 20], [[0], [1]], [2])
    model = tiny_model(catalog).eval()
    source, decoder, _ = collate_examples(list(encoded_dataset([([10], 20)], catalog)))
    changed = decoder.clone()
    changed[:, -1] = 3
    with torch.no_grad():
        original = model(source, decoder)
        memory, padding = model.encode(source)
        for end in range(1, decoder.size(1) + 1):
            logits = model.decode(decoder[:, :end], memory, padding)
            torch.testing.assert_close(logits[:, -1], original[:, end - 1])
        assert torch.allclose(original[:, :-1], model(source, changed)[:, :-1], atol=1e-6)
        padded = torch.cat([source, torch.zeros((1, 2), dtype=torch.long)], 1)
        assert torch.allclose(original, model(padded, decoder), atol=1e-6)


def test_training_can_learn_small_sequence():
    catalog = Catalog([10, 20], [[0], [1]], [2])
    model = tiny_model(catalog)
    src, dec, targets = collate_examples(list(encoded_dataset([([10], 20), ([20], 10)], catalog)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    initial = float(model.loss(src, dec, targets).detach())
    for _ in range(50):
        optimizer.zero_grad()
        loss = model.loss(src, dec, targets)
        loss.backward()
        optimizer.step()
    assert float(model.loss(src, dec, targets).detach()) < initial * 0.1
    output = Generator(model, catalog).recommend([[10], [20]], top_k=1, beam_width=2)
    assert [row[0]['item_id'] for row in output] == [20, 10]


def test_wide_beam_matches_exhaustive_scores_including_eos():
    catalog = Catalog([10, 20, 30, 40], [[0, 0], [0, 0], [0, 1], [1, 0]], [2, 2])
    model = tiny_model(catalog)
    model.train()
    model.encoder.layers[0].eval()
    before = [part.training for part in model.modules()]
    results = Generator(model, catalog).recommend([[10, 20], [30]], top_k=10, beam_width=10)
    assert [part.training for part in model.modules()] == before
    model.eval()
    for history, returned in zip([[10, 20], [30]], results):
        examples = [(history, item) for item in catalog.item_ids]
        src, dec, labels = collate_examples(list(encoded_dataset(examples, catalog, max_history=3)))
        with torch.no_grad():
            logprobs = model(src, dec).log_softmax(-1)
            scores = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum(-1)
        expected = sorted(zip(catalog.item_ids, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))
        assert [row['item_id'] for row in returned] == [item for item, _ in expected]
        assert [row['score'] for row in returned] == pytest.approx([score for _, score in expected], abs=1e-5)
        assert len(returned) == 4
        assert all(tuple(row['sid']) == catalog.item_to_sid[row['item_id']] for row in returned)


def test_generation_rejects_invalid_history_and_beam():
    catalog = Catalog([10, 20], [[0], [1]], [2])
    generator = Generator(tiny_model(catalog), catalog)
    with pytest.raises(KeyError, match='999'):
        generator.recommend([[999]], 1, 2)
    for histories, k, beam in [([[]], 1, 2), ([[10]], 3, 2), ([], 1, 2)]:
        with pytest.raises(ValueError):
            generator.recommend(histories, k, beam)
