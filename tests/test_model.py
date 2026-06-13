import pytest
import torch

from rqvae.model import Codebook, ResidualQuantizer, RQVAE, compute_loss


def tiny_quantizer():
    quantizer = ResidualQuantizer(dim=2, num_codebooks=3, codebook_size=2)
    with torch.no_grad():
        for book, weights in zip(quantizer.codebooks, [
            [[0., 0.], [2., 0.]],
            [[0., 0.], [0., 1.]],
            [[0., 0.], [0.5, 0.]],
        ]):
            book.embedding.weight.copy_(torch.tensor(weights))
    return quantizer


def test_residual_indices_sum_and_losses():
    out = tiny_quantizer()(torch.tensor([[2.4, 1.1], [0.1, 0.1]]))
    assert out.indices.tolist() == [[1, 1, 1], [0, 0, 0]]
    torch.testing.assert_close(out.quantized, torch.tensor([[2.5, 1.], [0., 0.]]))
    # 三层平方误差之和分别为 1.39、0.19、0.04，按 4 个元素及 3 层平均。
    assert out.codebook_loss.item() == pytest.approx(1.62 / 12)
    assert out.commitment_loss.item() == pytest.approx(1.62 / 12)


def test_tie_selects_first_code():
    book = Codebook(dim=2, size=2)
    with torch.no_grad():
        book.embedding.weight.copy_(torch.tensor([[0., 0.], [2., 0.]]))
    assert book(torch.tensor([[1., 0.]]))[1].item() == 0


def test_ste_is_identity_gradient_without_codebook_gradient():
    q = tiny_quantizer()
    z = torch.tensor([[2.4, 1.1]], requires_grad=True)
    out = q(z)
    out.quantized.sum().backward()
    torch.testing.assert_close(z.grad, torch.ones_like(z))
    assert all(book.embedding.weight.grad is None for book in q.codebooks)


def test_codebook_loss_isolates_residual_targets():
    q = tiny_quantizer()
    z = torch.tensor([[2.4, 1.1]], requires_grad=True)
    q(z).codebook_loss.backward()
    assert z.grad is None
    # 若后一层残差未 detach 前层码字，这里会出现额外梯度。
    expected = [[-0.4 / 3, -1.1 / 3], [-0.4 / 3, -0.1 / 3], [0.1 / 3, -0.1 / 3]]
    for book, grad in zip(q.codebooks, expected):
        torch.testing.assert_close(book.embedding.weight.grad[1], torch.tensor(grad))
        assert book.embedding.weight.grad[0].count_nonzero() == 0


def test_commitment_gradient_reaches_encoder_only():
    q = tiny_quantizer()
    z = torch.tensor([[2.4, 1.1]], requires_grad=True)
    q(z).commitment_loss.backward()
    torch.testing.assert_close(z.grad, torch.tensor([[0.7 / 3, 1.3 / 3]]))
    assert all(book.embedding.weight.grad is None for book in q.codebooks)


def test_full_model_reconstruction_and_weighted_loss():
    torch.manual_seed(3)
    model = RQVAE()
    x = torch.randn(7, 128)
    out = model(x)
    assert out.reconstruction.shape == x.shape
    assert out.indices.shape == (7, 3)
    losses = compute_loss(out, x)
    torch.testing.assert_close(losses['total'], losses['reconstruction'] + losses['codebook'] + 0.25 * losses['commitment'])
    losses['reconstruction'].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.quantizer.parameters())


def test_kmeans_is_reproducible_and_handles_empty_clusters():
    z = torch.tensor([[1., 2.]]).repeat(80, 1)
    a, b = tiny_quantizer(), tiny_quantizer()
    for q in (a, b):
        q.initialize_codebooks(z, iterations=3, seed=42)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb)
        assert torch.isfinite(pa).all()
    torch.testing.assert_close(a(z).quantized, z)


@pytest.mark.parametrize('x', [torch.empty(0, 128), torch.zeros(3, 127), torch.ones(3, 128, dtype=torch.long), torch.full((2, 128), float('nan'))])
def test_invalid_item_vectors(x):
    from common.items.prepare import validate_embeddings
    with pytest.raises(ValueError):
        validate_embeddings(x, RQVAE().config["input_dim"])


@pytest.mark.parametrize('weights', [
    [[1., 1.], [1.0001, 1.]],
    [[4096., 4096.], [4097., 4096.]],
])
def test_nearby_codewords_do_not_cancel_distances(weights):
    book = Codebook(dim=2, size=2)
    with torch.no_grad():
        book.embedding.weight.copy_(torch.tensor(weights))
    query = torch.tensor([weights[1]])
    selected, indices = book(query)
    assert indices.item() == 1
    torch.testing.assert_close(selected, query, rtol=0, atol=0)
