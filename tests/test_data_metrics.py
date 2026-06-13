import pytest
import torch

from common.items.prepare import validate_embeddings
from common.items.synthetic import generate_items
from common.items.preprocessing import fit_standardizer, standardize
from rqvae.metrics import sid_statistics


@pytest.mark.parametrize('mode', ['clustered', 'gaussian'])
def test_item_generation_reproducibility_and_shape(mode):
    data = generate_items(seed=42, mode=mode)
    again = generate_items(seed=42, mode=mode)
    assert data['embeddings'].shape == (10000, 128)
    assert data['embeddings'].dtype == torch.float32
    assert data['item_ids'].tolist() == list(range(10000))
    torch.testing.assert_close(data['embeddings'], again['embeddings'])
    assert not torch.equal(data['embeddings'], generate_items(seed=43, mode=mode)['embeddings'])


def test_standardization_uses_only_supplied_training_rows():
    train = torch.tensor([[1., 7.], [3., 7.]])
    mean, std = fit_standardizer(train)
    torch.testing.assert_close(mean, torch.tensor([2., 7.]))
    torch.testing.assert_close(std, torch.tensor([1., 1e-6]))
    torch.testing.assert_close(standardize(train, mean, std), torch.tensor([[-1., 0.], [1., 0.]]))
    assert torch.isfinite(standardize(torch.tensor([[100., 7.]]), mean, std)).all()


def test_statistics_distinguish_duplicates_and_affected_items():
    sids = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 1], [2, 1, 2]])
    result = sid_statistics(sids, codebook_size=4)
    assert result['unique_sids'] == 3
    assert result['collision_rate'] == 0.25
    assert result['colliding_item_rate'] == 0.5
    assert result['max_collision_group'] == 2
    assert result['prefix_unique_counts'] == [3, 3, 3]
    assert result['codebook_usage'] == [0.75, 0.5, 0.75]
    assert result['codebook_counts'] == [[2, 1, 1, 0], [3, 1, 0, 0], [2, 1, 1, 0]]


@pytest.mark.parametrize('sids', [torch.empty((0, 3), dtype=torch.long), torch.zeros(3), torch.zeros(2, 3), torch.tensor([[0, -1, 1]]), torch.tensor([[0, 64, 1]]), torch.zeros(2, 0, dtype=torch.long)])
def test_invalid_sids(sids):
    with pytest.raises(ValueError):
        sid_statistics(sids)


@pytest.mark.parametrize('x', [torch.empty(0, 128), torch.full((1, 128), float('inf')), torch.ones(2, 128, dtype=torch.long)])
def test_invalid_standardization_data(x):
    with pytest.raises(ValueError):
        validate_embeddings(x, x.shape[1])


@pytest.mark.parametrize('kwargs', [{'n_items': 1}, {'input_dim': 0}, {'mode': 'unknown'}])
def test_invalid_generation_configuration(kwargs):
    with pytest.raises(ValueError):
        generate_items(**kwargs)


@pytest.mark.parametrize('dim', [0, -1, True, 1.0])
def test_embedding_dimension_must_be_positive_integer(dim):
    with pytest.raises(ValueError, match='Embedding 维度'):
        validate_embeddings(torch.empty(2, max(0, int(dim))), dim)
