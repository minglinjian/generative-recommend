import math

import pytest
import torch

from semantic_ids.catalog import Catalog
from tiger.data.dataset import SequenceDataset, collate_examples
from tiger.data.sequences import split_sequences, save_sequences, load_sequences
from tiger.data.synthetic import generate_sequences
from tiger.metrics import ranking_metrics
from tiger.baselines import popular_items


def encoded_dataset(examples, catalog, max_history=20):
    from tiger.data.prepare import encode_target
    return SequenceDataset([encode_target(catalog, history, item, max_history) for history, item in examples])


def test_temporal_split_and_popularity(tmp_path):
    sequences = {7: [10, 20, 30, 40, 50], 8: [20, 10, 60, 70]}
    training, validation, testing = split_sequences(sequences)
    assert training == [([10], 20), ([10, 20], 30), ([20], 10)]
    assert validation == [([10, 20, 30], 40), ([20, 10], 60)]
    assert testing == [([10, 20, 30, 40], 50), ([20, 10, 60], 70)]
    assert popular_items(sequences, [10, 20, 30, 40, 50, 60, 70], 4) == [10, 20, 30, 40]
    path = tmp_path / 'sequences.json'
    save_sequences(path, sequences)
    assert load_sequences(path) == sequences


def test_collation_shift_padding_and_whole_item_truncation():
    catalog = Catalog([10, 20, 30], [[0], [1], [2]], [3])
    ds = encoded_dataset([([10, 20, 30], 10), ([20], 30)], catalog, max_history=2)
    src, decoder, target = collate_examples([ds[0], ds[1]])
    assert src.tolist() == [[4, 6, 5, 6], [4, 6, 0, 0]]
    assert decoder.tolist() == [[1, 3, 6], [1, 5, 6]]
    assert target.tolist() == [[3, 6, 2], [5, 6, 2]]
    with pytest.raises(KeyError, match="999"):
        encoded_dataset([([999], 10)], catalog)[0]
    with pytest.raises(KeyError, match="999"):
        encoded_dataset([([10], 999)], catalog)[0]


@pytest.mark.parametrize('sequences', [{}, {0: [1, 2, 3]}, {0: [1, 2, '3', 4]}])
def test_invalid_sequences(sequences):
    with pytest.raises(ValueError):
        split_sequences(sequences)


def test_synthetic_reproducibility_and_item_alignment():
    x = torch.randn(30, 8, generator=torch.Generator().manual_seed(7))
    ids = torch.arange(30) * 10 + 5
    first = generate_sequences(x, ids, n_users=8, min_length=5, max_length=8, seed=9)
    assert first == generate_sequences(x, ids, n_users=8, min_length=5, max_length=8, seed=9)
    assert first != generate_sequences(x, ids, n_users=8, min_length=5, max_length=8, seed=10)
    assert all(5 <= len(seq) <= 8 and set(seq) <= set(ids.tolist()) for seq in first.values())
    with pytest.raises(ValueError):
        generate_sequences(x, ids[:-1])


def test_ranking_metrics_hand_calculated():
    result = ranking_metrics([[8, 9], [4]], [9, 7], [4, 7, 8, 9], ks=(1, 2))
    assert result['recall@1'] == 0
    assert result['recall@2'] == 0.5
    assert result['ndcg@2'] == pytest.approx(1 / math.log2(3) / 2)
    assert result['coverage'] == 0.75
    assert result['valid_item_rate'] == 1
    assert result['mean_returned'] == 1.5
    with pytest.raises(ValueError):
        ranking_metrics([[8, 8]], [8], [8])


def test_sequence_writers_cannot_overwrite_each_other(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    path = tmp_path / 'sequences.json'
    barrier = Barrier(2)

    def write(user):
        barrier.wait()
        try:
            save_sequences(path, {user: [10, 20, 30, 40]})
            return user
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, [1, 2]))
    winners = [user for user in results if user is not None]
    assert len(winners) == 1
    assert load_sequences(path) == {winners[0]: [10, 20, 30, 40]}


@pytest.mark.parametrize('payload', [[], None, {'version': True, 'users': []},
                                     {'version': 1, 'users': [None]}, {'version': 1}])
def test_invalid_sequence_file_has_clear_error(tmp_path, payload):
    import json
    path = tmp_path / 'sequences.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_sequences(path)


def test_long_sequences_bound_training_windows_and_skip_training_for_evaluation():
    sequence = list(range(2000))
    training, validation, testing = split_sequences({1: sequence}, max_history=20)
    assert len(training) == 1997
    assert max(len(history) for history, _ in training) == 20
    assert training[-1] == (list(range(1977, 1997)), 1997)
    assert validation == [(list(range(1978, 1998)), 1998)]
    assert testing == [(list(range(1979, 1999)), 1999)]
    train_free, val_free, test_free = split_sequences({1: sequence}, max_history=20, include_training=False)
    assert train_free == []
    assert val_free == validation and test_free == testing


@pytest.mark.parametrize('top_k', [True, False, 1.5, 0, -1])
def test_popularity_top_k_requires_positive_integer(top_k):
    with pytest.raises(ValueError, match='top_k'):
        popular_items({7: [10, 20, 10, 20]}, [10, 20], top_k)
