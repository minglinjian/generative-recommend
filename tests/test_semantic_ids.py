import json

import pytest

from semantic_ids.catalog import Catalog
from semantic_ids.vocabulary import Vocabulary


def test_collision_order_and_roundtrip(tmp_path):
    catalog = Catalog([90, 10, 30], [[1, 0], [1, 0], [0, 1]], [2, 2])
    assert catalog.item_to_sid == {10: (1, 0, 0), 30: (0, 1, 0), 90: (1, 0, 1)}
    assert catalog.sid_to_item[(1, 0, 1)] == 90
    reordered = Catalog([30, 90, 10], [[0, 1], [1, 0], [1, 0]], [2, 2])
    assert reordered.fingerprint == catalog.fingerprint
    path = tmp_path / 'catalog.json'
    catalog.save(path)
    assert Catalog.load(path).fingerprint == catalog.fingerprint
    payload = json.loads(path.read_text())
    payload['codes'][0][0] = 0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='指纹'):
        Catalog.load(path)


@pytest.mark.parametrize('ids,codes,sizes', [
    ([1, 1], [[0], [1]], [2]),
    ([], [], [2]),
    ([1.5], [[0]], [2]), ([1], [[0]], [0]),
])
def test_invalid_catalog(ids, codes, sizes):
    with pytest.raises(ValueError):
        Catalog(ids, codes, sizes)


@pytest.mark.parametrize('code', [[2], [0, 1], [-1]])
def test_code_checked_when_used(code):
    catalog = Catalog([10, 20], [code, [1]], [2])
    assert catalog.encode_history([10, 20], 1) == list(catalog.vocabulary.encode(catalog.item_to_sid[20]))
    with pytest.raises(ValueError):
        catalog.encode_history([10, 20], 2)


def test_position_vocabulary():
    vocab = Vocabulary([2, 3, 1])
    tokens = vocab.encode((1, 1, 0))
    assert len(set(tokens)) == 3
    assert vocab.decode(tokens) == (1, 1, 0)
    assert not {vocab.pad, vocab.bos, vocab.eos}.intersection(tokens)
    with pytest.raises(ValueError):
        vocab.decode(tokens[::-1])
    with pytest.raises(ValueError):
        vocab.encode((0, 3, 0))


def test_csv_non_contiguous_ids(tmp_path):
    path = tmp_path / 'sids.csv'
    path.write_text('item_id,sid_1,sid_2\n80,1,0\n12,1,0\n')
    catalog = Catalog.from_csv(path, [2, 2])
    assert catalog.item_to_sid[80] == (1, 0, 1)


@pytest.mark.parametrize('version', [True, 1.0, '1'])
def test_catalog_version_has_strict_integer_type(tmp_path, version):
    path = tmp_path / 'catalog.json'
    Catalog([1], [[0]], [2]).save(path)
    data = json.loads(path.read_text())
    data['version'] = version
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='版本'):
        Catalog.load(path)


@pytest.mark.parametrize('payload', [[], None, {'version': 1},
    {'version': 1, 'item_ids': [1], 'codes': [None], 'sizes': [2], 'fingerprint': 'x'}])
def test_catalog_malformed_structure_is_clear(tmp_path, payload):
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        Catalog.load(path)


@pytest.mark.parametrize('length', [True, False, 1.5, 0, -1])
def test_history_length_requires_positive_integer(length):
    catalog = Catalog([10], [[0]], [1])
    with pytest.raises(ValueError, match='最大历史长度'):
        catalog.encode_history([10], length)
