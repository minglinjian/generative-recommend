"""JSON Lines 在解析阶段拒绝非有限数值，并保留错误定位。"""
import pytest

from common.json_io import read_lines


@pytest.mark.parametrize('value', ['1e400', '-1e400', 'NaN', 'Infinity', '-Infinity'])
def test_nonfinite_numbers_include_file_and_line(tmp_path, value):
    path = tmp_path / 'items.txt'
    path.write_text('{"item_id": 1}\n{"embedding": [' + value + ']}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='items.txt 第 2 行格式错误'):
        read_lines(path)


def test_finite_exponents_remain_supported(tmp_path):
    path = tmp_path / 'items.txt'
    path.write_text('{"embedding": [1e300, -2.5e-20, 0.0]}\n', encoding='utf-8')
    assert read_lines(path) == [{'embedding': [1e300, -2.5e-20, 0.0]}]
