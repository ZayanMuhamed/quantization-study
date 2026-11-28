import pytest

from src.util import batches, file_size_mb


def test_batches_keeps_last_partial_batch():
    assert list(batches([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_batches_rejects_zero_size():
    with pytest.raises(ValueError):
        list(batches([1], 0))


def test_file_size_mb_sums_files(tmp_path):
    a = tmp_path / 'a.bin'
    b = tmp_path / 'b.bin'
    a.write_bytes(b'x' * 1_000_000)
    b.write_bytes(b'x' * 500_000)
    assert file_size_mb([str(a), str(b)]) == pytest.approx(1.5)
