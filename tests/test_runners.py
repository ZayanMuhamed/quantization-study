from pathlib import Path

import numpy as np
import pytest

from src.runners import MAX_LEN, TorchRunner

pytestmark = pytest.mark.skipif(
    not Path('artifacts/torch_fp32').exists(), reason='run Task 2 first')


def test_odd_tweets_are_truncated_and_scored():
    runner = TorchRunner('A', 'artifacts/torch_fp32')
    enc = runner.encode(['', '\U0001F600' * 3, 'word ' * 500])
    assert enc['input_ids'].shape[0] == 3
    assert enc['input_ids'].shape[1] <= MAX_LEN
    logits = runner.forward(enc)
    assert logits.shape == (3, 3)
    assert np.isfinite(logits).all()
