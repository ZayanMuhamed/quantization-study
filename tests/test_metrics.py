import pytest

from src.metrics import (accuracy, agreement, check_thresholds, latency_stats,
                         macro_f1, relative_spread)


def test_macro_f1_perfect():
    assert macro_f1([0, 1, 2], [0, 1, 2]) == 1.0


def test_accuracy_half():
    assert accuracy([0, 1, 1, 0], [0, 1, 0, 1]) == 0.5


def test_agreement_three_of_four():
    assert agreement([0, 1, 1, 2], [0, 1, 2, 2]) == 0.75


def test_agreement_rejects_different_lengths():
    with pytest.raises(ValueError):
        agreement([0, 1], [0])


def test_agreement_rejects_empty():
    with pytest.raises(ValueError):
        agreement([], [])


def test_latency_stats_values():
    s = latency_stats([1, 2, 3, 4, 100])
    assert s['median_ms'] == 3.0
    assert s['p95_ms'] == pytest.approx(80.8)


def test_latency_stats_rejects_empty():
    with pytest.raises(ValueError):
        latency_stats([])


def test_relative_spread():
    assert relative_spread([10, 11, 12]) == pytest.approx(2 / 11)


def test_thresholds_pass_at_exact_boundaries():
    r = check_thresholds(speedup=1.3, size_ratio=1.5, f1_drop_points=1.0)
    assert r == {'speed': True, 'size': True, 'accuracy': True}


def test_thresholds_fail_just_outside():
    r = check_thresholds(speedup=1.29, size_ratio=1.49, f1_drop_points=1.01)
    assert r == {'speed': False, 'size': False, 'accuracy': False}


def test_thresholds_accept_f1_improvement():
    assert check_thresholds(2.0, 2.0, -0.5)['accuracy'] is True
