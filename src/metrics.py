import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _validate_pair(a, b):
    """Validate that two label sequences are non-empty and have equal length."""
    if len(a) == 0 or len(b) == 0:
        raise ValueError('inputs must not be empty')
    if len(a) != len(b):
        raise ValueError('inputs must have the same length')


def macro_f1(y_true, y_pred) -> float:
    """Compute macro-averaged F1 score."""
    _validate_pair(y_true, y_pred)
    return float(f1_score(y_true, y_pred, average='macro'))


def accuracy(y_true, y_pred) -> float:
    """Compute classification accuracy."""
    _validate_pair(y_true, y_pred)
    return float(accuracy_score(y_true, y_pred))


def agreement(preds_a, preds_b) -> float:
    """Return the fraction of identical predictions between two label lists."""
    _validate_pair(preds_a, preds_b)
    return float(np.mean(np.asarray(preds_a) == np.asarray(preds_b)))


def latency_stats(times_ms: list[float]) -> dict[str, float]:
    """Compute median and 95th-percentile latency in milliseconds."""
    if len(times_ms) == 0:
        raise ValueError('times_ms must not be empty')
    arr = np.asarray(times_ms, dtype=float)
    return {
        'median_ms': float(np.median(arr)),
        'p95_ms': float(np.percentile(arr, 95)),
    }


def relative_spread(values: list[float]) -> float:
    """Compute (max - min) / median across repeated measurements."""
    if len(values) == 0:
        raise ValueError('values must not be empty')
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    if med == 0.0:
        raise ValueError('median must not be zero')
    return float((np.max(arr) - np.min(arr)) / med)


def check_thresholds(
    speedup: float, size_ratio: float, f1_drop_points: float
) -> dict[str, bool]:
    """Evaluate study pass/fail thresholds against fixed criteria."""
    return {
        'speed': bool(speedup >= 1.3),
        'size': bool(size_ratio >= 1.5),
        'accuracy': bool(f1_drop_points <= 1.0),
    }
