import os


def batches(items: list, size: int):
    """Yield slices of at most `size` items, keeping any final partial batch."""
    if size < 1:
        raise ValueError('size must be at least 1')
    for i in range(0, len(items), size):
        yield items[i:i + size]


def file_size_mb(paths: list[str]) -> float:
    """Return total file size across `paths` in decimal megabytes (1e6 bytes)."""
    return sum(os.path.getsize(p) for p in paths) / 1_000_000
