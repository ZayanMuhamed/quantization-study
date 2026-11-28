import os
import random
import sys
import time

import pandas as pd

from src.data import load_test
from src.metrics import latency_stats, relative_spread
from src.runners import build_variants
from src.util import batches

WARMUP, N_REQUESTS, REPEATS, BATCH = 20, 200, 3, 32


def time_single(runner, single_tweets):
    """Measure batch-size-1 forward-pass latency after warm-up."""
    encoded = [runner.encode([t]) for t in single_tweets]
    for enc in encoded[:WARMUP]:
        runner.forward(enc)
    times = []
    for enc in encoded[WARMUP:]:
        start = time.perf_counter()
        runner.forward(enc)
        times.append((time.perf_counter() - start) * 1000)
    return latency_stats(times)


def time_throughput(runner, batch_tweets):
    """Measure batch-size-32 forward-pass throughput in tweets per second."""
    encoded = [runner.encode(b) for b in batches(batch_tweets, BATCH)]
    for enc in encoded[:3]:
        runner.forward(enc)
    start = time.perf_counter()
    for enc in encoded[3:]:
        runner.forward(enc)
    return len(encoded[3:]) * BATCH / (time.perf_counter() - start)


def main():
    """Run interleaved latency and throughput benchmark across A, B, and C."""
    label = sys.argv[1] if len(sys.argv) > 1 else 'run1'

    texts, _ = load_test()
    single_tweets = random.Random(0).sample(texts, WARMUP + N_REQUESTS)
    batch_tweets = random.Random(1).sample(texts, BATCH * 13)

    runners = [r for r, _ in build_variants()]
    rows = []
    for repeat in range(1, REPEATS + 1):
        for runner in runners:
            s = time_single(runner, single_tweets)
            rows.append({
                'variant': runner.name,
                'repeat': repeat,
                'median_ms': s['median_ms'],
                'p95_ms': s['p95_ms'],
                'throughput_tps': time_throughput(runner, batch_tweets),
            })
            print(rows[-1], flush=True)

    os.makedirs('results', exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'results/speed_{label}.csv', index=False)
    for name, g in df.groupby('variant'):
        spread = relative_spread(list(g['median_ms']))
        flag = 'RERUN NEEDED' if spread > 0.15 else 'ok'
        print(name, 'spread of the 3 medians:', round(spread, 3), flag, flush=True)


if __name__ == '__main__':
    main()
