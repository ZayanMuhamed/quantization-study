import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from src.data import load_test  # noqa: E402
from src.metrics import check_thresholds  # noqa: E402


def main():
    """Aggregate accuracy and speed results, plot latency vs F1, and sample flipped tweets."""
    label = sys.argv[1] if len(sys.argv) > 1 else 'run1'
    a, c = 'A_pytorch_fp32', 'C_onnx_int8'

    acc = pd.read_csv('results/accuracy.csv').set_index('variant')
    speed = pd.read_csv(f'results/speed_{label}.csv')
    agg = speed.groupby('variant').agg(
        median_ms=('median_ms', 'median'),
        p95_ms=('p95_ms', 'median'),
        throughput_tps=('throughput_tps', 'median'),
    )
    summary = acc.join(agg)
    summary.to_csv('results/summary.csv')
    print(summary.round(4).to_string())

    speedup = summary.loc[a, 'median_ms'] / summary.loc[c, 'median_ms']
    size_ratio = summary.loc[a, 'size_mb'] / summary.loc[c, 'size_mb']
    f1_drop = (summary.loc[a, 'macro_f1'] - summary.loc[c, 'macro_f1']) * 100
    result = check_thresholds(speedup, size_ratio, f1_drop)
    speed_ok, size_ok, acc_ok = result['speed'], result['size'], result['accuracy']
    verdict = (
        f'speedup {speedup:.2f}x (need at least 1.3): {speed_ok}\n'
        f'size ratio {size_ratio:.2f}x (need at least 1.5): {size_ok}\n'
        f'macro-F1 drop {f1_drop:.2f} points (need at most 1.0): {acc_ok}\n'
        f'speed file used: speed_{label}.csv\n'
    )
    with open('results/verdict.txt', 'w', encoding='utf-8') as f:
        f.write(verdict)
    print(verdict)

    fig, ax = plt.subplots()
    for name, row in summary.iterrows():
        ax.scatter(row['median_ms'], row['macro_f1'])
        ax.annotate(
            name,
            (row['median_ms'], row['macro_f1']),
            textcoords='offset points',
            xytext=(6, 4),
        )
    ax.set_xlabel('median latency, batch size 1 (ms)')
    ax.set_ylabel('test macro-F1')
    ax.set_xlim(0, summary['median_ms'].max() * 1.32)
    ax.margins(y=0.2)
    fig.savefig('results/latency_vs_f1.png', dpi=150, bbox_inches='tight')

    texts, _ = load_test()
    preds = np.load('artifacts/preds.npz')
    with open('artifacts/torch_fp32/config.json', encoding='utf-8') as f:
        id2label = json.load(f)['id2label']
    flipped = np.where(preds[a] != preds[c])[0]
    print(len(flipped), 'tweets changed label between A and C')
    if len(flipped) > 0:
        pick = np.random.RandomState(0).choice(
            flipped, size=min(20, len(flipped)), replace=False
        )
        pd.DataFrame({
            'text': [texts[i] for i in pick],
            'label_A': [id2label[str(preds[a][i])] for i in pick],
            'label_C': [id2label[str(preds[c][i])] for i in pick],
        }).to_csv('results/flipped_tweets.csv', index=False)


if __name__ == '__main__':
    main()
