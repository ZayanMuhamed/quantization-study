import os

import numpy as np
import pandas as pd

from src.data import load_test
from src.metrics import accuracy, agreement, macro_f1
from src.runners import build_variants, predict_labels
from src.util import file_size_mb


def main():
    """Evaluate A, B, and C on TweetEval sentiment test split and save predictions."""
    texts, y = load_test()
    variants = build_variants()

    preds = {}
    for runner, _ in variants:
        print('scoring', runner.name)
        preds[runner.name] = predict_labels(runner, texts)

    base = preds['A_pytorch_fp32']
    rows = []
    for runner, files in variants:
        p = preds[runner.name]
        rows.append({
            'variant': runner.name,
            'macro_f1': macro_f1(y, p),
            'accuracy': accuracy(y, p),
            'agreement_vs_A': agreement(base, p),
            'size_mb': file_size_mb(files),
        })

    os.makedirs('results', exist_ok=True)
    os.makedirs('artifacts', exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv('results/accuracy.csv', index=False)
    np.savez('artifacts/preds.npz', **preds)
    print(df.to_string(index=False))

    assert agreement(base, preds['B_onnx_fp32']) >= 0.999, (
        'ONNX fp32 disagrees with PyTorch on more than 0.1% of tweets: '
        'export problem, stop and debug before measuring speed'
    )


if __name__ == '__main__':
    main()
