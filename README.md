# Quantization Study: DistilBERT Tweet Sentiment on CPU

Measuring what int8 dynamic quantization with ONNX Runtime does to the single-tweet latency, batch throughput, model file size, and macro-F1 of a fine-tuned DistilBERT tweet-sentiment classifier on a laptop CPU (`AMD Ryzen 7 7840HS w/ Radeon 780M Graphics`).

**Question:** Does int8 dynamic quantization with ONNX Runtime beat all three pre-registered thresholds compared with PyTorch fp32 on this CPU?

Pre-registered pass thresholds (fixed before running any evaluation or benchmark):
- **Speed:** median batch-size-1 forward-pass latency at least **1.3x** faster than `A_pytorch_fp32`
- **Size:** model weight file size at least **1.5x** smaller than `A_pytorch_fp32`
- **Accuracy:** TweetEval sentiment test macro-F1 drop of at most **1.0** point (absolute)

---

## Hardware and Library Versions

From [`results/hardware.txt`](results/hardware.txt):
- **CPU:** `AMD Ryzen 7 7840HS w/ Radeon 780M Graphics` (16 logical CPUs)
- **RAM:** `15.29 GiB` usable
- **OS:** `Windows-11-10.0.26300-SP0`
- **Power:** Plugged in (`ACLineStatus=1`)
- **Python:** `3.12.10`
- **Libraries:** `torch 2.15.0+cpu`, `transformers 4.57.6`, `onnxruntime 1.32.0`, `optimum-onnx 0.1.0`, `optimum 2.1.0`

---

## Method

- **Model:** Public Hugging Face checkpoint [`Ido-shraga/distilbert-base-tweeteval-sentiment`](https://huggingface.co/Ido-shraga/distilbert-base-tweeteval-sentiment) (`distilbert`, 3 labels: `negative`, `neutral`, `positive`), used as a public DistilBERT stand-in.
- **Dataset:** `cardiffnlp/tweet_eval` (`sentiment` configuration, `test` split — `12,284` tweets).
- **Variants:**
  - `A_pytorch_fp32`: PyTorch fp32 (`model.safetensors`, `eval()`, `torch.inference_mode()`).
  - `B_onnx_fp32`: ONNX Runtime fp32 exported via `optimum-cli export onnx` (`CPUExecutionProvider`).
  - `C_onnx_int8`: ONNX Runtime int8 dynamic quantization via `onnxruntime.quantization.quantize_dynamic` with default settings.
- **Controlled settings:** All variants ran on CPU with `4` threads (`torch.set_num_threads(4)`, ONNX Runtime `intra_op_num_threads=4`, `inter_op_num_threads=1`) and `max_length=128` (`truncation=True, padding=True`).
- **Accuracy & agreement:** Full `12,284`-tweet test split scored at batch size `64` in [`scripts/evaluate.py`](scripts/evaluate.py). Export sanity gate: `B_onnx_fp32` must agree with `A_pytorch_fp32` on at least `99.9%` of tweets before benchmarking speed.
- **Latency & throughput (`scripts/benchmark.py`):**
  - Timing covers the **forward pass only** (tokenization is prepared beforehand and excluded, since it is identical across variants).
  - **Single-tweet latency (batch size 1):** `20` warm-up requests followed by `200` timed requests (`time.perf_counter()`), sampled via `random.Random(0).sample(texts, 220)`.
  - **Throughput (batch size 32):** `3` warm-up batches followed by `10` timed batches (`320` tweets), sampled via `random.Random(1).sample(texts, 416)`.
  - **Repeats & rerun rule:** All three variants were run interleaved (`A -> B -> C`) for `3` repeats. Any run where `relative_spread = (max - min) / median > 0.15` triggers one rerun (`run2`), keeping both files.

---

## Results

On `AMD Ryzen 7 7840HS w/ Radeon 780M Graphics` (4 CPU threads, `results/speed_run2.csv` + `results/accuracy.csv` -> [`results/summary.csv`](results/summary.csv)):

| variant | macro_f1 | accuracy | agreement_vs_A | size_mb | median_ms | p95_ms | throughput_tps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_pytorch_fp32` | 0.6877 | 0.6888 | 1.0000 | 267.8356 | 35.3000 | 44.0974 | 36.2126 |
| `B_onnx_fp32` | 0.6877 | 0.6888 | 1.0000 | 267.9352 | 16.5511 | 22.4551 | 49.3023 |
| `C_onnx_int8` | 0.6869 | 0.6888 | 0.9243 | 67.3490 | 6.1347 | 8.4218 | 149.0791 |

![Latency vs Macro-F1](results/latency_vs_f1.png)

### Verdict ([`results/verdict.txt`](results/verdict.txt))

- **PASS — Speed:** `5.75x` faster median batch-1 latency (`35.30 ms` → `6.13 ms` on `AMD Ryzen 7 7840HS`; threshold ≥ `1.3x`)
- **PASS — Size:** `3.98x` smaller model file (`267.84 MB` → `67.35 MB`; threshold ≥ `1.5x`)
- **PASS — Accuracy:** `0.08` point macro-F1 drop (`0.6877` → `0.6869`, accuracy unchanged at `0.6888`; threshold ≤ `1.0` point)

Note: Simply switching from PyTorch fp32 (`A`) to ONNX Runtime fp32 (`B`) already yielded a `2.13x` latency speedup (`35.30 ms` → `16.55 ms`) with `100.0%` prediction agreement (`1.0000`); int8 dynamic quantization (`C`) added another `2.70x` latency speedup (`16.55 ms` → `6.13 ms`), `3.02x` higher batch-32 throughput (`49.30` → `149.08` tweets/s), and `3.98x` size reduction. No quantization fallback variants were needed.

---

## What the Flipped Tweets Showed

`930` of `12,284` tweets (`7.57%`) changed predicted label between `A_pytorch_fp32` and `C_onnx_int8` (`agreement_vs_A = 0.9243`). Inspecting all `930` transitions and the `20`-tweet sample in [`results/flipped_tweets.csv`](results/flipped_tweets.csv):

1. **Nearly all flips involve `neutral`:** `912` of `930` (`98.1%`) transition to or from `neutral` (`negative -> neutral`: `397`, `positive -> neutral`: `238`, `neutral -> negative`: `156`, `neutral -> positive`: `121`). Direct polarity reversals between `negative` and `positive` are rare (`18` total: `11` `negative -> positive`, `7` `positive -> negative`).
2. **Net shift toward `neutral`:** `635` of `930` (`68.3%`) move from `negative` or `positive` into `neutral` (and `12` of `20` in the sampled CSV).
3. **Borderline political and news tweets dominate:** Many sampled flips are political commentary, news headlines, or hashtag-heavy tweets (e.g., `#Trump`, `#Rigged`, `#thankyouobama`, Medicare/oil/Brexit posts) where class boundaries are subtle.
4. **Sarcasm, mixed sentiment, and emoji-heavy tweets:** Tweets with mixed signals or irony (e.g., `😃😃😃🙃🙃🙃`, `🙃`, `lol`, `"Even after the 4th time watching #FantasticBeasts, I still teared up... Such a cry baby 😭"`) appear in the flipped sample — uncased DistilBERT WordPiece drops unknown emojis to `[UNK]`, leaving borderline text logits sensitive to int8 rounding.

---

## Honest Limits

- **Single CPU, single model, English tweets:** Measured only on one laptop CPU (`AMD Ryzen 7 7840HS`, Windows 11, 4 threads), one DistilBERT checkpoint (`Ido-shraga/distilbert-base-tweeteval-sentiment`, used as a public stand-in), and English tweets (`cardiffnlp/tweet_eval` sentiment). Speedups depend heavily on CPU ISA support and runtime kernels.
- **Tokenization excluded from latency:** Timing covers `forward()` only; end-to-end API latency would add Hugging Face WordPiece tokenization overhead identically to all three variants.
- **Timing noise and rerun details:**
  - In [`results/speed_run1.csv`](results/speed_run1.csv), all three variants exceeded the `0.15` relative-spread gate (`A`: `0.179`, `B`: `0.211`, `C`: `0.168`), so a full rerun was performed per the pre-registered protocol.
  - In [`results/speed_run2.csv`](results/speed_run2.csv) (used for `summary.csv` and `verdict.txt`), `A` (`0.048`) and `B` (`0.019`) were stable, while `C_onnx_int8` still had relative spread `0.164` (`5.52`, `6.13`, `6.52 ms` — a `1.00 ms` range at ~`6 ms` latency scale on a desktop OS). Both CSVs are kept in `results/`.

---

## How to Reproduce

Run all commands from the `quantization-study/` directory with the virtual environment active:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m pytest -v
python -m scripts.save_model
optimum-cli export onnx --model artifacts/torch_fp32 --task text-classification artifacts/onnx_fp32
python -m scripts.quantize

python -m scripts.evaluate
python -m scripts.benchmark run1
# If any variant spread > 0.15, rerun as run2 and pass run2 to report:
python -m scripts.benchmark run2
python -m scripts.report run2
```
