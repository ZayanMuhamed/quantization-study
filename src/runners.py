import os

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.util import batches

THREADS = 4
MAX_LEN = 128
MODEL_DIR = 'artifacts/torch_fp32'
KEEP = ('input_ids', 'attention_mask')


def _encode_texts(tok, texts, allowed_keys):
    """Tokenize texts with fixed truncation/padding and keep allowed int64 inputs."""
    enc = tok(
        texts,
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors='np',
    )
    return {k: v.astype(np.int64) for k, v in enc.items() if k in allowed_keys}


class TorchRunner:
    """CPU inference runner backed by a PyTorch Transformers checkpoint."""

    def __init__(self, name, model_dir):
        torch.set_num_threads(THREADS)
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    def encode(self, texts):
        return _encode_texts(self.tok, texts, KEEP)

    def forward(self, enc):
        with torch.inference_mode():
            out = self.model(**{k: torch.from_numpy(v) for k, v in enc.items()})
        return out.logits.numpy()


class OrtRunner:
    """CPU inference runner backed by an ONNX Runtime session."""

    def __init__(self, name, onnx_path, tokenizer_dir):
        self.name = name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            onnx_path, opts, providers=['CPUExecutionProvider']
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def encode(self, texts):
        return _encode_texts(self.tok, texts, self.input_names)

    def forward(self, enc):
        return self.session.run(None, enc)[0]


def predict_labels(runner, texts, batch_size=64):
    """Score texts in batches and return predicted integer labels in input order."""
    out = []
    for chunk in batches(texts, batch_size):
        out.append(runner.forward(runner.encode(chunk)).argmax(axis=-1))
    return np.concatenate(out)


def _weights(path):
    """Return existing ONNX model and optional external data file paths."""
    return [p for p in (path, path + '.data') if os.path.exists(p)]


def build_variants():
    """Instantiate the three study model variants A, B, and C with weight paths."""
    onnx_b = 'artifacts/onnx_fp32/model.onnx'
    onnx_c = 'artifacts/onnx_int8/model.onnx'
    return [
        (
            TorchRunner('A_pytorch_fp32', MODEL_DIR),
            [os.path.join(MODEL_DIR, 'model.safetensors')],
        ),
        (OrtRunner('B_onnx_fp32', onnx_b, MODEL_DIR), _weights(onnx_b)),
        (OrtRunner('C_onnx_int8', onnx_c, MODEL_DIR), _weights(onnx_c)),
    ]
