import os

from onnxruntime.quantization import quantize_dynamic

from src.util import file_size_mb

SRC = 'artifacts/onnx_fp32/model.onnx'
DST = 'artifacts/onnx_int8/model.onnx'


def main():
    """Quantize the fp32 ONNX model dynamically to int8."""
    os.makedirs('artifacts/onnx_int8', exist_ok=True)
    quantize_dynamic(SRC, DST)
    print('fp32 MB:', file_size_mb([SRC]), 'int8 MB:', file_size_mb([DST]))


if __name__ == '__main__':
    main()
