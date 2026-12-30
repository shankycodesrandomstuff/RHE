#!/usr/bin/env python3
"""
Export trained LSTM weights to binary for C inference.

Supports float32 (default) and int8 quantization with per-row (per-output-channel)
scaling for weight matrices, preserving much more precision than per-tensor.

Usage:
  python3 export_model.py <model.pt> <out.bin>          # float32 export
  python3 export_model.py <model.pt> <out.bin> --int8    # int8 quantized export
"""

import torch
import numpy as np
import sys

sys.path.insert(0, '.')
from cmix_compressor import ByteLSTM, load_lstm, DEVICE, VOCAB, D_EMB, D_HID


def quantize_int8_per_tensor(arr):
    """Quantize a numpy array to int8 using per-tensor scaling."""
    max_abs = np.max(np.abs(arr))
    if max_abs == 0:
        return np.zeros_like(arr, dtype=np.int8), 1.0
    scale = max_abs / 127.0
    int8_arr = np.round(arr / scale).astype(np.int8)
    int8_arr = np.clip(int8_arr, -127, 127)
    return int8_arr, scale


def quantize_int8_per_row(arr):
    """Quantize a 2D numpy array to int8 using per-row scaling.
    
    Each row gets its own scale, preserving precision for rows with
    different weight ranges.
    
    Returns (int8_array, scales_array) where float_val[row, col] ≈ int8_val[row, col] * scales[row].
    """
    max_abs = np.max(np.abs(arr), axis=1)
    max_abs = np.maximum(max_abs, 1e-8)  # avoid division by zero
    scales = max_abs / 127.0
    int8_arr = np.round(arr / scales[:, np.newaxis]).astype(np.int8)
    int8_arr = np.clip(int8_arr, -127, 127)
    return int8_arr, scales


def export_model(model_path, out_path, int8=False):
    model = load_lstm(model_path)
    model.eval()

    with open(out_path, 'wb') as f:
        # Header: magic + dimensions + format flag
        f.write(b'RHE1')  # magic
        f.write(np.int32(D_EMB).tobytes())
        f.write(np.int32(D_HID).tobytes())
        f.write(np.int32(VOCAB).tobytes())
        f.write(np.int32(1 if int8 else 0).tobytes())  # format flag: 0=float32, 1=int8

        if int8:
            # Export int8 quantized weights with per-row scales
            # Embedding: (VOCAB, D_EMB) — per-row (one scale per input byte)
            W_e = model.embedding.weight.detach().cpu().numpy().astype(np.float32)
            W_e_q, W_e_scales = quantize_int8_per_row(W_e)
            f.write(W_e_q.tobytes())
            f.write(W_e_scales.astype(np.float32).tobytes())

            # LSTM weights — per-row (one scale per output gate neuron)
            W_ih = model.lstm.weight_ih_l0.detach().cpu().numpy().astype(np.float32)
            W_hh = model.lstm.weight_hh_l0.detach().cpu().numpy().astype(np.float32)
            b_ih = model.lstm.bias_ih_l0.detach().cpu().numpy().astype(np.float32)
            b_hh = model.lstm.bias_hh_l0.detach().cpu().numpy().astype(np.float32)

            W_ih_q, W_ih_scales = quantize_int8_per_row(W_ih)
            W_hh_q, W_hh_scales = quantize_int8_per_row(W_hh)
            b_ih_q, b_ih_scale = quantize_int8_per_tensor(b_ih)
            b_hh_q, b_hh_scale = quantize_int8_per_tensor(b_hh)

            f.write(W_ih_q.tobytes())
            f.write(W_hh_q.tobytes())
            f.write(b_ih_q.tobytes())
            f.write(b_hh_q.tobytes())
            f.write(W_ih_scales.astype(np.float32).tobytes())
            f.write(W_hh_scales.astype(np.float32).tobytes())
            f.write(np.float32(b_ih_scale).tobytes())
            f.write(np.float32(b_hh_scale).tobytes())

            # Output: (VOCAB, H) — per-row (one scale per output byte)
            W_hy = model.output.weight.detach().cpu().numpy().astype(np.float32)
            b_y = model.output.bias.detach().cpu().numpy().astype(np.float32)
            W_hy_q, W_hy_scales = quantize_int8_per_row(W_hy)
            b_y_q, b_y_scale = quantize_int8_per_tensor(b_y)

            f.write(W_hy_q.tobytes())
            f.write(b_y_q.tobytes())
            f.write(W_hy_scales.astype(np.float32).tobytes())
            f.write(np.float32(b_y_scale).tobytes())
        else:
            # Export float32 weights
            W_e = model.embedding.weight.detach().cpu().numpy().astype(np.float32)
            f.write(W_e.tobytes())

            W_ih = model.lstm.weight_ih_l0.detach().cpu().numpy().astype(np.float32)
            W_hh = model.lstm.weight_hh_l0.detach().cpu().numpy().astype(np.float32)
            b_ih = model.lstm.bias_ih_l0.detach().cpu().numpy().astype(np.float32)
            b_hh = model.lstm.bias_hh_l0.detach().cpu().numpy().astype(np.float32)
            f.write(W_ih.tobytes())
            f.write(W_hh.tobytes())
            f.write(b_ih.tobytes())
            f.write(b_hh.tobytes())

            W_hy = model.output.weight.detach().cpu().numpy().astype(np.float32)
            b_y = model.output.bias.detach().cpu().numpy().astype(np.float32)
            f.write(W_hy.tobytes())
            f.write(b_y.tobytes())

    print(f"Model exported to {out_path} (int8={int8})")
    print(f"  Embedding: ({VOCAB}, {D_EMB})")
    print(f"  LSTM W_ih: ({4 * D_HID}, {D_EMB}), W_hh: ({4 * D_HID}, {D_HID})")
    print(f"  Output W_hy: ({VOCAB}, {D_HID})")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python3 export_model.py <model.pt> <out.bin> [--int8]")
        sys.exit(1)
    int8 = '--int8' in sys.argv
    export_model(sys.argv[1], sys.argv[2], int8=int8)