#!/usr/bin/env python3
"""
Export trained LSTM weights to binary for C inference.
"""

import torch
import numpy as np
import sys

sys.path.insert(0, '.')
from cmix_compressor import ByteLSTM, load_lstm, DEVICE, VOCAB, D_EMB, D_HID


def export_model(model_path, out_path):
    model = load_lstm(model_path)
    model.eval()

    with open(out_path, 'wb') as f:
        # Header: magic + dimensions
        f.write(b'RHE1')  # magic
        f.write(np.int32(D_EMB).tobytes())
        f.write(np.int32(D_HID).tobytes())
        f.write(np.int32(VOCAB).tobytes())

        # Embedding: (VOCAB, D_EMB)
        W_e = model.embedding.weight.detach().cpu().numpy().astype(np.float32)
        f.write(W_e.tobytes())

        # LSTM: weight_ih (4*H, E), weight_hh (4*H, H), bias_ih (4*H), bias_hh (4*H)
        # PyTorch LSTM stores: W_ih, W_hh, b_ih, b_hh
        W_ih = model.lstm.weight_ih_l0.detach().cpu().numpy().astype(np.float32)
        W_hh = model.lstm.weight_hh_l0.detach().cpu().numpy().astype(np.float32)
        b_ih = model.lstm.bias_ih_l0.detach().cpu().numpy().astype(np.float32)
        b_hh = model.lstm.bias_hh_l0.detach().cpu().numpy().astype(np.float32)
        f.write(W_ih.tobytes())
        f.write(W_hh.tobytes())
        f.write(b_ih.tobytes())
        f.write(b_hh.tobytes())

        # Output: (VOCAB, H) and (VOCAB,)
        W_hy = model.output.weight.detach().cpu().numpy().astype(np.float32)
        b_y = model.output.bias.detach().cpu().numpy().astype(np.float32)
        f.write(W_hy.tobytes())
        f.write(b_y.tobytes())

    print(f"Model exported to {out_path}")
    print(f"  Embedding: {W_e.shape}")
    print(f"  LSTM W_ih: {W_ih.shape}, W_hh: {W_hh.shape}")
    print(f"  Output W_hy: {W_hy.shape}")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python3 export_model.py <model.pt> <out.bin>")
        sys.exit(1)
    export_model(sys.argv[1], sys.argv[2])