#!/usr/bin/env python3
"""
Neural compression prototype: byte-level LSTM + forward arithmetic coder.

PyTorch (CPU) implementation. Train a small LSTM next-byte predictor,
then use its probabilities to drive a forward arithmetic coder.

Usage:
  python3 lstm_compressor_torch.py train <train_file> <model_out.pt> [--epochs N]
  python3 lstm_compressor_torch.py compress <model.pt> <input_file> <output.bin>
  python3 lstm_compressor_torch.py decompress <model.pt> <input.bin> <output_file>
  python3 lstm_compressor_torch.py test <model.pt> <test_file>
"""

import numpy as np
import struct
import sys
import os
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Hyperparameters (small, CPU-friendly)
# ---------------------------------------------------------------------------
D_EMB = 128      # embedding dimension
D_HID = 256      # LSTM hidden dimension
VOCAB = 256      # byte alphabet
LR = 1e-3        # learning rate
SEED = 42

DEVICE = torch.device('cpu')
DTYPE = torch.float32

# Arithmetic coder parameters (32-bit)
AC_TOP = (1 << 32) - 1
AC_HALF = 1 << 31
AC_FIRST_QTR = 1 << 30
AC_THIRD_QTR = 3 << 30


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ByteLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, D_EMB)
        self.lstm = nn.LSTM(D_EMB, D_HID, num_layers=1, batch_first=False)
        self.output = nn.Linear(D_HID, VOCAB)

    def forward(self, x_byte, h, c):
        """
        x_byte: int 0-255 (single byte)
        h: (1, 1, D_HID) hidden
        c: (1, 1, D_HID) cell
        Returns: logits (VOCAB,), (h_new, c_new)
        """
        x = self.embedding(torch.tensor([x_byte], device=DEVICE))  # (1, D_EMB)
        x = x.unsqueeze(0)  # (1, 1, D_EMB)
        out, (h_new, c_new) = self.lstm(x, (h, c))
        logits = self.output(out.squeeze(0).squeeze(0))  # (VOCAB,)
        return logits, h_new, c_new

    def init_state(self):
        return (torch.zeros(1, 1, D_HID, device=DEVICE),
                torch.zeros(1, 1, D_HID, device=DEVICE))


def save_model(model, path):
    torch.save(model.state_dict(), path)


def load_model(path):
    model = ByteLSTM().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Arithmetic coder helpers
# ---------------------------------------------------------------------------
def probs_to_freqs(probs, min_freq=1):
    """Convert float probabilities to integer frequencies summing to 65536."""
    freqs = np.round(probs * (65536 - VOCAB * min_freq)).astype(np.int64) + min_freq
    diff = 65536 - freqs.sum()
    if diff != 0:
        idx = int(np.argmax(probs))
        freqs[idx] += diff
    return freqs


def cum_freqs(freqs):
    cf = np.zeros(VOCAB + 1, dtype=np.int64)
    cf[1:] = np.cumsum(freqs)
    return cf


# ---------------------------------------------------------------------------
# Forward arithmetic encoder (bit-based)
# ---------------------------------------------------------------------------
class ArithEncoder:
    def __init__(self):
        self.low = 0
        self.high = AC_TOP
        self.pending_bits = 0
        self.bits = []

    def _emit_bit(self, bit):
        self.bits.append(bit)
        opposite = 1 - bit
        for _ in range(self.pending_bits):
            self.bits.append(opposite)
        self.pending_bits = 0

    def encode(self, symbol, cf, total):
        range_ = self.high - self.low + 1
        self.high = self.low + range_ * int(cf[symbol + 1]) // total - 1
        self.low = self.low + range_ * int(cf[symbol]) // total

        while True:
            if self.high < AC_HALF:
                self._emit_bit(0)
            elif self.low >= AC_HALF:
                self._emit_bit(1)
                self.low -= AC_HALF
                self.high -= AC_HALF
            elif self.low >= AC_FIRST_QTR and self.high < AC_THIRD_QTR:
                self.pending_bits += 1
                self.low -= AC_FIRST_QTR
                self.high -= AC_FIRST_QTR
            else:
                break
            self.low = (self.low * 2) & AC_TOP
            self.high = ((self.high * 2) + 1) & AC_TOP

    def flush(self):
        self.pending_bits += 1
        if self.low < AC_FIRST_QTR:
            self._emit_bit(0)
        else:
            self._emit_bit(1)
        # Pack bits into bytes (MSB first, pad with zeros)
        out = bytearray()
        acc = 0
        nbits = 0
        for b in self.bits:
            acc = (acc << 1) | b
            nbits += 1
            if nbits == 8:
                out.append(acc)
                acc = 0
                nbits = 0
        if nbits > 0:
            acc <<= (8 - nbits)
            out.append(acc)
        return bytes(out)


class ArithDecoder:
    def __init__(self, data):
        self.data = data
        self._byte_idx = 0
        self._bit_pos = 0
        self.value = 0
        for _ in range(32):
            self.value = (self.value << 1) | self._read_bit()
        self.low = 0
        self.high = AC_TOP

    def _read_bit(self):
        if self._byte_idx >= len(self.data):
            return 0
        byte = self.data[self._byte_idx]
        bit = (byte >> (7 - self._bit_pos)) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_idx += 1
        return bit

    def decode_symbol(self, cf, total):
        range_ = self.high - self.low + 1
        cum = ((self.value - self.low + 1) * total - 1) // range_
        symbol = int(np.searchsorted(cf, cum, side='right') - 1)
        symbol = max(0, min(VOCAB - 1, symbol))

        self.high = self.low + range_ * int(cf[symbol + 1]) // total - 1
        self.low = self.low + range_ * int(cf[symbol]) // total

        while True:
            if self.high < AC_HALF:
                pass
            elif self.low >= AC_HALF:
                self.value -= AC_HALF
                self.low -= AC_HALF
                self.high -= AC_HALF
            elif self.low >= AC_FIRST_QTR and self.high < AC_THIRD_QTR:
                self.value -= AC_FIRST_QTR
                self.low -= AC_FIRST_QTR
                self.high -= AC_FIRST_QTR
            else:
                break
            self.low = (self.low * 2) & AC_TOP
            self.high = ((self.high * 2) + 1) & AC_TOP
            self.value = ((self.value * 2) + self._read_bit()) & AC_TOP

        return symbol


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(train_file, model_out, epochs=3, seq_len=256, batch_size=64):
    print(f"Loading training data: {train_file}")
    with open(train_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    print(f"  {len(data)} bytes")

    model = ByteLSTM().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n = len(data)

    # Split data into non-overlapping sequences of seq_len
    n_sequences = (n - 1) // seq_len
    print(f"  {n_sequences} sequences of length {seq_len}, batch_size={batch_size}")

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        t0 = time.time()
        total_loss = 0.0
        total_bytes = 0

        # Shuffle sequence order each epoch
        perm = torch.randperm(n_sequences)

        for batch_start in range(0, n_sequences, batch_size):
            batch_end = min(batch_start + batch_size, n_sequences)
            batch_indices = perm[batch_start:batch_end]

            # Build input and target tensors: (batch, seq_len)
            x_batch = []
            y_batch = []
            for idx in batch_indices:
                start = int(idx) * seq_len
                x_batch.append(data[start:start + seq_len])
                y_batch.append(data[start + 1:start + seq_len + 1])

            x_tensor = torch.tensor(np.stack(x_batch), device=DEVICE, dtype=torch.long)  # (B, L)
            y_tensor = torch.tensor(np.stack(y_batch), device=DEVICE, dtype=torch.long)  # (B, L)

            optimizer.zero_grad()

            # Forward through LSTM over full sequence
            emb = model.embedding(x_tensor)  # (B, L, D_EMB)
            emb = emb.transpose(0, 1)  # (L, B, D_EMB)
            out, (h, c) = model.lstm(emb)  # out: (L, B, D_HID)
            logits = model.output(out)  # (L, B, VOCAB)

            # Cross-entropy over all positions
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB),
                y_tensor.reshape(-1)
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * seq_len * batch_indices.numel()
            total_bytes += seq_len * batch_indices.numel()

            if batch_start % (batch_size * 10) == 0:
                elapsed = time.time() - t0
                avg = total_loss / max(1, total_bytes)
                print(f"  seq {batch_start}/{n_sequences}  loss={avg:.4f} nats = "
                      f"{avg/np.log(2):.4f} bits  {elapsed:.1f}s", flush=True)

        avg_loss = total_loss / max(1, total_bytes)
        print(f"  Epoch {epoch + 1} complete. Avg loss: {avg_loss:.4f} nats = "
              f"{avg_loss/np.log(2):.4f} bits/byte  ({time.time()-t0:.1f}s)")

    save_model(model, model_out)
    print(f"Model saved to {model_out}")


# ---------------------------------------------------------------------------
# Compress / Decompress / Test
# ---------------------------------------------------------------------------
@torch.no_grad()
def compress(model_path, input_file, output_file):
    model = load_model(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Compressing {n} bytes...")
    t0 = time.time()

    # ---- Sequential arithmetic encode (same code path as decompress) ----
    # Must be sequential to guarantee identical frequency tables as decoder.
    # Batched forward pass introduces tiny FP differences that break round-trip
    # after probs_to_freqs() integer rounding.
    h, c = model.init_state()
    encoder = ArithEncoder()

    # Byte 0: uniform prior
    probs = np.full(VOCAB, 1.0 / VOCAB)
    freqs = probs_to_freqs(probs)
    cf = cum_freqs(freqs)
    total = int(cf[VOCAB])
    encoder.encode(int(data[0]), cf, total)

    for i in range(1, n):
        x_byte = int(data[i - 1])
        logits, h_new, c_new = model(x_byte, h, c)
        probs = F.softmax(logits, dim=0).cpu().numpy()
        h, c = h_new, c_new

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(int(data[i]), cf, total)

        if (i + 1) % 100000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    encoded = encoder.flush()

    with open(output_file, 'wb') as f:
        f.write(struct.pack('<I', n))
        f.write(encoded)

    elapsed = time.time() - t0
    total_size = os.path.getsize(output_file)
    ratio = total_size / n
    bpc = total_size * 8 / n
    print(f"Done: {n} -> {total_size} bytes  ratio={ratio:.4f}  bpc={bpc:.4f}  {elapsed:.1f}s")


@torch.no_grad()
def decompress(model_path, input_file, output_file):
    model = load_model(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()

    n = struct.unpack('<I', raw[0:4])[0]
    encoded = raw[4:]

    print(f"Decompressing to {n} bytes...")
    t0 = time.time()

    decoder = ArithDecoder(encoded)
    h, c = model.init_state()
    out = bytearray()

    for i in range(n):
        if i == 0:
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            logits, h_new, c_new = model(x_byte, h, c)
            probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        sym = decoder.decode_symbol(cf, total)
        out.append(sym)

        if (i + 1) % 100000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    with open(output_file, 'wb') as f:
        f.write(bytes(out))

    elapsed = time.time() - t0
    print(f"Done: {n} bytes written  {elapsed:.1f}s")


@torch.no_grad()
def test(model_path, test_file):
    """Compress then decompress, verify round-trip, report bpc."""
    model = load_model(model_path)
    with open(test_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Testing on {n} bytes...")
    t0 = time.time()

    # ---- Sequential arithmetic encode (same code path as decompress) ----
    h, c = model.init_state()
    encoder = ArithEncoder()
    total_neglog = 0.0

    # Byte 0: uniform prior
    probs = np.full(VOCAB, 1.0 / VOCAB)
    total_neglog += -np.log2(1.0 / VOCAB + 1e-12)
    freqs = probs_to_freqs(probs)
    cf = cum_freqs(freqs)
    total = int(cf[VOCAB])
    encoder.encode(int(data[0]), cf, total)

    # Bytes 1..n-1
    for i in range(1, n):
        x_byte = int(data[i - 1])
        logits, h_new, c_new = model(x_byte, h, c)
        probs = F.softmax(logits, dim=0).cpu().numpy()
        h, c = h_new, c_new

        y = int(data[i])
        total_neglog += -np.log2(probs[y] + 1e-12)

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(y, cf, total)

        if (i + 1) % 100000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    encoded = encoder.flush()
    theory_bpc = total_neglog / n
    actual_size = len(encoded) + 4
    actual_bpc = actual_size * 8 / n

    # ---- Sequential decompress to verify round-trip ----
    decoder = ArithDecoder(encoded)
    h, c = model.init_state()
    out = bytearray()

    for i in range(n):
        if i == 0:
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            logits, h_new, c_new = model(x_byte, h, c)
            probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        sym = decoder.decode_symbol(cf, total)
        out.append(sym)

    round_trip_ok = bytes(out) == raw
    elapsed = time.time() - t0

    print(f"--- Results ---")
    print(f"  Theoretical bpc (model): {theory_bpc:.4f}")
    print(f"  Actual bpc (coded):      {actual_bpc:.4f}")
    print(f"  Actual size:             {actual_size} bytes")
    print(f"  Round-trip OK:           {round_trip_ok}")
    print(f"  Time:                    {elapsed:.1f}s")

    if not round_trip_ok:
        for i in range(min(n, len(out))):
            if out[i] != raw[i]:
                print(f"  First mismatch at byte {i}: got {out[i]}, expected {raw[i]}")
                break
        if len(out) != n:
            print(f"  Length mismatch: got {len(out)}, expected {n}")

    return theory_bpc, actual_bpc, round_trip_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Neural compression prototype (PyTorch)')
    sub = parser.add_subparsers(dest='command')

    p_train = sub.add_parser('train')
    p_train.add_argument('train_file')
    p_train.add_argument('model_out')
    p_train.add_argument('--epochs', type=int, default=3)
    p_train.add_argument('--seq-len', type=int, default=256)
    p_train.add_argument('--batch-size', type=int, default=64)

    p_compress = sub.add_parser('compress')
    p_compress.add_argument('model')
    p_compress.add_argument('input')
    p_compress.add_argument('output')

    p_decompress = sub.add_parser('decompress')
    p_decompress.add_argument('model')
    p_decompress.add_argument('input')
    p_decompress.add_argument('output')

    p_test = sub.add_parser('test')
    p_test.add_argument('model')
    p_test.add_argument('test_file')

    args = parser.parse_args()

    if args.command == 'train':
        train(args.train_file, args.model_out, args.epochs, args.seq_len, args.batch_size)
    elif args.command == 'compress':
        compress(args.model, args.input, args.output)
    elif args.command == 'decompress':
        decompress(args.model, args.input, args.output)
    elif args.command == 'test':
        test(args.model, args.test_file)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()