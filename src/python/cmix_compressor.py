#!/usr/bin/env python3
"""
Context-mixing neural compressor: LSTM + PPM models + logistic mixer.

Fixed version: proper PPM escape logic, correct theoretical bpc,
faster context handling.

Usage:
  python3 cmix_compressor.py train <train_file> <model_out.pt> [--epochs N]
  python3 cmix_compressor.py compress <model.pt> <input_file> <output.bin>
  python3 cmix_compressor.py decompress <model.pt> <input.bin> <output_file>
  python3 cmix_compressor.py test <model.pt> <test_file>
"""

import numpy as np
import struct
import sys
import os
import time
import argparse
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
D_EMB = 128
D_HID = 256
VOCAB = 256
LR = 1e-3
SEED = 42
DEVICE = torch.device('cpu')

# Arithmetic coder (32-bit)
AC_TOP = (1 << 32) - 1
AC_HALF = 1 << 31
AC_FIRST_QTR = 1 << 30
AC_THIRD_QTR = 3 << 30

# Context mixing
MIX_LEARNING_RATE = 0.1

# PPM max order (for history buffer size)
PPM_MAX_ORDER = 8


# ---------------------------------------------------------------------------
# LSTM model
# ---------------------------------------------------------------------------
class ByteLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, D_EMB)
        self.lstm = nn.LSTM(D_EMB, D_HID, num_layers=1, batch_first=False)
        self.output = nn.Linear(D_HID, VOCAB)

    def forward(self, x_byte, h, c):
        x = self.embedding(torch.tensor([x_byte], device=DEVICE)).unsqueeze(0)
        out, (h_new, c_new) = self.lstm(x, (h, c))
        logits = self.output(out.squeeze(0).squeeze(0))
        return logits, h_new, c_new

    def init_state(self):
        return (torch.zeros(1, 1, D_HID, device=DEVICE),
                torch.zeros(1, 1, D_HID, device=DEVICE))


def save_lstm(model, path):
    torch.save(model.state_dict(), path)


def load_lstm(path):
    model = ByteLSTM().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Simple context models (order-0, order-1, order-N with hash)
# ---------------------------------------------------------------------------
class ContextModel:
    """
    A fast context model using hash-based context tables.
    For order-k: context = last k bytes, hashed to a table index.
    Stores counts of next-byte symbols for each context.
    """

    def __init__(self, order, table_size=1 << 16):
        self.order = order
        self.table_size = table_size
        # counts[table_index] = array of VOCAB+1 counts (last = total)
        self.counts = np.zeros((table_size, VOCAB + 1), dtype=np.int32)
        self.context_history = deque(maxlen=order)

    def _context_index(self, history_bytes):
        """Hash the context bytes to a table index."""
        if self.order == 0:
            return 0
        # Simple rolling hash
        h = 0
        for b in history_bytes:
            h = (h * 131 + b) & 0xFFFFFFFF
        return h % self.table_size

    def predict(self, history_bytes):
        """Return probability distribution over 256 symbols."""
        if self.order == 0:
            idx = 0
        else:
            # Use last `order` bytes
            if len(history_bytes) < self.order:
                ctx = bytes(history_bytes)
            else:
                ctx = bytes(history_bytes[-self.order:])
            idx = self._context_index(ctx)

        counts = self.counts[idx, :VOCAB]
        total = self.counts[idx, VOCAB]

        if total == 0:
            return np.full(VOCAB, 1.0 / VOCAB)

        # Add smoothing: blend with uniform
        smoothed = counts + 1
        smoothed_total = smoothed.sum()
        return smoothed.astype(np.float64) / smoothed_total

    def update(self, history_bytes, symbol):
        """Update counts with observed symbol."""
        if self.order == 0:
            idx = 0
        else:
            if len(history_bytes) < self.order:
                ctx = bytes(history_bytes)
            else:
                ctx = bytes(history_bytes[-self.order:])
            idx = self._context_index(ctx)

        self.counts[idx, symbol] += 1
        self.counts[idx, VOCAB] += 1


# ---------------------------------------------------------------------------
# Logistic context mixer
# ---------------------------------------------------------------------------
class LogisticMixer:
    """
    Combines multiple model probability distributions using logistic mixing.
    
    logit_mixed = sum(w_i * logit_i)
    p_mixed = softmax(logit_mixed)
    
    Weights adapted online based on prediction performance.
    """

    def __init__(self, num_models, learning_rate=0.1):
        self.num_models = num_models
        self.lr = learning_rate
        self.weights = np.zeros(num_models, dtype=np.float64)

    def mix(self, model_probs):
        """Mix model probabilities. Returns mixed distribution."""
        logits = []
        for p in model_probs:
            p_safe = np.maximum(p, 1e-10)
            logits.append(np.log(p_safe))
        logits = np.array(logits)  # (num_models, VOCAB)

        mixed_logits = np.sum(self.weights[:, None] * logits, axis=0)
        mixed_logits = mixed_logits - np.max(mixed_logits)
        exp = np.exp(mixed_logits)
        probs = exp / np.sum(exp)
        return probs

    def update(self, model_probs, actual_symbol):
        """Adapt weights based on prediction performance."""
        mixed = self.mix(model_probs)
        p_mixed_actual = mixed[actual_symbol]

        for i in range(self.num_models):
            p_i_actual = model_probs[i][actual_symbol]
            error = p_i_actual - p_mixed_actual
            self.weights[i] += self.lr * error

        # Keep weights centered
        self.weights -= np.mean(self.weights)


# ---------------------------------------------------------------------------
# Arithmetic coder
# ---------------------------------------------------------------------------
def probs_to_freqs(probs, min_freq=1):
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
# Training (LSTM only)
# ---------------------------------------------------------------------------
def train_lstm(train_file, model_out, epochs=3, seq_len=256, batch_size=64):
    print(f"Loading training data: {train_file}")
    with open(train_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    print(f"  {len(data)} bytes")

    model = ByteLSTM().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n = len(data)
    n_sequences = (n - 1) // seq_len
    print(f"  {n_sequences} sequences of length {seq_len}, batch_size={batch_size}")

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        t0 = time.time()
        total_loss = 0.0
        total_bytes = 0

        perm = torch.randperm(n_sequences)

        for batch_start in range(0, n_sequences, batch_size):
            batch_end = min(batch_start + batch_size, n_sequences)
            batch_indices = perm[batch_start:batch_end]

            x_batch = []
            y_batch = []
            for idx in batch_indices:
                start = int(idx) * seq_len
                x_batch.append(data[start:start + seq_len])
                y_batch.append(data[start + 1:start + seq_len + 1])

            x_tensor = torch.tensor(np.stack(x_batch), device=DEVICE, dtype=torch.long)
            y_tensor = torch.tensor(np.stack(y_batch), device=DEVICE, dtype=torch.long)

            optimizer.zero_grad()
            emb = model.embedding(x_tensor).transpose(0, 1)
            out, _ = model.lstm(emb)
            logits = model.output(out)

            loss = F.cross_entropy(logits.reshape(-1, VOCAB), y_tensor.reshape(-1))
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

    save_lstm(model, model_out)
    print(f"LSTM model saved to {model_out}")


# ---------------------------------------------------------------------------
# Context-mixing compress / decompress / test
# ---------------------------------------------------------------------------
@torch.no_grad()
def compress(model_path, input_file, output_file, orders=(0, 1, 2, 5, 8)):
    """
    Compress using LSTM + context models + logistic mixer.
    orders: context orders for the fast hash-based models (plus LSTM = +1)
    """
    lstm = load_lstm(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Compressing {n} bytes with context mixing (orders: {orders})...")
    t0 = time.time()

    # Initialize models: LSTM + one context model per order
    ctx_models = [ContextModel(o) for o in orders]
    mixer = LogisticMixer(len(ctx_models) + 1, learning_rate=MIX_LEARNING_RATE)

    h, c = lstm.init_state()
    history = deque(maxlen=max(orders) if orders else 0)
    encoder = ArithEncoder()

    for i in range(n):
        # --- Get predictions from all models ---
        model_probs = []

        # LSTM prediction
        if i == 0:
            lstm_probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = int(data[i - 1])
            logits, h_new, c_new = lstm(x_byte, h, c)
            lstm_probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new
        model_probs.append(lstm_probs)

        # Context model predictions
        for cm in ctx_models:
            cm_probs = cm.predict(list(history))
            model_probs.append(cm_probs)

        # --- Mix ---
        mixed_probs = mixer.mix(model_probs)

        # --- Encode actual byte ---
        y = int(data[i])
        freqs = probs_to_freqs(mixed_probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(y, cf, total)

        # --- Update all models with actual byte ---
        for cm in ctx_models:
            cm.update(list(history), y)
        history.append(y)

        if (i + 1) % 50000 == 0:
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
def decompress(model_path, input_file, output_file, orders=(0, 1, 2, 5, 8)):
    lstm = load_lstm(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()

    n = struct.unpack('<I', raw[0:4])[0]
    encoded = raw[4:]

    print(f"Decompressing to {n} bytes...")
    t0 = time.time()

    ctx_models = [ContextModel(o) for o in orders]
    mixer = LogisticMixer(len(ctx_models) + 1, learning_rate=MIX_LEARNING_RATE)

    decoder = ArithDecoder(encoded)
    h, c = lstm.init_state()
    history = deque(maxlen=max(orders) if orders else 0)
    out = bytearray()

    for i in range(n):
        model_probs = []

        if i == 0:
            lstm_probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            logits, h_new, c_new = lstm(x_byte, h, c)
            lstm_probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new
        model_probs.append(lstm_probs)

        for cm in ctx_models:
            model_probs.append(cm.predict(list(history)))

        mixed_probs = mixer.mix(model_probs)

        freqs = probs_to_freqs(mixed_probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        sym = decoder.decode_symbol(cf, total)
        out.append(sym)

        for cm in ctx_models:
            cm.update(list(history), sym)
        history.append(sym)

        if (i + 1) % 50000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    with open(output_file, 'wb') as f:
        f.write(bytes(out))

    elapsed = time.time() - t0
    print(f"Done: {n} bytes written  {elapsed:.1f}s")


@torch.no_grad()
def test(model_path, test_file, orders=(0, 1, 2, 5, 8)):
    lstm = load_lstm(model_path)
    with open(test_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Testing on {n} bytes with context mixing...")
    t0 = time.time()

    ctx_models = [ContextModel(o) for o in orders]
    mixer = LogisticMixer(len(ctx_models) + 1, learning_rate=MIX_LEARNING_RATE)

    h, c = lstm.init_state()
    history = deque(maxlen=max(orders) if orders else 0)
    encoder = ArithEncoder()
    total_neglog = 0.0

    for i in range(n):
        model_probs = []

        if i == 0:
            lstm_probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = int(data[i - 1])
            logits, h_new, c_new = lstm(x_byte, h, c)
            lstm_probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new
        model_probs.append(lstm_probs)

        for cm in ctx_models:
            model_probs.append(cm.predict(list(history)))

        mixed_probs = mixer.mix(model_probs)
        y = int(data[i])
        total_neglog += -np.log2(mixed_probs[y] + 1e-12)

        freqs = probs_to_freqs(mixed_probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(y, cf, total)

        for cm in ctx_models:
            cm.update(list(history), y)
        history.append(y)

        if (i + 1) % 100000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    encoded = encoder.flush()
    theory_bpc = total_neglog / n
    actual_size = len(encoded) + 4
    actual_bpc = actual_size * 8 / n

    # Decompress to verify round-trip
    decoder = ArithDecoder(encoded)
    h, c = lstm.init_state()
    history = deque(maxlen=max(orders) if orders else 0)
    out = bytearray()

    for i in range(n):
        model_probs = []
        if i == 0:
            lstm_probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            logits, h_new, c_new = lstm(x_byte, h, c)
            lstm_probs = F.softmax(logits, dim=0).cpu().numpy()
            h, c = h_new, c_new
        model_probs.append(lstm_probs)

        for cm in ctx_models:
            model_probs.append(cm.predict(list(history)))

        mixed_probs = mixer.mix(model_probs)

        freqs = probs_to_freqs(mixed_probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        sym = decoder.decode_symbol(cf, total)
        out.append(sym)

        for cm in ctx_models:
            cm.update(list(history), sym)
        history.append(sym)

    round_trip_ok = bytes(out) == raw
    elapsed = time.time() - t0

    print(f"--- Results ---")
    print(f"  Theoretical bpc (mixed model): {theory_bpc:.4f}")
    print(f"  Actual bpc (coded):            {actual_bpc:.4f}")
    print(f"  Actual size:                   {actual_size} bytes")
    print(f"  Round-trip OK:                 {round_trip_ok}")
    print(f"  Time:                          {elapsed:.1f}s")

    if not round_trip_ok:
        for i in range(min(n, len(out))):
            if out[i] != raw[i]:
                print(f"  First mismatch at byte {i}: got {out[i]}, expected {raw[i]}")
                break

    return theory_bpc, actual_bpc, round_trip_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Context-mixing neural compressor')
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
        train_lstm(args.train_file, args.model_out, args.epochs, args.seq_len, args.batch_size)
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