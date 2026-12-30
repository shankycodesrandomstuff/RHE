#!/usr/bin/env python3
"""
Neural compression prototype: byte-level LSTM + forward arithmetic coder.

Pure numpy (no PyTorch/TensorFlow dependency).

Pipeline:
  Train LSTM on corpus A -> freeze weights -> use model probabilities to
  drive a forward arithmetic coder on corpus B -> decode with same model
  (running forward, same as encoder) -> verify byte-exact round trip.

Usage:
  python3 lstm_compressor.py train <train_file> <model_out.npz> [--epochs N]
  python3 lstm_compressor.py compress <model.npz> <input_file> <output.bin>
  python3 lstm_compressor.py decompress <model.npz> <input.bin> <output_file>
  python3 lstm_compressor.py test <model.npz> <test_file>
"""

import numpy as np
import struct
import sys
import os
import time
import argparse

# ---------------------------------------------------------------------------
# Hyperparameters (small, CPU-friendly)
# ---------------------------------------------------------------------------
D_EMB = 128      # embedding dimension
D_HID = 256      # LSTM hidden dimension
VOCAB = 256      # byte alphabet
BPTT = 128       # truncated backprop-through-time window
LR = 1e-3        # learning rate
SEED = 42

# Arithmetic coder parameters (32-bit)
AC_PRECISION = 32
AC_TOP = (1 << 32) - 1
AC_HALF = 1 << 31
AC_FIRST_QTR = 1 << 30
AC_THIRD_QTR = 3 << 30
AC_MIN_RANGE = 1 << 16  # renormalize when range gets this small


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def softmax(logits):
    logits = logits - np.max(logits)
    e = np.exp(logits)
    return e / np.sum(e)


def xavier_init(fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, (fan_in, fan_out))


# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
def init_params():
    p = {}
    p['W_e'] = xavier_init(VOCAB, D_EMB)          # (256, D_EMB)
    p['W_xh'] = xavier_init(D_EMB, 4 * D_HID)     # (D_EMB, 4*D_HID)
    p['W_hh'] = xavier_init(D_HID, 4 * D_HID)     # (D_HID, 4*D_HID)
    p['b_h'] = np.zeros(4 * D_HID)
    p['W_hy'] = xavier_init(D_HID, VOCAB)         # (D_HID, 256)
    p['b_y'] = np.zeros(VOCAB)
    return p


def save_params(path, p):
    np.savez(path, **p)


def load_params(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------
# LSTM forward (single step, single layer)
# ---------------------------------------------------------------------------
def lstm_step(x_byte, h, c, p):
    x = p['W_e'][x_byte]                          # (D_EMB,)

    gates = p['W_xh'].T @ x + p['W_hh'].T @ h + p['b_h']  # (4*D_HID,)
    d = D_HID
    i = sigmoid(gates[0:d])
    f = sigmoid(gates[d:2*d])
    g = np.tanh(gates[2*d:3*d])
    o = sigmoid(gates[3*d:4*d])

    c_new = f * c + i * g
    h_new = o * np.tanh(c_new)

    logits = p['W_hy'].T @ h_new + p['b_y']       # (VOCAB,)

    cache = {
        'x': x, 'i': i, 'f': f, 'g': g, 'o': o,
        'c_new': c_new, 'h_new': h_new, 'gates': gates,
        'h_prev': h, 'c_prev': c, 'x_byte': x_byte,
    }
    return h_new, c_new, logits, cache


# ---------------------------------------------------------------------------
# LSTM backward (single step)
# ---------------------------------------------------------------------------
def lstm_backward(dlogits, cache, p, dh_next, dc_next):
    x = cache['x']; i = cache['i']; f = cache['f']; g = cache['g']; o = cache['o']
    c_new = cache['c_new']; h_new = cache['h_new']; gates = cache['gates']
    h_prev = cache['h_prev']; c_prev = cache['c_prev']
    d = D_HID

    # Output layer
    dW_hy = np.outer(h_new, dlogits)
    db_y = dlogits.copy()

    # Back into h_new
    dh = p['W_hy'] @ dlogits + dh_next
    dc = o * (1.0 - np.tanh(c_new) ** 2) * dh + dc_next

    # Gate gradients
    do = dh * np.tanh(c_new)
    di = dc * g
    df = dc * c_prev
    dg = dc * i

    dgates = np.zeros(4 * d)
    dgates[0:d]     = di * i * (1.0 - i)
    dgates[d:2*d]   = df * f * (1.0 - f)
    dgates[2*d:3*d] = dg * (1.0 - g ** 2)
    dgates[3*d:4*d] = do * o * (1.0 - o)

    dW_xh = np.outer(x, dgates)
    dW_hh = np.outer(h_prev, dgates)
    db_h = dgates.copy()

    dx = p['W_xh'] @ dgates                       # gradient into embedding

    dh_prev = p['W_hh'] @ dgates
    dc_prev = dc * f

    grads = {
        'dW_hy': dW_hy, 'db_y': db_y,
        'dW_xh': dW_xh, 'dW_hh': dW_hh, 'db_h': db_h,
        'dx': dx, 'x_byte': cache['x_byte'],
    }
    return grads, dh_prev, dc_prev


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(train_file, model_out, epochs=3):
    print(f"Loading training data: {train_file}")
    with open(train_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    print(f"  {len(data)} bytes")

    p = init_params()
    n = len(data)

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        t0 = time.time()
        total_loss = 0.0
        total_bytes = 0

        h = np.zeros(D_HID)
        c = np.zeros(D_HID)
        acc = {k: np.zeros_like(v) for k, v in p.items()}

        for i in range(0, n - 1, BPTT):
            chunk_end = min(i + BPTT, n - 1)
            caches = []
            logits_list = []
            targets = []

            h_chunk = h.copy()
            c_chunk = c.copy()

            # Forward
            for j in range(i, chunk_end):
                x_byte = int(data[j])
                y_byte = int(data[j + 1])
                h_chunk, c_chunk, logits, cache = lstm_step(x_byte, h_chunk, c_chunk, p)
                caches.append(cache)
                logits_list.append(logits)
                targets.append(y_byte)

            # Backward (reverse)
            dh_next = np.zeros(D_HID)
            dc_next = np.zeros(D_HID)
            chunk_loss = 0.0

            for j in range(len(caches) - 1, -1, -1):
                logits = logits_list[j]
                y = targets[j]

                probs = softmax(logits)
                dlogits = probs.copy()
                dlogits[y] -= 1.0
                chunk_loss += -np.log(probs[y] + 1e-12)

                grads, dh_next, dc_next = lstm_backward(
                    dlogits, caches[j], p, dh_next, dc_next
                )

                acc['W_hy'] += grads['dW_hy']
                acc['b_y'] += grads['db_y']
                acc['W_xh'] += grads['dW_xh']
                acc['W_hh'] += grads['dW_hh']
                acc['b_h'] += grads['db_h']
                acc['W_e'][grads['x_byte']] += grads['dx']

            # SGD update
            lr = LR / max(1, (chunk_end - i))
            for key in p:
                p[key] -= lr * acc[key]
                acc[key].fill(0.0)

            total_loss += chunk_loss
            total_bytes += (chunk_end - i)
            h = h_chunk
            c = c_chunk

            if (i // BPTT) % 20 == 0:
                elapsed = time.time() - t0
                print(f"  byte {i}/{n}  chunk_loss={chunk_loss/(chunk_end-i):.4f} nats  "
                      f"{elapsed:.1f}s", flush=True)

        avg_loss = total_loss / total_bytes
        print(f"  Epoch {epoch + 1} complete. Avg loss: {avg_loss:.4f} nats = "
              f"{avg_loss/np.log(2):.4f} bits/byte  ({time.time()-t0:.1f}s)")

    save_params(model_out, p)
    print(f"Model saved to {model_out}")


# ---------------------------------------------------------------------------
# Forward arithmetic coder
# ---------------------------------------------------------------------------
class ArithEncoder:
    def __init__(self):
        self.low = 0
        self.high = AC_TOP
        self.pending_bits = 0   # arithmetic coding: pending opposite bits
        self.bits = []          # collected output bits (0/1 ints)

    def _emit_bit(self, bit):
        self.bits.append(bit)
        # Output all pending bits as the opposite of `bit`
        opposite = 1 - bit
        for _ in range(self.pending_bits):
            self.bits.append(opposite)
        self.pending_bits = 0

    def encode(self, symbol, cf, total):
        range_ = self.high - self.low + 1
        self.high = self.low + range_ * cf[symbol + 1] // total - 1
        self.low = self.low + range_ * cf[symbol] // total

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
        # Output one final disambiguation bit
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
        # Read first 32 bits into value (MSB first, bit by bit)
        for _ in range(32):
            self.value = (self.value << 1) | self._read_bit()
        self.low = 0
        self.high = AC_TOP

    def decode_symbol(self, cf, total):
        range_ = self.high - self.low + 1
        cum = ((self.value - self.low + 1) * total - 1) // range_
        # Find symbol: largest s such that cf[s] <= cum
        symbol = int(np.searchsorted(cf, cum, side='right') - 1)
        symbol = max(0, min(VOCAB - 1, symbol))

        self.high = self.low + range_ * cf[symbol + 1] // total - 1
        self.low = self.low + range_ * cf[symbol] // total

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

    def _read_bit(self):
        # Read bits MSB-first from data, tracking position
        if not hasattr(self, '_bit_pos'):
            self._bit_pos = 0
            self._byte_idx = 0
        if self._byte_idx >= len(self.data):
            return 0
        byte = self.data[self._byte_idx]
        bit = (byte >> (7 - self._bit_pos)) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_idx += 1
        return bit


# ---------------------------------------------------------------------------
# Compress / Decompress
# ---------------------------------------------------------------------------
def compress(model_path, input_file, output_file):
    p = load_params(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Compressing {n} bytes...")
    t0 = time.time()

    h = np.zeros(D_HID)
    c = np.zeros(D_HID)
    encoder = ArithEncoder()

    # Encode every byte including byte 0 (with a start-of-stream prior)
    # For byte 0, use uniform prior
    for i in range(n):
        if i == 0:
            # Uniform prior for first byte
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = int(data[i - 1])
            h, c, logits, _ = lstm_step(x_byte, h, c, p)
            probs = softmax(logits)

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(int(data[i]), cf, total)

        if (i + 1) % 100000 == 0:
            print(f"  byte {i+1}/{n}", flush=True)

    encoded = encoder.flush()

    # File format:
    #   [4 bytes: original length, LE]
    #   [N bytes: arithmetic encoded stream]
    with open(output_file, 'wb') as f:
        f.write(struct.pack('<I', n))
        f.write(encoded)

    elapsed = time.time() - t0
    total_size = os.path.getsize(output_file)
    ratio = total_size / n
    bpc = total_size * 8 / n
    print(f"Done: {n} -> {total_size} bytes  ratio={ratio:.4f}  bpc={bpc:.4f}  {elapsed:.1f}s")


def decompress(model_path, input_file, output_file):
    p = load_params(model_path)
    with open(input_file, 'rb') as f:
        raw = f.read()

    n = struct.unpack('<I', raw[0:4])[0]
    encoded = raw[4:]

    print(f"Decompressing to {n} bytes...")
    t0 = time.time()

    decoder = ArithDecoder(encoded)
    h = np.zeros(D_HID)
    c = np.zeros(D_HID)
    out = bytearray()

    for i in range(n):
        if i == 0:
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            h, c, logits, _ = lstm_step(x_byte, h, c, p)
            probs = softmax(logits)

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


def test(model_path, test_file):
    """Compress then decompress, verify round-trip, report bpc."""
    p = load_params(model_path)
    with open(test_file, 'rb') as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
    n = len(data)

    print(f"Testing on {n} bytes...")
    t0 = time.time()

    h = np.zeros(D_HID)
    c = np.zeros(D_HID)
    encoder = ArithEncoder()

    total_neglog = 0.0  # theoretical bits (negative log probability)

    for i in range(n):
        if i == 0:
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = int(data[i - 1])
            h, c, logits, _ = lstm_step(x_byte, h, c, p)
            probs = softmax(logits)

        y = int(data[i])
        total_neglog += -np.log2(probs[y] + 1e-12)

        freqs = probs_to_freqs(probs)
        cf = cum_freqs(freqs)
        total = int(cf[VOCAB])
        encoder.encode(y, cf, total)

    encoded = encoder.flush()

    # Theoretical bits per byte
    theory_bpc = total_neglog / n
    actual_size = len(encoded) + 4  # +4 for length header
    actual_bpc = actual_size * 8 / n

    # Decompress to verify round-trip
    decoder = ArithDecoder(encoded)
    h = np.zeros(D_HID)
    c = np.zeros(D_HID)
    out = bytearray()

    for i in range(n):
        if i == 0:
            probs = np.full(VOCAB, 1.0 / VOCAB)
        else:
            x_byte = out[i - 1]
            h, c, logits, _ = lstm_step(x_byte, h, c, p)
            probs = softmax(logits)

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
        # Find first mismatch
        for i in range(min(n, len(out))):
            if out[i] != raw[i]:
                print(f"  First mismatch at byte {i}: got {out[i]}, expected {raw[i]}")
                break
        if len(out) != n:
            print(f"  Length mismatch: got {len(out)}, expected {n}")

    return theory_bpc, actual_bpc, round_trip_ok


# ---------------------------------------------------------------------------
# Helper functions (used by both train and compress)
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Neural compression prototype')
    sub = parser.add_subparsers(dest='command')

    p_train = sub.add_parser('train')
    p_train.add_argument('train_file')
    p_train.add_argument('model_out')
    p_train.add_argument('--epochs', type=int, default=3)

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
        train(args.train_file, args.model_out, args.epochs)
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