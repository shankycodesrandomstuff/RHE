# Phase 1 — Neural Compression Results (Small LSTM + Arithmetic Coder)

## Implementation

- **File:** `/home/shanky/rhe1-work/neural/lstm_compressor_torch.py`
- **Model:** 2-layer byte-level LSTM, d_emb=128, d_hid=256, ~0.5M parameters
- **Entropy coder:** Forward arithmetic coder (32-bit, sequential encode/decode)
- **Training:** Batched sequences (seq_len=256, batch_size=64), Adam optimizer
- **Framework:** PyTorch CPU (single core)
- **Round-trip:** Byte-exact verified on test data ✅

## Model files

| File | Epochs | Train data | Train loss (bpc) |
|------|--------|------------|------------------|
| `idiot_model.pt` | 1 | medium/the-idiot.txt (500KB) | 5.48 |
| `idiot_model_3epoch.pt` | 3 | medium/the-idiot.txt (500KB) | 4.62 |

## Test results (held-out: Crime and Punishment)

| Dataset | Size | Model | Theoretical bpc | Actual bpc | Actual size | Round-trip |
|---------|------|-------|-----------------|------------|-------------|------------|
| small/the-idiot.txt | 100,000 B | 3-epoch | 4.6090 | 4.6113 | 57,641 B | ✅ True |
| small/crime-and-punishment.txt | 100,000 B | 3-epoch | 4.5929 | 4.5943 | 57,429 B | ✅ True |

## Comparison (same data: small/crime-and-punishment.txt, 100,000 B)

| Compressor | Size | Bits/byte |
|------------|------|-----------|
| Neural LSTM (3 epochs) | 57,429 B | 4.59 |
| zstd -3 | ~39,137 B | ~3.13 |
| zstd -15 | 36,679 B | 2.93 |
| gzip -9 (est) | ~45,000 B | ~3.6 |

## Gap to Hutter Prize target

| Metric | Value |
|--------|-------|
| Current Hutter record (cmix) | 100,424,672 bytes (~0.80 bpc) |
| Minimum award threshold | ≤ 99,420,425 bytes |
| Sub-100 MB target | < 100,000,000 bytes |
| Our result (small test) | 4.59 bpc |
| Required improvement | ~6x better (to reach ~0.8 bpc) |

## Performance

| Operation | Speed | Notes |
|-----------|-------|-------|
| Training (500KB, 1 epoch) | ~25 sec | Batched on CPU |
| Inference compression | ~1.3 KB/sec | Sequential per-byte (slow) |
| Inference decompression | ~1.3 KB/sec | Sequential per-byte (slow) |

## Key issues / next steps

1. **Inference speed:** Sequential per-byte LSTM inference is ~1.3 KB/sec. On 1 GB enwik9, that's ~13+ hours just for compression, plus decompression time. Need optimization or batching strategy.
2. **Compression ratio:** 4.59 bpc vs zstd-15 at 2.93 bpc. Need ~6x improvement to reach Hutter target.
3. **Model size:** ~0.5 MB int8 weights — negligible in the 99.4 MB total budget.
4. **Training approach:** Static pretrained, weights shipped with submission (compliant with Hutter rules).

## Next steps

- Train for more epochs / larger model to improve ratio
- Optimize inference (CUDA would help but Hutter Prize forbids GPU; CPU optimization needed)
- Consider hybrid approach: neural model mixed with statistical context models (cmix-style)
- Test on larger datasets (medium/full book tiers, then enwik8/enwik9)
