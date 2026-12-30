# Phase 0 — Baseline & Measurement Results

Corpus: enwik9 (exactly 1,000,000,000 bytes)  
SHA-256: `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`  
System: Intel i3-1115G4 @ 3.00GHz, 4 cores (2c/4t), 7.5 GB RAM, Linux 6.19.10, gcc 16.2.1  
Method: Median of 3 runs, single-thread, round-trip verified with `cmp`

## Results

| Compressor | Size (bytes) | Ratio | Bits/byte | Compress time |
|------------|-------------|-------|-----------|---------------|
| Raw (uncompressed) | 1,000,000,000 | 1.0000 | 8.0000 | — |
| gzip (default) | 323,742,882 | 0.3237 | 2.5899 | 33.4s |
| zstd -1 | 356,916,775 | 0.3569 | 2.8553 | 3.7s |
| zstd -3 | 312,109,709 | 0.3121 | 2.4969 | 6.2s |
| zstd -15 | ~258,669,547 | ~0.2587 | ~2.0694 | ~285s |

> zstd-15 reported from run 1 (benchmark stopped early); representative but not full median.

## Gap to Hutter Prize target

| Metric | Value |
|--------|-------|
| Current record (cmix) | 100,424,672 bytes (~0.80 bpc) |
| Minimum award threshold | ≤ 99,420,425 bytes |
| Sub-100 MB target | < 100,000,000 bytes |
| Best classical baseline here | ~258.7 MB (~2.07 bpc) |
| Reduction needed | ~61% from zstd-15; ~60x from gzip |

## Constraints observed

1. **RAM is tight:** 7.5 GB total, most in use. Context mixers (cmix/PAQ) need ~10 GB — won't fit here. Small neural model is more appropriate.
2. **Single-core speed:** zstd-15 takes ~5 min/compress on 1 GB. Neural byte-level model on CPU must infer fast enough for ~50 hours total (~5–6 MB/min throughput).
3. **Model weight budget:** Every 1M int8 params ≈ 1 MB of the 99.4 MB total budget.

## Next step

Phase 1: Build small (~2–5M parameter) byte-level LSTM + rANS/range coder. Train on non-enwik9 Wikipedia, ship frozen int8 weights, decode on CPU. Validate on enwik8 (100 MB subset) first.
