# Phase 0 — Baseline & Measurement Results (enwik9 / Hutter Prize)

**Corpus:** enwik9 (exactly 1,000,000,000 bytes)  
**SHA-256:** `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`  
**System:** Intel i3-1115G4 @ 3.00GHz, 4 cores (2c/4t), 7.5 GB RAM, Linux 6.19.10, gcc 16.2.1  
**Method:** Median of 3 runs, single-thread (`-T1`) where applicable, round-trip verified with `cmp`

---

## Baseline Results

| Compressor | Size (bytes) | Ratio | Bits/byte | Compress time | Peak RSS |
|------------|-------------|-------|-----------|---------------|----------|
| Raw (uncompressed) | 1,000,000,000 | 1.0000 | 8.0000 | — | — |
| gzip (default) | 323,742,882 | 0.3237 | 2.5899 | 33.4s | — |
| zstd -1 | 356,916,775 | 0.3569 | 2.8553 | 3.7s | — |
| zstd -3 | 312,109,709 | 0.3121 | 2.4969 | 6.2s | — |
| zstd -15 | ~258,669,547 | ~0.2587 | ~2.0694 | ~285s | — |

> zstd-15 reported from run 1 only (benchmark stopped early); median not fully captured, but representative.

## Hutter Prize Context

| Metric | Value |
|--------|-------|
| Current record (cmix/fx2-cmix-T) | 100,424,672 bytes (~0.80 bpc) |
| Minimum award threshold (1% improvement) | **≤ 99,420,425 bytes** |
| Target for sub-100 MB goal | < 100,000,000 bytes |
| Rule: total = compressor + decompressor + archive + model weights + dictionaries | All count |

## Gap Analysis

- **Best classical LZ (zstd-15):** ~258.7 MB → needs **61.5% reduction** to hit sub-100 MB
- **Hutter Prize record (cmix):** 100.4 MB → our baseline is ~2.57x larger
- **Bits/byte to beat:** 0.80 bpc (total, including model+executable overhead)

## Key Constraints Observed

1. **RAM is tight:** 7.5 GB total, most already in use. Context mixers (cmix, PAQ) need ~10 GB — won't fit here. A small neural model is more appropriate.
2. **Single-core speed matters:** zstd-15 takes ~5 min/compress on 1 GB. A neural byte-level model on CPU must infer fast enough to fit ~50 hours for 1 GB (~5-6 MB/min throughput).
3. **Model weight budget:** If model weights are int8, every 1M params = ~1 MB of the 99.4 MB total budget.

## Next Step (Phase 1)

Build a small (~2-5M parameter) byte-level LSTM + rANS/range coder. Train on non-enwik9 Wikipedia, ship frozen int8 weights, decode on CPU. Target: measure actual bpc on enwik8 (100 MB subset) first, then enwik9.

Results raw data: `/home/shanky/rhe1-work/benchmarks/results/baseline-results.txt`