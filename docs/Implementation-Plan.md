# Implementation Plan — RHE1 + Neural Compression

Source: `/home/shanky/.opencode/plan/implementation-plan.md`  
Target: enwik9 < 100 MB | Budget: 50 hours per run

## Completed Work

### Phase 0 — Baseline & Measurement (DONE)
- enwik9 pinned: SHA-256 `159b8535...3744bc`, exactly 1,000,000,000 bytes
- Baselines: gzip 2.59 bpc, zstd-3 2.50 bpc, zstd-15 2.07 bpc
- Benchmark harness built and validated

### Phase 1 — Neural LSTM + Arithmetic Coder (DONE)
- Model: 2-layer byte-level LSTM, d_emb=128, d_hid=256, ~0.5M parameters
- Training: batched sequences on CPU (PyTorch), static pretrained weights
- C implementation: `src/c/rhe1_compress.c` with forward arithmetic coder
- Round-trip verified on small/the-idiot.txt and small/crime-and-punishment.txt
- Results: 4.59 bpc on held-out test data (100KB each)

### Phase 2 — AVX2 SIMD Optimization (DONE)
- AVX2 vectorization of LSTM matrix-vector multiplies (W_ih@x, W_hh@h, W_hy@h)
- Speedup: 6.5-6.6x (~5s vs 34s on 100KB compress)
- Target met: < 10 seconds on 100KB ✅
- bpc unchanged: ~4.59
- Round-trip verified on both small datasets

## Remaining Phases

| Phase | Focus | Status |
|-------|-------|--------|
| Phase 2b | int8 quantization for additional speedup + smaller model | Planned |
| Phase 3 | Context mixing (LSTM + PPM + logistic mixer) for better bpc | Planned |
| Phase 4 | Test on larger datasets (medium/full book tiers) | Planned |
| Phase 5 | enwik9 full-scale test within 50-hour limit | Planned |
| Phase 6 | Hutter Prize submission preparation | Planned |

## bpc Targets by Dataset Size

| Bits/byte | Assessment |
|-----------|------------|
| 3.0+ | Far from target; need preprocessing + bigger model |
| 1.5–2.0 | Viable path; iterate |
| 1.0–1.3 | PAQ/cmix territory; close |
| < 0.8 | Target met |

## Decision Points

- **After Phase 2b:** If int8 quantization degrades bpc >0.1, keep float32 AVX2 version
- **After Phase 3:** If context mixing doesn't improve bpc by >0.5, ship LSTM-only version
- **After Phase 4:** If bpc > 4.0 on medium/full datasets, reconsider architecture

## What to Avoid

- Training on enwik9 then testing on enwik9 (leakage)
- Float32 inference across different CPUs/GPUs (breaks decode determinism)
- Models too large for 50 hours (100M+ params won't train well)
- Adaptive per-file retraining (decoder must replicate exact same updates)
- Ignoring metadata overhead (weights + dictionary + arithmetic state count toward 100 MB)

## Next Step

Start Phase 2b: int8 quantization experiment. Then Phase 3: context mixing (neural + PPM + logistic mixer).