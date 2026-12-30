# RHE1 Compression Research

Vault for the RHE1 + Neural Compression project targeting the Hutter Prize on enwik9.

## Project goal

Losslessly compress `enwik9` (exactly 1,000,000,000 bytes) below 100 MB, within Hutter Prize rules:
- Single CPU core, ~50 hours max, < 10 GB RAM
- Total size = compressor + decompressor + archive + model weights + dictionaries
- No GPU, no external data at decompression time

## Notes

| Note | Folder | Purpose |
|------|--------|---------|
| [[RHE1-Design]] | 00-Inbox | RHE1 design document summary (Downloads/RHE1.md) |
| [[Hutter-Prize-Specs]] | 00-Inbox | Hutter Prize technical specifications (Downloads/hutter_prize_specifications_for_rhe1.md) |
| [[02-Baselines/Phase0-Baseline-Results]] | 02-Baselines | Classical LZ baseline benchmarks on enwik9 |
| [[02-Baselines/Phase1-Neural-Results]] | 02-Baselines | Neural LSTM + arithmetic coder results |
| [[02-Baselines/Performance]] | 02-Baselines | Performance targets, AVX2 SIMD optimization results |
| [[03-Models/Neural-Compression-Architecture]] | 03-Models | Model architecture proposal |
| [[01-Archive/Implementation-Plan]] | 01-Archive | Phased implementation plan (8 runs × 50 hours) |

## Models

| File | Epochs | Train data | Train loss |
|------|--------|------------|------------|
| `idiot_model_3epoch.pt` | 3 | medium/the-idiot.txt (500KB) | 4.62 bpc |

## Key numbers

| Metric | Value |
|--------|-------|
| enwik9 size | 1,000,000,000 bytes |
| enwik9 SHA-256 | `159b8535...3744bc` |
| Current Hutter record (cmix) | 100,424,672 bytes (~0.80 bpc) |
| Minimum award threshold | ≤ 99,420,425 bytes |
| Target (sub-100 MB) | < 100,000,000 bytes |
| Best classical baseline (zstd-15) | ~258.7 MB (~2.07 bpc on enwik9) |
| Neural LSTM result (small test) | 4.59 bpc on Crime and Punishment (held-out) |
| AVX2 SIMD speedup | 6.5-6.6x (~5s vs 34s on 100KB) |
| Gap to target | ~6x improvement needed (4.59 → 0.80 bpc) |

## Status

- **Phase 0:** Complete — classical baselines measured (gzip 2.59, zstd-3 2.50, zstd-15 2.07 bpc on enwik9)
- **Phase 1:** Complete — small byte-level LSTM + arithmetic coder implemented, round-trip verified, 4.59 bpc on held-out test data
- **Phase 2:** In progress — AVX2 SIMD optimization complete (6.6x speedup, <10s target met on 100KB). Next: int8 quantization, larger dataset testing, context mixing exploration.
