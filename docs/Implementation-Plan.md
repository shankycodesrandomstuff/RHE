# Implementation Plan — RHE1 + Neural Compression

Source: `/home/shanky/.opencode/plan/implementation-plan.md`  
Target: enwik9 < 100 MB | Budget: 50 hours per run

## 50-hour run protocol

| Run | Focus | Key variable |
|-----|-------|--------------|
| 1 | Baseline (RHE1 existing + harness) | None |
| 2 | Neural baseline | Raw bytes, no preprocessing |
| 3 | Preprocessing | XML dictionary escape transform |
| 4 | Scale / context | Bigger context (4096), 8–10 layers |
| 5 | Context mixing | Blend neural PPM-style mixing |
| 6 | Quantization & determinism | int8 inference, bit-identical encode/decode |
| 7 | Production validate | Full enwik9 round-trip, CRC/SHA, time/RSS |
| 8 | Final submission attempt | Best config, full cost accounting |

## bpp targets by run

| Bits/byte | Assessment |
|-----------|------------|
| 3.0+ | Far from target; need preprocessing + bigger model |
| 1.5–2.0 | Viable path; iterate |
| 1.0–1.3 | PAQ/cmix territory; close |
| < 0.8 | Target met |

## Decision points

- **After Run 2:** If raw-byte neural bpp > 2.5, switch to preprocessing before scaling model.
- **After Run 4:** If bpp > 1.5 even with preprocessing, sub-100 MB unlikely with this architecture; consider context mixing or accept ~130–160 MB.
- **After Run 7:** Apply falsification criteria honestly. If neural rarely wins total size, ship RHE1's best classical candidate instead.

## What to avoid

- Training on enwik9 then testing on enwik9 (leakage)
- Float32 inference across different CPUs/GPUs (breaks decode)
- Models too large for 50 hours (100M+ params won't train well)
- Adaptive per-file retraining (decoder must replicate exact same updates)
- Ignoring metadata overhead (weights + dictionary + arithmetic state count toward 100 MB)

## Next step

Start Phase 0 (done). Then Run 1: baseline harness + RHE1 existing candidates. Then Run 2: byte-level Transformer/LSTM + rANS baseline.
