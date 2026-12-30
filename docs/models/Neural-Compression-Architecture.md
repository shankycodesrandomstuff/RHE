# Neural Compression Architecture — Small Byte-Level LSTM + rANS

Status: Planning (not yet implemented)  
Target: enwik9 < 100 MB within Hutter Prize constraints

## Model family

**2-layer causal byte-level LSTM** (not Transformer)

| Parameter | Value |
|-----------|-------|
| Layers | 2 |
| Hidden dim (`d_hid`) | 512 |
| Embedding dim (`d_emb`) | 256 |
| Vocabulary | 256 raw bytes |
| Parameter count | ~3.8M |
| Weight storage | int8 ≈ 3.8 MB |
| Receptive field | Recurrent hidden state (unbounded in theory, practically ~hundreds–low-thousands of bytes) |

### Why LSTM over Transformer

- **Inference cost:** Autoregressive per-byte prediction; LSTM is O(1) per step with fixed hidden state. Transformer needs O(n²) attention or KV cache management.
- **Parameter efficiency:** Recurrent state carries context implicitly; no large attention projection matrices.
- **Streaming fit:** Natural for byte-by-byte arithmetic coding; decoder runs inference only.
- **Precedent:** `lstm-compress` and early neural compressors used LSTMs for this reason.

## Full pipeline (model → entropy coder)

```
Encoder (per byte):
  1. Feed previous byte into LSTM
  2. LSTM → hidden state → 256 logits
  3. Logits → integer frequency table (256 symbols, sum = 2^16, no zero counts)
  4. Build cumulative distribution function (CDF)
  5. Arithmetic/range coder encodes actual byte using CDF
  6. Actual byte becomes next input
  7. Periodically flush coder state to output

Decoder (per byte):
  1. Run identical LSTM on previously decoded bytes
  2. Produce identical CDF
  3. Decode one byte
  4. Append byte to output; feed back into LSTM
```

**Coder:** rANS or range coding with 32-bit state (integer-only, deterministic).

**Metadata:** Block boundaries, CRC-32 per block, coder initialization state. Block-local processing matches RHE1's design.

## Training approach: Static pretrained, weights shipped

**Choice:** Static pretrained model, frozen weights shipped with submission; decoder runs inference only.

### Why not online/adaptive

- Online per-byte backprop on a single CPU core for 1 GB would far exceed the ~50-hour limit.
- Adaptive statistical context mixers (cmix) update simple counts, not neural weights via backprop.
- Frozen model lets decoder run at inference speed only — tractable on CPU.

**Training data:** Wikipedia dump **excluding enwik9** (no leakage; enwik9 held out for final measurement).  
**Objective:** Next-byte cross-entropy.  
**Optimizer:** AdamW, mixed precision, single GPU.  
**Sequence length:** TBPTT windows of 512–1024 bytes.  
**Quantization:** int8 after training; verify int8 inference reproduces float32 probabilities bit-for-bit.

## Estimated compression ratio (from literature, not measured)

| Comparator | Architecture | Bits/byte | Relevance |
|------------|--------------|-----------|-----------|
| Small LM literature (enwik8) | 1–10M param LSTM/Transformer | ~1.3–1.8 bpc | Closest published comparator |
| cmix (context mixer) | Statistical context mixing | ~0.8 bpc | Strong baseline, not neural |
| nncp | Neural context mixing | ~1.1–1.4 bpc | Closest hybrid neural+statistical |

**Honest estimate for this design:** ~1.1–1.5 bpc on enwik9 → ~140–190 MB coded data alone. **Does not beat cmix.** Adding 3.8 MB model + ~2 MB executable → ~145–195 MB total — above the 99.4 MB threshold.

**Realistic role:** One candidate inside a hybrid system (neural mixed with PPM/context models via logistic context mixing, as nncp does), or a research baseline.

## Computational cost estimates

| Phase | Hardware | Estimate |
|-------|----------|----------|
| Training (Wikipedia-scale, 10–20 GB text) | Single GPU (RTX 3090/4090 class) | 1–3 days |
| Inference compression (single CPU core) | x86-64 | ~10–50 KB/s → 1 GB in 5–28 hours |
| Decoder (single CPU core) | x86-64 | Same as compression |

Inference throughput is the tightest constraint for the 50-hour limit.

## Biggest uncertainties (validate first)

1. **Can a <5M parameter LSTM achieve <1.0 bpc on enwik9?** If not, the model size is wasted budget.
2. **Inference throughput on a single CPU core.** If <20 KB/s, the 50-hour limit is at risk.
3. **Whether a hybrid (neural + PPM/context mixing via logistic weights) outperforms the pure LSTM.** cmix's strength comes from mixing many specialized models.
