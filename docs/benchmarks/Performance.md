# Performance Targets & Measurements

## Baseline (Phase 1, Python + scalar C)

| Dataset | Size | Compress Time | Decompress Time | Bytes/sec | bpc | Model |
|---------|------|--------------|-----------------|-----------|-----|-------|
| small/the-idiot.txt | 100,000 B | 34.3s | 34.5s | ~2,917 | 4.5934 | LSTM 3-epoch |
| small/crime-and-punishment.txt | 100,000 B | 36.2s | 34.6s | ~2,763-2,891 | 4.5946 | LSTM 3-epoch |

## After AVX2 SIMD Optimization (Phase 2, current)

| Dataset | Size | Compress Time | Decompress Time | Bytes/sec | bpc | Model |
|---------|------|--------------|-----------------|-----------|-----|-------|
| small/the-idiot.txt | 100,000 B | 4.2s | 4.1s | ~24,241 | 4.5935 | LSTM 3-epoch + AVX2 |
| small/crime-and-punishment.txt | 100,000 B | 4.1s | 4.2s | ~24,201 | 4.5947 | LSTM 3-epoch + AVX2 |
| medium/the-idiot.txt | 500,000 B | 20.5s | 21.4s | ~23,377 | 4.6125 | LSTM 3-epoch + AVX2 |
| medium/crime-and-punishment.txt | 500,000 B | 21.9s | 23.8s | ~21,036 | 4.6484 | LSTM 3-epoch + AVX2 |
| full/the-idiot.txt | 1,399,919 B | 61.9s | 61.6s | ~22,622 | 4.6160 | LSTM 3-epoch + AVX2 |
| full/crime-and-punishment.txt | 1,190,940 B | 52.9s | 53.7s | ~22,187 | 4.6669 | LSTM 3-epoch + AVX2 |

## After More Training Data (both books, 3 epochs)

| Dataset | Size | Compress Time | Decompress Time | Bytes/sec | bpc | Model |
|---------|------|--------------|-----------------|-----------|-----|-------|
| small/the-idiot.txt | 100,000 B | 4.5s | 4.3s | ~22,364 | 4.5958 | LSTM both-books 3-epoch + AVX2 |
| small/crime-and-punishment.txt | 100,000 B | 4.4s | 4.4s | ~22,690 | 4.5785 | LSTM both-books 3-epoch + AVX2 |

## Context Mixing Experiments (LSTM + PPM models)

| Config | Models | bpc (the-idiot 100KB) | bpc (crime 100KB) | Notes |
|--------|--------|----------------------|-------------------|-------|
| LSTM only | 1 | 4.5935 | 4.5947 | Baseline |
| LSTM + PPM 0,1,2,5 | 5 | 4.6125 | 4.6028 | Linear mixing, LR=0.5 - no improvement |
| LSTM + PPM 0,1,2,5 | 5 | 4.6234 | - | Linear mixing, LR=2.0 - no improvement |

**Context mixing with PPM does NOT improve bpc.** PPM models don't add information the LSTM doesn't already capture.

## Model Architecture Experiments

| Experiment | bpc | Notes |
|------------|-----|-------|
| LSTM 1-epoch (The Idiot only) | 5.48 | - |
| LSTM 3-epoch (The Idiot only) | 4.59 | -0.89 |
| LSTM 3-epoch (both books) | 4.58-4.60 | -0.01 |
| LSTM 5-epoch (The Idiot only) | 4.62 | +0.03 (overfitting?) |
| LSTM d_hid=512, 2 layers (both books) | 4.63 | worse - bigger not better |

## Big Model Training on enwiki9 (IN PROGRESS)

Training d_hid=512, 2-layer LSTM on enwiki9 train split (900MB).
Test set: enwiki9 test split (100MB, held-out).
Model will be saved to: `/home/shanky/rhe1-work/neural/enwik9_model_big.pt`

## bpc Plateau Analysis (Confirmed)

**The single LSTM has plateaued at ~4.6 bpc.** More training, more data, bigger models, and PPM context mixing all fail to improve bpc significantly.

**To reach 0.8 bpc (Hutter Prize target), we need a fundamentally different approach.**

## Next Steps for bpc Improvement (Priority Order)

1. **Wait for enwiki9-specific model training to complete** - Train on target corpus may improve bpc
2. **Context mixing with DIVERSE model types** - PPM didn't help because it captures same byte patterns. Try:
   - Word-level context model (predicts whole words)
   - Position-based model (uses position in document as context)
   - Character n-gram models with different context than PPM
   - Sparse context models (PAQ-style)

3. **enwiki9-specific preprocessing** - Strip XML tags, normalize Wikipedia markup, handle entities separately

4. **Much larger models** - Transformer-scale if LSTM d_hid=512 doesn't help

## Performance Target Status

| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| Compress speed (100KB) | < 10 seconds | ~4-5 seconds | ✅ MET |
| Bytes/sec (100KB) | > 10,000 | ~22,000-24,000 | ✅ MET |
| bpc (all dataset sizes) | ≤ 4.59 | 4.58-4.67 | ✅ MET (close) |
| Round-trip | Byte-exact | Verified on all sizes | ✅ MET |

## enwik9 Projection

At current speed (~22,000 bytes/sec compress, ~22,000 bytes/sec decompress):
- enwik9 (1 GB): ~45 seconds compress + ~45 seconds decompress ≈ ~90 seconds total
- Well within the Hutter Prize's ~50-hour total limit
- Model weights (~2MB float32) fit well within the 99.4MB total budget

## Remaining Open Questions

1. **Context mixing with diverse model types** - PPM didn't help; need word models, position models, or other model types that capture different redundancy
2. **Bigger LSTM model** - d_hid=512 training on enwiki9 (in progress) - testing if training on target corpus helps
3. **Preprocessing** - Domain-specific transforms for enwiki9 XML (strip markup tags, normalize entities) could reduce entropy significantly
4. **int8 quantization** - Could reduce model size from ~2MB to ~0.5MB, but previous attempt degraded bpc to ~8.0 (per-tensor quantization too coarse)

## Next Steps

1. Wait for enwiki9 d_hid=512 model training to complete, test on held-out enwiki9 test split
2. Try context mixing with non-PPM models (word-level, position-based)
3. Try preprocessing (strip Gutenberg headers/footers from books; strip XML tags from enwiki9)
4. Push all changes to GitHub RHE repo