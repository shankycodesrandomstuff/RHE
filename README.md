# RHE — Neural Compression Research for the Hutter Prize

RHE (Rapid Hybrid Entropy) is an experimental lossless compression research project targeting the **Hutter Prize** (Human Knowledge Compression Contest). The goal is to losslessly compress `enwik9` (exactly 1,000,000,000 bytes of English Wikipedia XML) below 100 MB, within the contest's resource limits.

> **Current Hutter Prize record:** 100,424,672 bytes (~0.80 bits/byte)  
> **Minimum award threshold:** ≤ 99,420,425 bytes  
> **Our target:** < 100,000,000 bytes

## Project Status

| Phase | Status | Result |
|-------|--------|--------|
| Phase 0: Baselines | ✅ Complete | gzip 2.59 bpc, zstd-3 2.50 bpc, zstd-15 2.07 bpc on enwik9 |
| Phase 1: Neural LSTM | ✅ Implemented | 4.59 bpc on held-out test data (small corpus) |
| Phase 2: Context Mixing | 🚧 In Progress | C implementation for speed, context mixer design |
| Phase 3: enwik9 scale | 📋 Planned | Train on Wikipedia-scale data, target < 0.80 bpc |

## Repository Structure

```
RHE/
├── src/
│   ├── c/              # C implementation for fast CPU encode/decode
│   │   ├── rhe1_compress.c
│   │   └── rhe1_compress (compiled binary)
│   └── python/         # Python prototype (PyTorch)
│       ├── lstm_compressor_torch.py   # Byte-level LSTM + arithmetic coder
│       ├── cmix_compressor.py          # Context-mixing (LSTM + PPM + logistic mixer)
│       └── export_model.py             # Export PyTorch weights to C binary
├── docs/
│   ├── Index.md                    # Project overview & key numbers
│   ├── RHE1-Design.md              # RHE1 design document summary
│   ├── Hutter-Prize-Specs.md       # Hutter Prize rules & specifications
│   ├── Neural-Compression-Architecture.md  # Model architecture proposal
│   ├── Implementation-Plan.md      # 8-run × 50-hour plan
│   ├── models/                     # Trained model checkpoints
│   │   ├── idiot_model_3epoch.pt   # Best PyTorch model
│   │   ├── idiot_model.bin         # C-compatible binary export
│   │   ├── idiot_model.pt          # 1-epoch model
│   │   └── idiot_model_2epoch.pt   # 2-epoch model
│   ├── benchmarks/                 # Baseline results
│   │   ├── Phase0-Baseline-Results.md
│   │   ├── Phase1-Neural-Results.md
│   │   └── baseline-results.txt
│   └── datasets/                   # Test dataset structure
│       └── README.md
```

## Key Results

### Classical Baselines on enwik9 (1,000,000,000 bytes)

| Compressor | Size | Bits/byte | Time |
|------------|------|-----------|------|
| gzip (default) | 323,742,882 | 2.59 | 33s |
| zstd -3 | 312,109,709 | 2.50 | 6s |
| zstd -15 | ~258,669,547 | ~2.07 | ~5 min |

### Neural LSTM on Held-Out Test Data (100,000 bytes)

| Model | Train Data | Theoretical bpc | Actual bpc | Round-trip |
|-------|------------|-----------------|------------|------------|
| LSTM (3 epochs) | The Idiot (500KB) | 4.59 | 4.59 | ✅ Verified |

## Building & Running

### C Implementation (fast, recommended for compression/decompression)

```bash
cd src/c
gcc -O3 -march=native -o rhe1_compress rhe1_compress.c -lm

# Export model from PyTorch first (see below), then:
./rhe1_compress compress docs/models/idiot_model.bin input_file output.bin
./rhe1_compress decompress docs/models/idiot_model.bin output.bin restored_file
./rhe1_compress test docs/models/idiot_model.bin test_file
```

### Python Implementation (for training)

```bash
cd src/python

# Train LSTM on a corpus
python3 lstm_compressor_torch.py train train_corpus.txt model.pt --epochs 3 --seq-len 256 --batch-size 64

# Test compression ratio and round-trip
python3 lstm_compressor_torch.py test model.pt test_file.txt

# Export model for C inference
python3 export_model.py model.pt model.bin
```

## Constraints (Hutter Prize Rules)

- **Single CPU core** only
- **~50 hours** maximum runtime
- **< 10 GB RAM**
- **< 100 GB** temporary storage
- **No GPU** allowed
- Total size = compressor + decompressor + archive + model weights + dictionaries must be ≤ 99,420,425 bytes
- All decoding-required information must be self-contained (no external data)

## Approach

The project explores neural compression via next-byte prediction:

1. **LSTM** predicts the probability distribution of the next byte given preceding context
2. **Arithmetic coding** encodes each byte using the model's predicted probabilities
3. **Context mixing** (in progress) combines LSTM predictions with statistical context models (PPM) via logistic mixing
4. The model is **statically pretrained** and weights are shipped with the submission (counts toward total size)

## Datasets

Test datasets derived from Project Gutenberg eBooks are in `docs/datasets/`:
- `tiny/` (10 KB), `small/` (100 KB), `medium/` (500 KB), `large/` (1 MB), `full/` (complete)
- Books: "The Idiot" and "Crime and Punishment" by Fyodor Dostoevsky

## License

MIT License — see LICENSE file.

## References

- [Hutter Prize homepage](https://prize.hutter1.net/index.htm)
- [Detailed rules](https://prize.hutter1.net/hrules.htm)
- [Official FAQ](https://prize.hutter1.net/hfaq.htm)