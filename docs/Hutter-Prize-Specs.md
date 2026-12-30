# Hutter Prize Specifications (for RHE1)

Source: `/home/shanky/Downloads/hutter_prize_specifications_for_rhe1.md`  
Prepared: 28 December 2026

## Competition objective

Losslessly compress `enwik9` (exactly 1,000,000,000 bytes of English Wikipedia XML). Counts compressor + self-extracting archive together. Decompression must reproduce the original exactly, without external information.

## Current record and target

| Item | Value |
|------|-------|
| Current record holder | Vladimir Ivanov |
| Record date | 24 July 2026 |
| Entry label | `fx2-cmix-T` |
| Total measured size | **100,424,672 bytes** |
| Compression factor | 9.96:1 |
| Reported RAM | ~10 GB |
| Reported time | ~50 hours |
| Minimum award threshold (1% improvement) | **≤ 99,420,425 bytes** |

A qualifying entry must fit the complete compressor-plus-archive accounting below this threshold.

## What gets counted

**Self-extracting arrangement:**
```
S = size(comp9.exe or source) + size(archive9.exe)
```

**Separate decompressor arrangement:**
```
S = size(comp9a) + 2 * size(decomp9) + size(archive.bhm)
```
(The ×2 prevents hiding size in the decoder.)

Everything needed for reconstruction counts: model weights, embedded dictionaries, static tables, program data.

## Execution constraints

| Resource | Limit |
|----------|-------|
| CPU | Single core |
| Runtime | ~50 hours max |
| RAM | < 10 GB |
| Temp storage | < 100 GB |
| GPU | Not allowed |

## Specialisation

Special-purpose compressors tailored to enwik9 are explicitly allowed. Models trained on Wikipedia are permitted, but all decoding-required information must be accounted for in the total size.

## RHE1-specific implications

1. Single-core build profile (RHE1 defaults to 2 workers)
2. Count the whole system (not just the data payload)
3. Consider a contest-specialised branch: **RHE1-HKCP**
4. Candidate E: predictive/context modelling (PPM, context mixing, neural models within CPU/memory limits)
5. Hybrid candidate search across raw, Huffman, delta, grammar, predictive coding
