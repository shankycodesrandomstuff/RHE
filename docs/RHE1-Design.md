# RHE1 Design Document

Source: `/home/shanky/Downloads/RHE1.md`  
Type: Experimental lossless block-oriented streaming compressor design

## Purpose

RHE1 evaluates reversible representations per block and selects the smallest complete serialized record (payload + dictionary + metadata + framing).

> "Optimise the representation, not the number of algorithms."

## Core invariants

- Decode(Encode(X)) = X
- Raw storage remains available for every block
- Memory and candidate work are bounded
- Decoding is deterministic and rejects malformed archives
- No compression claim without reproducible full-cost benchmarks

## Existing candidates (pipelines A–D)

| ID | Pipeline | Role |
|----|----------|------|
| A | raw | Fallback |
| B | Huffman(original) | Frequency coding |
| C | delta-256 → Huffman | Local byte correlation |
| D | pair grammar → Huffman | Repeated structure |

Blocks are 256 KiB, 512 KiB, or 1 MiB, independently compressed.

## Recommended hybrid experiment

`bytes → delta-256 → pair grammar → canonical Huffman`

Delta emits bytes, grammar accepts bytes. Decoder is the reverse:
`Huffman decode → grammar expansion → inverse delta → original bytes`

## Archive format v2 requirements

Global magic/version, block size, original length, SHA-256. Per block:
- Original length checked against block limit
- Pipeline ID (closed enum; reject unknown)
- Metadata/payload lengths bounds-checked before allocation
- CRC-32 checked on decoded bytes
- Grammar references only terminals/earlier rules
- Huffman code lengths validated
- Exact declared payload length

## Encoder outline

```
for each bounded input block:
    best = serialize_raw(block)
    stats = collect_stats(block)
    for pipeline in enabled_pipelines(stats):
        candidate = serialize_exact(pipeline, block)
        if candidate is valid and candidate.size < best.size:
            best = candidate
    write_block(best)
write validated footer with total length, count, SHA-256
```

## Roadmap (relevant to Hutter Prize)

1. Freeze and test existing candidates
2. Add delta → grammar → Huffman without changing old modes
3. Add round-trip, corruption, boundary, determinism tests
4. Instrument exact cost/resource accounting
5. Benchmark the fixed pipeline library
6. Add conservative gates and valid pruning
7. Decide if format v2 is warranted
8. Explore deeper grammars, arithmetic/range coding, cross-block dictionaries only if hybrid proves useful

## RHE1-HKCP implications (from Hutter specs)

- Contest profile should be single-core (RHE1 defaults to 2 workers)
- Count the whole system: compressor + decompressor + archive + model weights + dictionaries
- Consider a specialized branch: RHE1-HKCP (aggressive but bounded candidate search, single-core)
- Candidate E: predictive/context modelling (PPM, context mixing, neural predictive models within CPU/memory limits)
