# Compression Test Datasets

Source books extracted from PDFs in `/home/shanky/Documents/books/` via `pdftotext` (no cleaning beyond default output).

## Structure

Each size tier contains both books as sequential byte prefixes (preserves text structure):

| Tier | Label | The Idiot | Crime and Punishment | Use case |
|------|-------|-----------|----------------------|----------|
| `tiny/` | ~10 KB | 10,000 B | 10,000 B | Smoke tests, quick iteration |
| `small/` | ~100 KB | 100,000 B | 100,000 B | Unit tests, model debugging |
| `medium/` | ~500 KB | 500,000 B | 500,000 B | Validation, hyperparameter tuning |
| `large/` | ~1 MB | 1,000,000 B | 1,000,000 B | Pre-final benchmarking |
| `full/` | Complete | 1,399,919 B | 1,190,940 B | Final held-out evaluation |

## Source mapping

| Dataset file | Source PDF | Original size |
|--------------|------------|---------------|
| `the-idiot.txt` | `Documents/books/the-idiot.pdf` | 1,399,919 B |
| `crime-and-punishment.txt` | `Documents/books/Crime_and_Punishment_T.pdf` | 1,190,940 B |

## Suggested use

- **Train:** medium/ or large/ subsets
- **Validate:** small/ or medium/ (held-out portion of same book)
- **Test:** full/ (completely held-out book, or held-out tail of full/)

Both books are 19th-century Russian literature in English translation — good complementary test data to enwik9 (which is XML/markup-heavy Wikipedia). Measure bits-per-byte (bpc) on each tier to track how compression ratio scales with context size.
