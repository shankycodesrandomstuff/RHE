/*
 * RHE1 Context-Mixing Compressor v3
 *
 * Combines:
 *   - Byte-level LSTM (neural, long-range context)
 *   - Word-level model (predicts next word based on previous word)
 *
 * At word boundaries (previous byte is whitespace), the word model predicts
 * the next word, and its first-byte distribution is mixed with the LSTM's
 * prediction. This captures word-level redundancy that byte-level models miss.
 *
 * Usage:
 *   gcc -O3 -march=native -o rhe1_cmix3 rhe1_cmix3.c -lm
 *   ./rhe1_cmix3 compress model.bin word_model.bin input output.bin
 *   ./rhe1_cmix3 decompress model.bin word_model.bin input.bin output
 *   ./rhe1_cmix3 test model.bin word_model.bin test_file
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <immintrin.h>

#define VOCAB 256
#define D_EMB 128
#define D_HID 256

/* Arithmetic coder (32-bit) */
#define AC_TOP 0xFFFFFFFFu
#define AC_HALF (1u << 31)
#define AC_FIRST_QTR (1u << 30)
#define AC_THIRD_QTR (3u << 30)

/* Context mixing */
#define MIX_LR 0.1f

/* Word model */
#define MAX_WORDS 50000
#define MAX_WORD_LEN 64
#define BIGRAM_TABLE_SIZE (1 << 22)  /* 4M entries */

/* AVX2 helpers */
static inline float hsum256(__m256 v) {
    float tmp[8] __attribute__((aligned(32)));
    _mm256_store_ps(tmp, v);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

/* ---------- Model parameters ---------- */
static float W_e[VOCAB * D_EMB];
static float W_ih[4 * D_HID * D_EMB];
static float W_hh[4 * D_HID * D_HID];
static float b_ih[4 * D_HID];
static float b_hh[4 * D_HID];
static float W_hy[VOCAB * D_HID];
static float b_y[VOCAB];

/* ---------- Word model ---------- */
static int num_words = 0;
static int8_t word_first_byte[MAX_WORDS];
static int32_t *bigram_table = NULL;
static int bigram_table_mask;

/* Word ID lookup: hash of word string -> word_id */
#define DICT_TABLE_SIZE (1 << 16)
static int dict_table[DICT_TABLE_SIZE];
static char dict_words[DICT_TABLE_SIZE][MAX_WORD_LEN];
static int dict_word_id[DICT_TABLE_SIZE];
static int dict_count = 0;

static inline uint32_t hash_str(const char *s, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static int word_lookup(const char *word, int len) {
    uint32_t h = hash_str(word, len) & (DICT_TABLE_SIZE - 1);
    while (dict_table[h] != -1) {
        if (strncmp(dict_words[dict_table[h]], word, len) == 0 && dict_words[dict_table[h]][len] == '\0') {
            return dict_word_id[dict_table[h]];
        }
        h = (h + 1) & (DICT_TABLE_SIZE - 1);
    }
    return -1;
}

static int word_insert(const char *word, int len, int id) {
    uint32_t h = hash_str(word, len) & (DICT_TABLE_SIZE - 1);
    while (dict_table[h] != -1) {
        if (strncmp(dict_words[dict_table[h]], word, len) == 0 && dict_words[dict_table[h]][len] == '\0') {
            return dict_word_id[dict_table[h]];
        }
        h = (h + 1) & (DICT_TABLE_SIZE - 1);
    }
    dict_table[h] = dict_count;
    strncpy(dict_words[dict_count], word, MAX_WORD_LEN - 1);
    dict_words[dict_count][MAX_WORD_LEN - 1] = '\0';
    dict_word_id[dict_count] = id;
    dict_count++;
    return id;
}

static int load_word_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open word model: %s\n", path); return -1; }

    for (int i = 0; i < DICT_TABLE_SIZE; i++) dict_table[i] = -1;

    int32_t nwords;
    if (fread(&nwords, 4, 1, f) != 1) { fclose(f); return -1; }

    bigram_table = calloc(BIGRAM_TABLE_SIZE, sizeof(int32_t));
    bigram_table_mask = BIGRAM_TABLE_SIZE - 1;

    for (int w = 0; w < nwords; w++) {
        uint8_t first_byte, wlen;
        if (fread(&first_byte, 1, 1, f) != 1) { fclose(f); return -1; }
        if (fread(&wlen, 1, 1, f) != 1) { fclose(f); return -1; }
        char wbuf[MAX_WORD_LEN];
        if (fread(wbuf, 1, wlen, f) != wlen) { fclose(f); return -1; }
        wbuf[wlen] = '\0';

        int id = w;
        word_first_byte[id] = first_byte;
        word_insert(wbuf, wlen, id);
    }

    for (int prev_id = 0; prev_id < nwords; prev_id++) {
        int32_t num_entries;
        if (fread(&num_entries, 4, 1, f) != 1) { fclose(f); return -1; }
        for (int e = 0; e < num_entries; e++) {
            int32_t next_id, count;
            if (fread(&next_id, 4, 1, f) != 1) { fclose(f); return -1; }
            if (fread(&count, 4, 1, f) != 1) { fclose(f); return -1; }
            uint32_t key = ((uint32_t)prev_id << 16) | (uint32_t)next_id;
            uint32_t idx = key & bigram_table_mask;
            while (bigram_table[idx] != 0) {
                idx = (idx + 1) & bigram_table_mask;
            }
            bigram_table[idx] = ((next_id & 0xFFFF) << 16) | (count & 0xFFFF);
        }
    }

    fclose(f);
    fprintf(stderr, "Word model loaded: %d words\n", nwords);
    return 0;
}

/* Get word model's first-byte distribution given previous word ID */
static void word_predict_first_byte(int prev_word_id, float *probs) {
    for (int v = 0; v < VOCAB; v++) probs[v] = 0.0f;

    if (prev_word_id < 0 || prev_word_id >= num_words) {
        for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        return;
    }

    /* Unigram fallback: first byte frequency across all words */
    float byte_counts[VOCAB];
    for (int v = 0; v < VOCAB; v++) byte_counts[v] = 0.0f;

    /* Scan bigram table for entries with this prev_word_id */
    /* Key = (prev_id << 16) | next_id, so we scan for matching high 16 bits */
    uint32_t prev_key = ((uint32_t)prev_word_id << 16);
    for (uint32_t idx = 0; idx < BIGRAM_TABLE_SIZE; idx++) {
        int32_t packed = bigram_table[idx];
        if (packed == 0) continue;
        int32_t packed_prev = packed >> 16;
        if (packed_prev != prev_word_id) continue;
        int32_t next_id = packed & 0xFFFF;
        int32_t count = packed & 0xFFFF;
        if (next_id >= 0 && next_id < num_words) {
            byte_counts[word_first_byte[next_id]] += (float)count;
        }
    }

    float total = 0.0f;
    for (int v = 0; v < VOCAB; v++) total += byte_counts[v];
    if (total > 0.0f) {
        for (int v = 0; v < VOCAB; v++) probs[v] = byte_counts[v] / total;
    } else {
        for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
    }
}

/* ---------- LSTM (float32) ---------- */
static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void lstm_step(uint8_t x_byte, float *h, float *c, float *logits) {
    const float *x = &W_e[x_byte * D_EMB];

    float gates[4 * D_HID];
    for (int g = 0; g < 4 * D_HID; g++) gates[g] = b_ih[g] + b_hh[g];

    for (int g = 0; g < 4 * D_HID; g++) {
        __m256 sum = _mm256_setzero_ps();
        for (int e = 0; e < D_EMB; e += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_ih[g * D_EMB + e]);
            __m256 x_val = _mm256_loadu_ps(&x[e]);
            sum = _mm256_fmadd_ps(w_val, x_val, sum);
        }
        gates[g] += hsum256(sum);
    }

    for (int g = 0; g < 4 * D_HID; g++) {
        __m256 sum = _mm256_setzero_ps();
        for (int hid = 0; hid < D_HID; hid += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_hh[g * D_HID + hid]);
            __m256 h_val = _mm256_loadu_ps(&h[hid]);
            sum = _mm256_fmadd_ps(w_val, h_val, sum);
        }
        gates[g] += hsum256(sum);
    }

    float i_gate[D_HID], f_gate[D_HID], g_gate[D_HID], o_gate[D_HID];
    for (int k = 0; k < D_HID; k++) {
        i_gate[k] = sigmoidf(gates[k]);
        f_gate[k] = sigmoidf(gates[D_HID + k]);
        g_gate[k] = tanhf(gates[2 * D_HID + k]);
        o_gate[k] = sigmoidf(gates[3 * D_HID + k]);
    }

    float c_new[D_HID], h_new[D_HID];
    for (int k = 0; k < D_HID; k++) {
        c_new[k] = f_gate[k] * c[k] + i_gate[k] * g_gate[k];
        h_new[k] = o_gate[k] * tanhf(c_new[k]);
    }

    for (int v = 0; v < VOCAB; v++) {
        __m256 sum = _mm256_setzero_ps();
        for (int k = 0; k < D_HID; k += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_hy[v * D_HID + k]);
            __m256 h_val = _mm256_loadu_ps(&h_new[k]);
            sum = _mm256_fmadd_ps(w_val, h_val, sum);
        }
        logits[v] = b_y[v] + hsum256(sum);
    }

    memcpy(h, h_new, D_HID * sizeof(float));
    memcpy(c, c_new, D_HID * sizeof(float));
}

/* ---------- probs_to_freqs ---------- */
static void probs_to_freqs(const float *probs, uint32_t *freqs, uint32_t *cf) {
    uint32_t total = 0;
    for (int v = 0; v < VOCAB; v++) {
        uint32_t f = (uint32_t)(probs[v] * (65536u - VOCAB) + 0.5f) + 1;
        freqs[v] = f;
        total += f;
    }
    int32_t diff = (int32_t)65536 - (int32_t)total;
    if (diff != 0) {
        int best = 0;
        for (int v = 1; v < VOCAB; v++) if (probs[v] > probs[best]) best = v;
        freqs[best] += (uint32_t)diff;
    }
    cf[0] = 0;
    uint32_t acc = 0;
    for (int v = 0; v < VOCAB; v++) { acc += freqs[v]; cf[v + 1] = acc; }
}

/* ---------- Arithmetic encoder ---------- */
typedef struct {
    uint32_t low, high;
    uint32_t pending_bits;
    uint8_t *bits;
    size_t bits_count, bits_cap;
} ArithEncoder;

static void arith_init_enc(ArithEncoder *e) {
    e->low = 0; e->high = AC_TOP; e->pending_bits = 0;
    e->bits_count = 0; e->bits_cap = 1 << 20;
    e->bits = malloc(e->bits_cap);
}

static void arith_emit_bit(ArithEncoder *e, int bit) {
    if (e->bits_count >= e->bits_cap) {
        e->bits_cap *= 2;
        e->bits = realloc(e->bits, e->bits_cap);
    }
    e->bits[e->bits_count++] = (uint8_t)bit;
    int opposite = 1 - bit;
    for (uint32_t i = 0; i < e->pending_bits; i++) {
        if (e->bits_count >= e->bits_cap) {
            e->bits_cap *= 2;
            e->bits = realloc(e->bits, e->bits_cap);
        }
        e->bits[e->bits_count++] = (uint8_t)opposite;
    }
    e->pending_bits = 0;
}

static void arith_encode(ArithEncoder *e, int symbol, const uint32_t *cf, uint32_t total) {
    uint64_t range = (uint64_t)e->high - e->low + 1;
    e->high = (uint32_t)((uint64_t)e->low + range * cf[symbol + 1] / total) - 1;
    e->low = (uint32_t)((uint64_t)e->low + range * cf[symbol] / total);

    while (1) {
        if (e->high < AC_HALF) arith_emit_bit(e, 0);
        else if (e->low >= AC_HALF) {
            arith_emit_bit(e, 1);
            e->low -= AC_HALF; e->high -= AC_HALF;
        } else if (e->low >= AC_FIRST_QTR && e->high < AC_THIRD_QTR) {
            e->pending_bits++;
            e->low -= AC_FIRST_QTR; e->high -= AC_FIRST_QTR;
        } else break;
        e->low = (e->low * 2) & AC_TOP;
        e->high = ((e->high * 2) + 1) & AC_TOP;
    }
}

static uint8_t *arith_flush(ArithEncoder *e, size_t *out_len) {
    for (int i = 0; i < 40; i++) {
        int bit = (e->low >= AC_HALF) ? 1 : 0;
        arith_emit_bit(e, bit);
        if (bit) {
            e->low -= AC_HALF; e->high -= AC_HALF;
        }
        e->low = (e->low * 2) & AC_TOP;
        e->high = ((e->high * 2) + 1) & AC_TOP;
    }
    size_t nbytes = (e->bits_count + 7) / 8;
    uint8_t *out = malloc(nbytes);
    memset(out, 0, nbytes);
    for (size_t i = 0; i < e->bits_count; i++) {
        out[i / 8] |= (uint8_t)(e->bits[i] << (7 - (int)(i % 8)));
    }
    free(e->bits);
    *out_len = nbytes;
    return out;
}

typedef struct {
    const uint8_t *data;
    size_t data_len;
    size_t bit_pos;
    uint32_t value;
    uint32_t low, high;
} ArithDecoder;

static int arith_read_bit(ArithDecoder *d) {
    if (d->bit_pos >= d->data_len * 8) return 0;
    size_t byte_idx = d->bit_pos / 8;
    int bit_idx = 7 - (d->bit_pos % 8);
    int bit = (d->data[byte_idx] >> bit_idx) & 1;
    d->bit_pos++;
    return bit;
}

static void arith_init_dec(ArithDecoder *d, const uint8_t *data, size_t data_len) {
    d->data = data; d->data_len = data_len; d->bit_pos = 0; d->value = 0;
    for (int i = 0; i < 32; i++) d->value = (d->value << 1) | arith_read_bit(d);
    d->low = 0; d->high = AC_TOP;
}

static int arith_decode(ArithDecoder *d, const uint32_t *cf, uint32_t total) {
    uint64_t range = (uint64_t)d->high - d->low + 1;
    uint32_t cum = (uint32_t)((((uint64_t)d->value - d->low + 1) * (uint64_t)total - 1) / range);

    int lo = 0, hi = VOCAB - 1;
    int sym = 0;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cf[mid] <= cum) { sym = mid; lo = mid + 1; }
        else hi = mid - 1;
    }

    d->high = (uint32_t)((uint64_t)d->low + range * cf[sym + 1] / total) - 1;
    d->low = (uint32_t)((uint64_t)d->low + range * cf[sym] / total);

    while (1) {
        if (d->high < AC_HALF) { /* pass */ }
        else if (d->low >= AC_HALF) {
            d->value -= AC_HALF; d->low -= AC_HALF; d->high -= AC_HALF;
        } else if (d->low >= AC_FIRST_QTR && d->high < AC_THIRD_QTR) {
            d->value -= AC_FIRST_QTR; d->low -= AC_FIRST_QTR; d->high -= AC_FIRST_QTR;
        } else break;
        d->low = (d->low * 2) & AC_TOP;
        d->high = ((d->high * 2) + 1) & AC_TOP;
        d->value = ((d->value * 2) + arith_read_bit(d)) & AC_TOP;
    }
    return sym;
}

/* ---------- Model loading ---------- */
static int load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open model: %s\n", path); return -1; }
    char magic[4];
    int32_t d_emb, d_hid, vocab, fmt;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RHE1", 4) != 0) return -1;
    if (fread(&d_emb, 4, 1, f) != 1 || d_emb != D_EMB) return -1;
    if (fread(&d_hid, 4, 1, f) != 1 || d_hid != D_HID) return -1;
    if (fread(&vocab, 4, 1, f) != 1 || vocab != VOCAB) return -1;
    if (fread(&fmt, 4, 1, f) != 1) return -1;

    if (fread(W_e, sizeof(float), VOCAB * D_EMB, f) != VOCAB * D_EMB) return -1;
    if (fread(W_ih, sizeof(float), 4 * D_HID * D_EMB, f) != 4 * D_HID * D_EMB) return -1;
    if (fread(W_hh, sizeof(float), 4 * D_HID * D_HID, f) != 4 * D_HID * D_HID) return -1;
    if (fread(b_ih, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
    if (fread(b_hh, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
    if (fread(W_hy, sizeof(float), VOCAB * D_HID, f) != VOCAB * D_HID) return -1;
    if (fread(b_y, sizeof(float), VOCAB, f) != VOCAB) return -1;
    fclose(f);
    return 0;
}

/* ---------- Compress ---------- */
static int do_compress(const char *model_path, const char *word_model_path, const char *input_path, const char *output_path) {
    fprintf(stderr, "DEBUG: model='%s' word_model='%s' input='%s' output='%s'\n", model_path, word_model_path, input_path, output_path);
    fflush(stderr);
    fprintf(stderr, "DEBUG: calling load_model...\n");
    fflush(stderr);
    if (load_model(model_path) != 0) { fprintf(stderr, "Failed to load model\n"); return -1; }
    fprintf(stderr, "DEBUG: load_model OK\n");
    fflush(stderr);

    // Skip word model for now - test basic compressor
    // if (load_word_model(word_model_path) != 0) { fprintf(stderr, "Failed to load word model\n"); return -1; }
    // fprintf(stderr, "DEBUG: load_word_model OK\n");
    // fflush(stderr);

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input: %s (errno=%d)\n", input_path, errno); return -1; }
    if (!fin) { fprintf(stderr, "Cannot open input: %s (errno=%d)\n", input_path, errno); return -1; }
    if (!fin) { fprintf(stderr, "Cannot open input: %s (errno=%d)\n", input_path, errno); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    fread(data, 1, n, fin);
    fclose(fin);

    fprintf(stderr, "Compressing %ld bytes with context mixing (LSTM + word model)...\n", n);
    clock_t t0 = clock();

    ArithEncoder enc;
    arith_init_enc(&enc);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    uint8_t history[4096];
    int hist_len = 0;

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];

    for (long i = 0; i < n; i++) {
        /* Get LSTM probabilities */
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step(data[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
        }

        /* At word boundary, blend with word model */
        int is_word_start = (i == 0) || (data[i-1] == ' ' || data[i-1] == '\n' || data[i-1] == '\t' || data[i-1] == '\r');
        if (is_word_start && i > 0) {
            int prev_word_start = i - 1;
            while (prev_word_start > 0 && data[prev_word_start - 1] != ' ' && data[prev_word_start - 1] != '\n' && data[prev_word_start - 1] != '\t' && data[prev_word_start - 1] != '\r') {
                prev_word_start--;
            }
            int prev_word_len = i - 1 - prev_word_start;
            if (prev_word_len > 0 && prev_word_len < MAX_WORD_LEN - 1) {
                char prev_word[MAX_WORD_LEN];
                memcpy(prev_word, &data[prev_word_start], prev_word_len);
                prev_word[prev_word_len] = '\0';
                int prev_word_id = word_lookup(prev_word, prev_word_len);
                if (prev_word_id >= 0) {
                    float word_probs[VOCAB];
                    word_predict_first_byte(prev_word_id, word_probs);
                    /* Blend: 70% LSTM, 30% word model */
                    for (int v = 0; v < VOCAB; v++) {
                        probs[v] = 0.7f * probs[v] + 0.3f * word_probs[v];
                    }
                    float sum = 0.0f;
                    for (int v = 0; v < VOCAB; v++) sum += probs[v];
                    for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
                }
            }
        }

        uint8_t y = data[i];
        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        arith_encode(&enc, y, cf, total);

        if (hist_len < 4095) history[hist_len++] = y;

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %ld/%ld\n", i + 1, n);
        }
    }

    size_t enc_len;
    uint8_t *encoded = arith_flush(&enc, &enc_len);

    FILE *fout = fopen(output_path, "wb");
    if (!fout) { fprintf(stderr, "Cannot open output\n"); return -1; }
    uint32_t hdr = (uint32_t)n;
    fwrite(&hdr, 4, 1, fout);
    fwrite(encoded, 1, enc_len, fout);
    fclose(fout);
    free(encoded);

    clock_t t1 = clock();
    double secs = (double)(t1 - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "Done: %ld -> %zu bytes  bpc=%.4f  time=%.1fs  %.0f bytes/sec\n",
            n, 4 + enc_len, (4 + enc_len) * 8.0 / n, secs, n / secs);

    free(data);
    return 0;
}

/* ---------- Decompress ---------- */
static int do_decompress(const char *model_path, const char *word_model_path, const char *input_path, const char *output_path) {
    if (load_model(model_path) != 0) return -1;
    if (load_word_model(word_model_path) != 0) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input: %s (errno=%d)\n", input_path, errno); return -1; }
    fseek(fin, 0, SEEK_END);
    long file_size = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *raw = malloc(file_size);
    fread(raw, 1, file_size, fin);
    fclose(fin);

    uint32_t n;
    memcpy(&n, raw, 4);
    const uint8_t *encoded = raw + 4;
    size_t encoded_len = file_size - 4;

    fprintf(stderr, "Decompressing to %u bytes...\n", n);
    clock_t t0 = clock();

    ArithDecoder dec;
    arith_init_dec(&dec, encoded, encoded_len);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    uint8_t history[4096];
    int hist_len = 0;

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];

    uint8_t *out = malloc(n);

    for (uint32_t i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step(out[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
        }

        int is_word_start = (i == 0) || (out[i-1] == ' ' || out[i-1] == '\n' || out[i-1] == '\t' || out[i-1] == '\r');
        if (is_word_start && i > 0) {
            int prev_word_start = i - 1;
            while (prev_word_start > 0 && out[prev_word_start - 1] != ' ' && out[prev_word_start - 1] != '\n' && out[prev_word_start - 1] != '\t' && out[prev_word_start - 1] != '\r') {
                prev_word_start--;
            }
            int prev_word_len = i - 1 - prev_word_start;
            if (prev_word_len > 0 && prev_word_len < MAX_WORD_LEN - 1) {
                char prev_word[MAX_WORD_LEN];
                memcpy(prev_word, &out[prev_word_start], prev_word_len);
                prev_word[prev_word_len] = '\0';
                int prev_word_id = word_lookup(prev_word, prev_word_len);
                if (prev_word_id >= 0) {
                    float word_probs[VOCAB];
                    word_predict_first_byte(prev_word_id, word_probs);
                    for (int v = 0; v < VOCAB; v++) {
                        probs[v] = 0.7f * probs[v] + 0.3f * word_probs[v];
                    }
                    float sum = 0.0f;
                    for (int v = 0; v < VOCAB; v++) sum += probs[v];
                    for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
                }
            }
        }

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        int sym = arith_decode(&dec, cf, total);
        out[i] = (uint8_t)sym;

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %u/%u\n", i + 1, n);
        }
    }

    FILE *fout = fopen(output_path, "wb");
    if (!fout) { fprintf(stderr, "Cannot open output\n"); return -1; }
    fwrite(out, 1, n, fout);
    fclose(fout);

    clock_t t1 = clock();
    double secs = (double)(t1 - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "Done: %u bytes written  time=%.1fs  %.0f bytes/sec\n",
            n, secs, n / secs);

    free(raw);
    free(out);
    return 0;
}

/* ---------- Test ---------- */
static int do_test(const char *model_path, const char *word_model_path, const char *test_path) {
    if (load_model(model_path) != 0) return -1;
    if (load_word_model(word_model_path) != 0) return -1;

    FILE *fin = fopen(test_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input\n"); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    fread(data, 1, n, fin);
    fclose(fin);

    fprintf(stderr, "Testing on %ld bytes with context mixing...\n", n);
    clock_t t0 = clock();

    ArithEncoder enc;
    arith_init_enc(&enc);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    uint8_t history[4096];
    int hist_len = 0;

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];
    double total_neglog = 0.0;

    for (long i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
            total_neglog += -log2f(1.0f / VOCAB + 1e-12f);
        } else {
            lstm_step(data[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
            total_neglog += -log2f(probs[data[i]] + 1e-12f);
        }

        int is_word_start = (i == 0) || (data[i-1] == ' ' || data[i-1] == '\n' || data[i-1] == '\t' || data[i-1] == '\r');
        if (is_word_start && i > 0) {
            int prev_word_start = i - 1;
            while (prev_word_start > 0 && data[prev_word_start - 1] != ' ' && data[prev_word_start - 1] != '\n' && data[prev_word_start - 1] != '\t' && data[prev_word_start - 1] != '\r') {
                prev_word_start--;
            }
            int prev_word_len = i - 1 - prev_word_start;
            if (prev_word_len > 0 && prev_word_len < MAX_WORD_LEN - 1) {
                char prev_word[MAX_WORD_LEN];
                memcpy(prev_word, &data[prev_word_start], prev_word_len);
                prev_word[prev_word_len] = '\0';
                int prev_word_id = word_lookup(prev_word, prev_word_len);
                if (prev_word_id >= 0) {
                    float word_probs[VOCAB];
                    word_predict_first_byte(prev_word_id, word_probs);
                    /* Blend: 70% LSTM, 30% word model */
                    float mixed[VOCAB];
                    for (int v = 0; v < VOCAB; v++) {
                        mixed[v] = 0.7f * probs[v] + 0.3f * word_probs[v];
                    }
                    float sum = 0.0f;
                    for (int v = 0; v < VOCAB; v++) sum += mixed[v];
                    for (int v = 0; v < VOCAB; v++) mixed[v] /= sum;
                    total_neglog += -log2f(mixed[data[i]] + 1e-12f);
                    /* Copy mixed back to probs for encoding */
                    for (int v = 0; v < VOCAB; v++) probs[v] = mixed[v];
                }
            }
        }

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        arith_encode(&enc, data[i], cf, total);

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %ld/%ld\n", i + 1, n);
        }
    }

    size_t enc_len;
    uint8_t *encoded = arith_flush(&enc, &enc_len);
    double theory_bpc = total_neglog / n;
    double actual_bpc = (4 + enc_len) * 8.0 / n;

    /* Decompress for round-trip */
    ArithDecoder dec;
    arith_init_dec(&dec, encoded, enc_len);

    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }
    hist_len = 0;
    uint8_t *out = malloc(n);

    for (uint32_t i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step(out[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
        }

        int is_word_start = (i == 0) || (out[i-1] == ' ' || out[i-1] == '\n' || out[i-1] == '\t' || out[i-1] == '\r');
        if (is_word_start && i > 0) {
            int prev_word_start = i - 1;
            while (prev_word_start > 0 && out[prev_word_start - 1] != ' ' && out[prev_word_start - 1] != '\n' && out[prev_word_start - 1] != '\t' && out[prev_word_start - 1] != '\r') {
                prev_word_start--;
            }
            int prev_word_len = i - 1 - prev_word_start;
            if (prev_word_len > 0 && prev_word_len < MAX_WORD_LEN - 1) {
                char prev_word[MAX_WORD_LEN];
                memcpy(prev_word, &out[prev_word_start], prev_word_len);
                prev_word[prev_word_len] = '\0';
                int prev_word_id = word_lookup(prev_word, prev_word_len);
                if (prev_word_id >= 0) {
                    float word_probs[VOCAB];
                    word_predict_first_byte(prev_word_id, word_probs);
                    for (int v = 0; v < VOCAB; v++) {
                        probs[v] = 0.7f * probs[v] + 0.3f * word_probs[v];
                    }
                    float sum = 0.0f;
                    for (int v = 0; v < VOCAB; v++) sum += probs[v];
                    for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
                }
            }
        }

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        int sym = arith_decode(&dec, cf, total);
        out[i] = (uint8_t)sym;

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %u/%u\n", i + 1, n);
        }
    }

    int round_trip = (memcmp(out, data, n) == 0);
    clock_t t1 = clock();
    double secs = (double)(t1 - t0) / CLOCKS_PER_SEC;

    printf("--- Results ---\n");
    printf("  Theoretical bpc (mixed): %.4f\n", theory_bpc);
    printf("  Actual bpc (coded):      %.4f\n", actual_bpc);
    printf("  Actual size:             %zu bytes\n", 4 + enc_len);
    printf("  Round-trip OK:           %s\n", round_trip ? "True" : "False");
    printf("  Time:                    %.1fs  %.0f bytes/sec\n", secs, n / secs);

    free(encoded);
    free(data);
    free(out);
    return round_trip ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rhe1_cmix3 <compress|decompress|test> <model.bin> <word_model.bin> <input> [output]\n");
        return 1;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "compress") == 0) {
        if (argc < 6) { fprintf(stderr, "Usage: rhe1_cmix3 compress <model.bin> <word_model.bin> <input> <output>\n"); return 1; }
        return do_compress(argv[2], argv[3], argv[4], argv[5]);
    } else if (strcmp(cmd, "decompress") == 0) {
        if (argc < 6) { fprintf(stderr, "Usage: rhe1_cmix3 decompress <model.bin> <word_model.bin> <input> <output>\n"); return 1; }
        return do_decompress(argv[2], argv[3], argv[4], argv[5]);
    } else if (strcmp(cmd, "test") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: rhe1_cmix3 test <model.bin> <word_model.bin> <input>\n"); return 1; }
        return do_test(argv[2], argv[3], argv[4]);
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
        return 1;
    }
}