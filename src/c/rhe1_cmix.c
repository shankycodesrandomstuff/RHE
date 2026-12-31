/*
 * RHE1 Context-Mixing Compressor — C implementation
 *
 * Combines:
 *   - Byte-level LSTM (long-range semantic context)
 *   - PPM context models (order 0, 1, 2, 5, 8) (short-range byte context)
 *   - Logistic mixer with online weight adaptation
 *
 * Usage:
 *   gcc -O3 -march=native -o rhe1_cmix rhe1_cmix.c -lm
 *   ./rhe1_cmix compress model.bin input output.bin
 *   ./rhe1_cmix decompress model.bin input.bin output
 *   ./rhe1_cmix test model.bin test_file
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#define VOCAB 256
#define D_EMB 128
#define D_HID 256
#define NUM_MODELS 5   /* LSTM + PPM-0 + PPM-1 + PPM-2 + PPM-5 */

/* Arithmetic coder */
#define AC_TOP 0xFFFFFFFFu
#define AC_HALF (1u << 31)
#define AC_FIRST_QTR (1u << 30)
#define AC_THIRD_QTR (3u << 30)

/* Context mixing */
#define MIX_LR 2.0f
#define MIX_NUM_MODELS 5   /* LSTM + PPM-0 + PPM-1 + PPM-2 + PPM-5 */
#define MIX_LSTM_INIT_WEIGHT 3.0f  /* Start strongly favoring LSTM */

/* Model parameters (float32) */
static float W_e[VOCAB * D_EMB];
static float W_ih[4 * D_HID * D_EMB];
static float W_hh[4 * D_HID * D_HID];
static float b_ih[4 * D_HID];
static float b_hh[4 * D_HID];
static float W_hy[VOCAB * D_HID];
static float b_y[VOCAB];

/* PPM context models: one per order */
typedef struct {
    int order;
    int table_size;
    int32_t *counts;   /* [table_size][VOCAB+1], last index = total */
} PPMModel;

static PPMModel ppm_models[NUM_MODELS - 1];  /* PPM-0, PPM-1, PPM-2, PPM-5 */

/* Logistic mixer weights */
static float mix_weights[MIX_NUM_MODELS];

/* AVX2 helpers */
static inline float hsum256(__m256 v) {
    float tmp[8] __attribute__((aligned(32)));
    _mm256_store_ps(tmp, v);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

/* ---------- PPM model ---------- */
static uint32_t hash_context(const uint8_t *ctx, int len) {
    uint32_t h = 0;
    for (int i = 0; i < len; i++) {
        h = (h * 131 + ctx[i]) & 0xFFFFFFFFu;
    }
    return h;
}

static void ppm_init(PPMModel *ppm, int order, int table_size) {
    ppm->order = order;
    ppm->table_size = table_size;
    ppm->counts = calloc((size_t)table_size * (VOCAB + 1), sizeof(int32_t));
}

static void ppm_reset(PPMModel *ppm) {
    memset(ppm->counts, 0, (size_t)ppm->table_size * (VOCAB + 1) * sizeof(int32_t));
}

static void ppm_update(PPMModel *ppm, const uint8_t *history, int hist_len, uint8_t symbol) {
    if (ppm->order == 0) {
        uint32_t idx = 0;
        ppm->counts[idx * (VOCAB + 1) + symbol]++;
        ppm->counts[idx * (VOCAB + 1) + VOCAB]++;
        return;
    }
    int start = hist_len < ppm->order ? 0 : hist_len - ppm->order;
    for (int i = start; i < hist_len; i++) {
        int ctx_len = hist_len - i;
        if (ctx_len > ppm->order) ctx_len = ppm->order;
        uint32_t idx = hash_context(&history[i], ctx_len) % ppm->table_size;
        ppm->counts[idx * (VOCAB + 1) + symbol]++;
        ppm->counts[idx * (VOCAB + 1) + VOCAB]++;
    }
}

static void ppm_predict(PPMModel *ppm, const uint8_t *history, int hist_len, float *probs) {
    if (ppm->order == 0) {
        uint32_t idx = 0;
        int32_t total = ppm->counts[idx * (VOCAB + 1) + VOCAB];
        if (total == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            for (int v = 0; v < VOCAB; v++) {
                probs[v] = (float)(ppm->counts[idx * (VOCAB + 1) + v] + 1) / (float)(total + VOCAB);
            }
        }
        return;
    }

    /* PPM with exclusion: gather from all orders, exclude seen symbols */
    float combined[VOCAB];
    int excluded[VOCAB];
    int excluded_count = 0;

    for (int v = 0; v < VOCAB; v++) {
        combined[v] = 0.0f;
        excluded[v] = 0;
    }

    int found = 0;
    for (int depth = ppm->order; depth >= 0; depth--) {
        int start = hist_len < depth ? 0 : hist_len - depth;
        int ctx_len = hist_len - start;
        if (ctx_len > depth) ctx_len = depth;
        if (ctx_len == 0 && depth > 0) continue;

        uint32_t idx = hash_context(&history[start], ctx_len) % ppm->table_size;
        int32_t total = ppm->counts[idx * (VOCAB + 1) + VOCAB];
        int32_t avail_total = 0;
        float avail_counts[VOCAB];

        for (int v = 0; v < VOCAB; v++) {
            if (!excluded[v]) {
                avail_counts[v] = (float)ppm->counts[idx * (VOCAB + 1) + v];
                avail_total += ppm->counts[idx * (VOCAB + 1) + v];
            } else {
                avail_counts[v] = 0.0f;
            }
        }

        if (avail_total > 0) {
            float escape_prob = (float)(total - avail_total) / (float)(total + 1);
            float symbol_mass = 1.0f - escape_prob;
            for (int v = 0; v < VOCAB; v++) {
                if (!excluded[v]) {
                    combined[v] += symbol_mass * avail_counts[v] / (float)avail_total;
                }
            }
            /* Mark seen symbols as excluded for lower orders */
            for (int v = 0; v < VOCAB; v++) {
                if (!excluded[v] && ppm->counts[idx * (VOCAB + 1) + v] > 0) {
                    excluded[v] = 1;
                    excluded_count++;
                }
            }
            found = 1;
            break;
        }
    }

    if (!found) {
        for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        return;
    }

    /* Normalize */
    float sum = 0.0f;
    for (int v = 0; v < VOCAB; v++) sum += combined[v];
    if (sum > 0.0f) {
        for (int v = 0; v < VOCAB; v++) probs[v] = combined[v] / sum;
    } else {
        for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
    }
}

/* ---------- Logistic mixer ---------- */
static void mixer_init(void) {
    mix_weights[0] = MIX_LSTM_INIT_WEIGHT;  /* Favor LSTM initially */
    for (int i = 1; i < MIX_NUM_MODELS; i++) mix_weights[i] = 0.0f;
}

static void mixer_mix(float **model_probs, float *mixed_probs) {
    /* Linear probability mixing: p_mixed = sum(w[m] * p_m[v]) / sum(w[m]) */
    float wsum = 0.0f;
    for (int m = 0; m < MIX_NUM_MODELS; m++) wsum += mix_weights[m];
    if (wsum <= 0.0f) {
        for (int v = 0; v < VOCAB; v++) mixed_probs[v] = 1.0f / VOCAB;
        return;
    }
    for (int v = 0; v < VOCAB; v++) {
        float acc = 0.0f;
        for (int m = 0; m < MIX_NUM_MODELS; m++) {
            acc += mix_weights[m] * model_probs[m][v];
        }
        mixed_probs[v] = acc / wsum;
    }
}

static void mixer_update(float **model_probs, uint8_t actual) {
    float mixed[VOCAB];
    mixer_mix(model_probs, mixed);
    float p_mixed_actual = mixed[actual];
    for (int m = 0; m < MIX_NUM_MODELS; m++) {
        float p_m_actual = model_probs[m][actual];
        float error = p_m_actual - p_mixed_actual;
        mix_weights[m] += MIX_LR * error;
        /* Clamp weight to non-negative */
        if (mix_weights[m] < 0.0f) mix_weights[m] = 0.0f;
    }
}

/* ---------- LSTM (same as before) ---------- */
static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void lstm_step(uint8_t x_byte, float *h, float *c, float *logits) {
    const float *x = &W_e[x_byte * D_EMB];

    float gates[4 * D_HID];
    for (int g = 0; g < 4 * D_HID; g++) gates[g] = b_ih[g] + b_hh[g];

    /* W_ih @ x (AVX2) */
    for (int g = 0; g < 4 * D_HID; g++) {
        __m256 sum = _mm256_setzero_ps();
        for (int e = 0; e < D_EMB; e += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_ih[g * D_EMB + e]);
            __m256 x_val = _mm256_loadu_ps(&x[e]);
            sum = _mm256_fmadd_ps(w_val, x_val, sum);
        }
        gates[g] += hsum256(sum);
    }

    /* W_hh @ h (AVX2) */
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

    /* Output logits (AVX2) */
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

/* ---------- Arithmetic coder ---------- */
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
static int do_compress(const char *model_path, const char *input_path, const char *output_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input\n"); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    fread(data, 1, n, fin);
    fclose(fin);

    /* Initialize PPM models */
    int ppm_orders[] = {0, 1, 2, 5};
    int ppm_table_sizes[] = {1, 1 << 10, 1 << 12, 1 << 14};
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) {
        ppm_init(&ppm_models[i], ppm_orders[i], ppm_table_sizes[i]);
    }
    mixer_init();

    fprintf(stderr, "Compressing %ld bytes with context mixing...\n", n);
    clock_t t0 = clock();

    ArithEncoder enc;
    arith_init_enc(&enc);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    uint8_t history[4096];
    int hist_len = 0;

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];

    /* Model probs array for mixer */
    float *model_probs[MIX_NUM_MODELS];
    float probs_buf[MIX_NUM_MODELS][VOCAB];
    for (int m = 0; m < MIX_NUM_MODELS; m++) model_probs[m] = probs_buf[m];

    for (long i = 0; i < n; i++) {
        /* --- Model 0: LSTM --- */
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] = 1.0f / VOCAB;
        } else {
            lstm_step(data[i - 1], h, c, probs_buf[0]);
            /* Convert logits to probs */
            float max_val = probs_buf[0][0];
            for (int v = 1; v < VOCAB; v++) if (probs_buf[0][v] > max_val) max_val = probs_buf[0][v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs_buf[0][v] = expf(probs_buf[0][v] - max_val); sum += probs_buf[0][v]; }
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] /= sum;
        }

        /* --- Models 1-4: PPM --- */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_predict(&ppm_models[m - 1], history, hist_len, probs_buf[m]);
        }

        /* --- Mix --- */
        mixer_mix(model_probs, probs);

        /* --- Encode --- */
        uint8_t y = data[i];
        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        arith_encode(&enc, y, cf, total);

        /* --- Update models --- */
        mixer_update(model_probs, y);  /* ADAPT MIXER WEIGHTS */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_update(&ppm_models[m - 1], history, hist_len, y);
        }
        if (hist_len < 4095) history[hist_len++] = y;

        if ((i + 1) % 50000 == 0) {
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

    /* Cleanup */
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) free(ppm_models[i].counts);
    free(data);
    return 0;
}

/* ---------- Decompress ---------- */
static int do_decompress(const char *model_path, const char *input_path, const char *output_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input\n"); return -1; }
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

    /* Initialize PPM models */
    int ppm_orders[] = {0, 1, 2, 5};
    int ppm_table_sizes[] = {1, 1 << 10, 1 << 12, 1 << 14};
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) {
        ppm_init(&ppm_models[i], ppm_orders[i], ppm_table_sizes[i]);
    }
    mixer_init();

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
    float *model_probs[MIX_NUM_MODELS];
    float probs_buf[MIX_NUM_MODELS][VOCAB];
    for (int m = 0; m < MIX_NUM_MODELS; m++) model_probs[m] = probs_buf[m];

    uint8_t *out = malloc(n);

    for (uint32_t i = 0; i < n; i++) {
        /* --- Model 0: LSTM --- */
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] = 1.0f / VOCAB;
        } else {
            lstm_step(out[i - 1], h, c, probs_buf[0]);
            float max_val = probs_buf[0][0];
            for (int v = 1; v < VOCAB; v++) if (probs_buf[0][v] > max_val) max_val = probs_buf[0][v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs_buf[0][v] = expf(probs_buf[0][v] - max_val); sum += probs_buf[0][v]; }
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] /= sum;
        }

        /* --- Models 1-4: PPM --- */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_predict(&ppm_models[m - 1], history, hist_len, probs_buf[m]);
        }

        /* --- Mix --- */
        mixer_mix(model_probs, probs);

        /* --- Decode --- */
        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        int sym = arith_decode(&dec, cf, total);
        out[i] = (uint8_t)sym;

        /* --- Update models --- */
        mixer_update(model_probs, out[i]);  /* ADAPT MIXER WEIGHTS */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_update(&ppm_models[m - 1], history, hist_len, out[i]);
        }
        if (hist_len < 4095) history[hist_len++] = out[i];

        if ((i + 1) % 50000 == 0) {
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

    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) free(ppm_models[i].counts);
    free(raw);
    free(out);
    return 0;
}

/* ---------- Test ---------- */
static int do_test(const char *model_path, const char *test_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(test_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input\n"); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    fread(data, 1, n, fin);
    fclose(fin);

    /* Initialize PPM models */
    int ppm_orders[] = {0, 1, 2, 5};
    int ppm_table_sizes[] = {1, 1 << 10, 1 << 12, 1 << 14};
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) {
        ppm_init(&ppm_models[i], ppm_orders[i], ppm_table_sizes[i]);
    }
    mixer_init();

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

    float *model_probs[MIX_NUM_MODELS];
    float probs_buf[MIX_NUM_MODELS][VOCAB];
    for (int m = 0; m < MIX_NUM_MODELS; m++) model_probs[m] = probs_buf[m];

    for (long i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] = 1.0f / VOCAB;
            total_neglog += -log2f(1.0f / VOCAB + 1e-12f);
        } else {
            lstm_step(data[i - 1], h, c, probs_buf[0]);
            float max_val = probs_buf[0][0];
            for (int v = 1; v < VOCAB; v++) if (probs_buf[0][v] > max_val) max_val = probs_buf[0][v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs_buf[0][v] = expf(probs_buf[0][v] - max_val); sum += probs_buf[0][v]; }
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] /= sum;
            total_neglog += -log2f(probs_buf[0][data[i]] + 1e-12f);
        }

        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_predict(&ppm_models[m - 1], history, hist_len, probs_buf[m]);
        }

        mixer_mix(model_probs, probs);
        uint8_t y = data[i];
        total_neglog += -log2f(probs[y] + 1e-12f);

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        arith_encode(&enc, y, cf, total);

        /* --- Update models --- */
        mixer_update(model_probs, y);  /* ADAPT MIXER WEIGHTS */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_update(&ppm_models[m - 1], history, hist_len, y);
        }
        if (hist_len < 4095) history[hist_len++] = y;

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %ld/%ld\n", i + 1, n);
        }
    }

    size_t enc_len;
    uint8_t *encoded = arith_flush(&enc, &enc_len);
    double theory_bpc = total_neglog / n;
    double actual_bpc = (4 + enc_len) * 8.0 / n;

    /* Decompress for round-trip check */
    ArithDecoder dec;
    arith_init_dec(&dec, encoded, enc_len);

    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }
    hist_len = 0;
    uint8_t *out = malloc(n);

    for (uint32_t i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] = 1.0f / VOCAB;
        } else {
            lstm_step(out[i - 1], h, c, probs_buf[0]);
            float max_val = probs_buf[0][0];
            for (int v = 1; v < VOCAB; v++) if (probs_buf[0][v] > max_val) max_val = probs_buf[0][v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs_buf[0][v] = expf(probs_buf[0][v] - max_val); sum += probs_buf[0][v]; }
            for (int v = 0; v < VOCAB; v++) probs_buf[0][v] /= sum;
        }

        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_predict(&ppm_models[m - 1], history, hist_len, probs_buf[m]);
        }

        mixer_mix(model_probs, probs);

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        int sym = arith_decode(&dec, cf, total);
        out[i] = (uint8_t)sym;

        /* --- Update models --- */
        mixer_update(model_probs, out[i]);  /* ADAPT MIXER WEIGHTS */
        for (int m = 1; m < MIX_NUM_MODELS; m++) {
            ppm_update(&ppm_models[m - 1], history, hist_len, out[i]);
        }
        if (hist_len < 4095) history[hist_len++] = out[i];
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
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) free(ppm_models[i].counts);
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) free(ppm_models[i].counts);
    free(encoded);
    free(data);
    free(out);
    for (int i = 0; i < MIX_NUM_MODELS - 1; i++) free(ppm_models[i].counts);
    return round_trip ? 0 : 1;
}

/* ---------- Main ---------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rhe1_cmix <compress|decompress|test> <model.bin> <input> [output]\n");
        return 1;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "compress") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: rhe1_cmix compress <model.bin> <input> <output>\n"); return 1; }
        return do_compress(argv[2], argv[3], argv[4]);
    } else if (strcmp(cmd, "decompress") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: rhe1_cmix decompress <model.bin> <input> <output>\n"); return 1; }
        return do_decompress(argv[2], argv[3], argv[4]);
    } else if (strcmp(cmd, "test") == 0) {
        if (argc < 4) { fprintf(stderr, "Usage: rhe1_cmix test <model.bin> <input>\n"); return 1; }
        return do_test(argv[2], argv[3]);
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
        return 1;
    }
}