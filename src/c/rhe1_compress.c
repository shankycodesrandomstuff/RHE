/*
 * RHE1 Neural Compressor — C implementation for fast CPU encode/decode.
 *
 * Usage:
 *   gcc -O3 -march=native -o rhe1_compress rhe1_compress.c -lm
 *   ./rhe1_compress compress model.bin input_file output.bin
 *   ./rhe1_compress decompress model.bin input.bin output_file
 *   ./rhe1_compress test model.bin test_file
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

/* ---------- Hyperparameters (must match Python) ---------- */
#define VOCAB 256
#define D_EMB 128
#define D_HID 256

/* ---------- AVX2 helpers ---------- */
/* Horizontal sum of 8 floats in an __m256 register */
static inline float hsum256(__m256 v) {
    float tmp[8] __attribute__((aligned(32)));
    _mm256_store_ps(tmp, v);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

/* ---------- Arithmetic coder (32-bit) ---------- */
#define AC_TOP 0xFFFFFFFFu
#define AC_HALF (1u << 31)
#define AC_FIRST_QTR (1u << 30)
#define AC_THIRD_QTR (3u << 30)

/* ---------- Model parameters ---------- */
static float W_e[VOCAB * D_EMB];        /* embedding (float32) */
static float W_ih[4 * D_HID * D_EMB];   /* LSTM input weights (float32) */
static float W_hh[4 * D_HID * D_HID];   /* LSTM recurrent weights (float32) */
static float b_ih[4 * D_HID];           /* LSTM input bias (float32) */
static float b_hh[4 * D_HID];           /* LSTM recurrent bias (float32) */
static float W_hy[VOCAB * D_HID];       /* output weights (float32) */
static float b_y[VOCAB];                /* output bias (float32) */

/* int8 quantized parameters */
static int8_t W_e_q[VOCAB * D_EMB];
static int8_t W_ih_q[4 * D_HID * D_EMB];
static int8_t W_hh_q[4 * D_HID * D_HID];
static int8_t b_ih_q[4 * D_HID];
static int8_t b_hh_q[4 * D_HID];
static int8_t W_hy_q[VOCAB * D_HID];
static int8_t b_y_q[VOCAB];
static float W_e_scales[VOCAB];           /* per-row scales for embedding */
static float W_ih_scales[4 * D_HID];      /* per-row scales for W_ih */
static float W_hh_scales[4 * D_HID];      /* per-row scales for W_hh */
static float b_ih_scale, b_hh_scale;      /* per-tensor scales for biases */
static float W_hy_scales[VOCAB];          /* per-row scales for W_hy */
static float b_y_scale;                   /* per-tensor scale for output bias */
static int model_is_int8 = 0;

/* ---------- Model loading ---------- */
static int load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open model: %s\n", path); return -1; }

    char magic[4];
    int32_t d_emb, d_hid, vocab;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RHE1", 4) != 0) {
        fprintf(stderr, "Bad model magic\n"); return -1;
    }
    if (fread(&d_emb, 4, 1, f) != 1 || d_emb != D_EMB) {
        fprintf(stderr, "Bad D_EMB\n"); return -1;
    }
    if (fread(&d_hid, 4, 1, f) != 1 || d_hid != D_HID) {
        fprintf(stderr, "Bad D_HID\n"); return -1;
    }
    if (fread(&vocab, 4, 1, f) != 1 || vocab != VOCAB) {
        fprintf(stderr, "Bad VOCAB\n"); return -1;
    }

    /* Read format flag: 0 = float32, 1 = int8 */
    int32_t fmt_flag;
    if (fread(&fmt_flag, 4, 1, f) != 1) {
        fprintf(stderr, "Bad format flag\n"); return -1;
    }
    model_is_int8 = (fmt_flag != 0);

    if (model_is_int8) {
        /* Read int8 quantized weights + scales */
        if (fread(W_e_q, sizeof(int8_t), VOCAB * D_EMB, f) != VOCAB * D_EMB) return -1;
        if (fread(W_ih_q, sizeof(int8_t), 4 * D_HID * D_EMB, f) != 4 * D_HID * D_EMB) return -1;
        if (fread(W_hh_q, sizeof(int8_t), 4 * D_HID * D_HID, f) != 4 * D_HID * D_HID) return -1;
        if (fread(b_ih_q, sizeof(int8_t), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(b_hh_q, sizeof(int8_t), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(W_hy_q, sizeof(int8_t), VOCAB * D_HID, f) != VOCAB * D_HID) return -1;
        if (fread(b_y_q, sizeof(int8_t), VOCAB, f) != VOCAB) return -1;
        /* Per-row scales */
        if (fread(W_e_scales, sizeof(float), VOCAB, f) != VOCAB) return -1;
        if (fread(W_ih_scales, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(W_hh_scales, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(W_hy_scales, sizeof(float), VOCAB, f) != VOCAB) return -1;
        /* Per-tensor bias scales */
        if (fread(&b_ih_scale, sizeof(float), 1, f) != 1) return -1;
        if (fread(&b_hh_scale, sizeof(float), 1, f) != 1) return -1;
        if (fread(&b_y_scale, sizeof(float), 1, f) != 1) return -1;

        /* Dequantize embedding to float32 for lookup */
        for (int i = 0; i < VOCAB * D_EMB; i++) {
            W_e[i] = (float)W_e_q[i] * W_e_scales[i / D_EMB];
        }
    } else {
        /* Read float32 weights */
        if (fread(W_e, sizeof(float), VOCAB * D_EMB, f) != VOCAB * D_EMB) return -1;
        if (fread(W_ih, sizeof(float), 4 * D_HID * D_EMB, f) != 4 * D_HID * D_EMB) return -1;
        if (fread(W_hh, sizeof(float), 4 * D_HID * D_HID, f) != 4 * D_HID * D_HID) return -1;
        if (fread(b_ih, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(b_hh, sizeof(float), 4 * D_HID, f) != 4 * D_HID) return -1;
        if (fread(W_hy, sizeof(float), VOCAB * D_HID, f) != VOCAB * D_HID) return -1;
        if (fread(b_y, sizeof(float), VOCAB, f) != VOCAB) return -1;
    }

    fclose(f);
    return 0;
}

/* ---------- Math ---------- */
static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ---------- LSTM forward (single step) ---------- */
/* x_byte: input byte 0-255
   h, c: hidden/cell state (in/out, D_HID each)
   logits: output (VOCAB,)
 */
static void lstm_step(uint8_t x_byte, float *h, float *c, float *logits) {
    /* Embedding lookup */
    const float *x = &W_e[x_byte * D_EMB];

    /* Gates: i, f, g, o */
    float gates[4 * D_HID];
    for (int g = 0; g < 4 * D_HID; g++) gates[g] = b_ih[g] + b_hh[g];

    /* W_ih @ x (AVX2: 1024 x 128 @ 128 -> 1024) */
    for (int g = 0; g < 4 * D_HID; g++) {
        __m256 sum = _mm256_setzero_ps();
        for (int e = 0; e < D_EMB; e += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_ih[g * D_EMB + e]);
            __m256 x_val = _mm256_loadu_ps(&x[e]);
            sum = _mm256_fmadd_ps(w_val, x_val, sum);
        }
        gates[g] += hsum256(sum);
    }

    /* W_hh @ h (AVX2: 1024 x 256 @ 256 -> 1024) */
    for (int g = 0; g < 4 * D_HID; g++) {
        __m256 sum = _mm256_setzero_ps();
        for (int hid = 0; hid < D_HID; hid += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_hh[g * D_HID + hid]);
            __m256 h_val = _mm256_loadu_ps(&h[hid]);
            sum = _mm256_fmadd_ps(w_val, h_val, sum);
        }
        gates[g] += hsum256(sum);
    }

    /* Activations */
    float i_gate[D_HID], f_gate[D_HID], g_gate[D_HID], o_gate[D_HID];
    for (int k = 0; k < D_HID; k++) {
        i_gate[k] = sigmoidf(gates[k]);
        f_gate[k] = sigmoidf(gates[D_HID + k]);
        g_gate[k] = tanhf(gates[2 * D_HID + k]);
        o_gate[k] = sigmoidf(gates[3 * D_HID + k]);
    }

    /* Cell and hidden */
    float c_new[D_HID], h_new[D_HID];
    for (int k = 0; k < D_HID; k++) {
        c_new[k] = f_gate[k] * c[k] + i_gate[k] * g_gate[k];
        h_new[k] = o_gate[k] * tanhf(c_new[k]);
    }

    /* Output logits (AVX2: 256 x 256 @ 256 -> 256) */
    for (int v = 0; v < VOCAB; v++) {
        __m256 sum = _mm256_setzero_ps();
        for (int k = 0; k < D_HID; k += 8) {
            __m256 w_val = _mm256_loadu_ps(&W_hy[v * D_HID + k]);
            __m256 h_val = _mm256_loadu_ps(&h_new[k]);
            sum = _mm256_fmadd_ps(w_val, h_val, sum);
        }
        logits[v] = b_y[v] + hsum256(sum);
    }

    /* Copy back state */
    memcpy(h, h_new, D_HID * sizeof(float));
    memcpy(c, c_new, D_HID * sizeof(float));
}

/* Helper: clamp int */
static inline int clampi(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* ---------- LSTM forward (int8 quantized) ---------- */
/* Uses int8 weights with int32 accumulation for MACs.
 * h, c kept in float32 for recurrent state precision.
 * x (embedding output) is int8 for cache-friendly access. */
static void lstm_step_int8(uint8_t x_byte, float *h, float *c, float *logits) {
    /* Int8 embedding lookup */
    const int8_t *x_q = &W_e_q[x_byte * D_EMB];

    /* Gates: i, f, g, o — accumulate in int32 (computed below with separate scales) */

    /* W_ih @ x_q: int8 × int8 → int32 */

    /* W_hh @ h: convert h to int8 on-the-fly, int8 × int8 → int32 */
    int8_t h_q[D_HID];
    float h_abs_max = 0.0f;
    for (int k = 0; k < D_HID; k++) {
        float av = fabsf(h[k]);
        if (av > h_abs_max) h_abs_max = av;
    }
    float h_scale = (h_abs_max > 0.0f) ? (h_abs_max / 127.0f) : 1.0f;
    for (int k = 0; k < D_HID; k++) {
        h_q[k] = (int8_t)clampi(roundf(h[k] / h_scale), -127, 127);
    }

    /* Compute gates with separate per-row scales for W_ih and W_hh contributions */
    float gates_f[4 * D_HID];
    for (int g = 0; g < 4 * D_HID; g++) {
        int32_t acc_ih = 0;
        int32_t acc_hh = 0;
        for (int e = 0; e < D_EMB; e++) {
            acc_ih += (int32_t)W_ih_q[g * D_EMB + e] * (int32_t)x_q[e];
        }
        for (int hid = 0; hid < D_HID; hid++) {
            acc_hh += (int32_t)W_hh_q[g * D_HID + hid] * (int32_t)h_q[hid];
        }
        float ih_scale = W_ih_scales[g] * W_e_scales[x_byte];
        float hh_scale = W_hh_scales[g] * h_scale;
        gates_f[g] = (float)acc_ih * ih_scale + (float)acc_hh * hh_scale
                   + (float)b_ih_q[g] * b_ih_scale + (float)b_hh_q[g] * b_hh_scale;
    }

    /* Activations */
    float i_gate[D_HID], f_gate[D_HID], g_gate[D_HID], o_gate[D_HID];
    for (int k = 0; k < D_HID; k++) {
        i_gate[k] = sigmoidf(gates_f[k]);
        f_gate[k] = sigmoidf(gates_f[D_HID + k]);
        g_gate[k] = tanhf(gates_f[2 * D_HID + k]);
        o_gate[k] = sigmoidf(gates_f[3 * D_HID + k]);
    }

    /* Cell and hidden */
    float c_new[D_HID], h_new[D_HID];
    for (int k = 0; k < D_HID; k++) {
        c_new[k] = f_gate[k] * c[k] + i_gate[k] * g_gate[k];
        h_new[k] = o_gate[k] * tanhf(c_new[k]);
    }

    /* Output logits: W_hy @ h_new, int8 × int8 → int32 */
    int8_t h_new_q[D_HID];
    float hn_abs_max = 0.0f;
    for (int k = 0; k < D_HID; k++) {
        float av = fabsf(h_new[k]);
        if (av > hn_abs_max) hn_abs_max = av;
    }
    float hn_scale = (hn_abs_max > 0.0f) ? (hn_abs_max / 127.0f) : 1.0f;
    for (int k = 0; k < D_HID; k++) {
        h_new_q[k] = (int8_t)clampi(roundf(h_new[k] / hn_scale), -127, 127);
    }

    for (int v = 0; v < VOCAB; v++) {
        int32_t acc = 0;
        for (int k = 0; k < D_HID; k++) {
            acc += (int32_t)W_hy_q[v * D_HID + k] * (int32_t)h_new_q[k];
        }
        logits[v] = (float)acc * (W_hy_scales[v] * hn_scale) + (float)b_y_q[v] * b_y_scale;
    }

    /* Copy back state */
    memcpy(h, h_new, D_HID * sizeof(float));
    memcpy(c, c_new, D_HID * sizeof(float));
}

/* Dispatch: select float32 AVX2 or int8 quantized LSTM step */
static inline void lstm_step_dispatch(uint8_t x_byte, float *h, float *c, float *logits) {
    if (model_is_int8) {
        lstm_step_int8(x_byte, h, c, logits);
    } else {
        lstm_step(x_byte, h, c, logits);
    }
}

/* ---------- Softmax ---------- */
static void softmaxf(const float *logits, float *probs) {
    float max_val = logits[0];
    for (int v = 1; v < VOCAB; v++) if (logits[v] > max_val) max_val = logits[v];

    float sum = 0.0f;
    for (int v = 0; v < VOCAB; v++) {
        probs[v] = expf(logits[v] - max_val);
        sum += probs[v];
    }
    for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
}

/* ---------- probs_to_freqs ---------- */
static void probs_to_freqs(const float *probs, uint32_t *freqs, uint32_t *cf) {
    uint32_t total = 0;
    for (int v = 0; v < VOCAB; v++) {
        /* Scale to 65536 range with min_freq=1 */
        uint32_t f = (uint32_t)(probs[v] * (65536u - VOCAB) + 0.5f) + 1;
        freqs[v] = f;
        total += f;
    }
    /* Normalize to exactly 65536 */
    int32_t diff = (int32_t)65536 - (int32_t)total;
    if (diff != 0) {
        /* Adjust the most probable symbol */
        int best = 0;
        for (int v = 1; v < VOCAB; v++) if (probs[v] > probs[best]) best = v;
        freqs[best] += (uint32_t)diff;
    }

    /* Cumulative frequencies */
    cf[0] = 0;
    uint32_t acc = 0;
    for (int v = 0; v < VOCAB; v++) {
        acc += freqs[v];
        cf[v + 1] = acc;
    }
}

/* ---------- Arithmetic encoder ---------- */
typedef struct {
    uint32_t low, high;
    uint32_t pending_bits;
    uint8_t *bits;
    size_t bits_count, bits_cap;
} ArithEncoder;

static void arith_init_enc(ArithEncoder *e) {
    e->low = 0;
    e->high = AC_TOP;
    e->pending_bits = 0;
    e->bits_count = 0;
    e->bits_cap = 1 << 20;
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
        if (e->high < AC_HALF) {
            arith_emit_bit(e, 0);
        } else if (e->low >= AC_HALF) {
            arith_emit_bit(e, 1);
            e->low -= AC_HALF;
            e->high -= AC_HALF;
        } else if (e->low >= AC_FIRST_QTR && e->high < AC_THIRD_QTR) {
            e->pending_bits++;
            e->low -= AC_FIRST_QTR;
            e->high -= AC_FIRST_QTR;
        } else {
            break;
        }
        e->low = (e->low * 2) & AC_TOP;
        e->high = ((e->high * 2) + 1) & AC_TOP;
    }
}

static uint8_t *arith_flush(ArithEncoder *e, size_t *out_len) {
    /* Standard arithmetic coding flush: output precision + 8 bits
     * (40 bits) to fully specify the final interval. Each bit is the
     * top bit of the current low, followed by renormalization.
     * Using 40 bits (rather than the theoretical minimum of 33) provides
     * extra disambiguation for larger files where the final interval
     * may span multiple symbol boundaries. */
    for (int i = 0; i < 40; i++) {
        int bit = (e->low >= AC_HALF) ? 1 : 0;
        arith_emit_bit(e, bit);
        if (bit) {
            e->low -= AC_HALF;
            e->high -= AC_HALF;
        }
        e->low = (e->low * 2) & AC_TOP;
        e->high = ((e->high * 2) + 1) & AC_TOP;
    }

    /* Pack bits into bytes (MSB first, pad with zeros) */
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

/* ---------- Arithmetic decoder ---------- */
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
    d->data = data;
    d->data_len = data_len;
    d->bit_pos = 0;
    d->value = 0;
    for (int i = 0; i < 32; i++) d->value = (d->value << 1) | arith_read_bit(d);
    d->low = 0;
    d->high = AC_TOP;
}

static int arith_decode(ArithDecoder *d, const uint32_t *cf, uint32_t total) {
    uint64_t range = (uint64_t)d->high - d->low + 1;
    uint32_t cum = (uint32_t)((((uint64_t)d->value - d->low + 1) * (uint64_t)total - 1) / range);

    /* Binary search for symbol: find largest s such that cf[s] <= cum */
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
        if (d->high < AC_HALF) {
            /* pass */
        } else if (d->low >= AC_HALF) {
            d->value -= AC_HALF;
            d->low -= AC_HALF;
            d->high -= AC_HALF;
        } else if (d->low >= AC_FIRST_QTR && d->high < AC_THIRD_QTR) {
            d->value -= AC_FIRST_QTR;
            d->low -= AC_FIRST_QTR;
            d->high -= AC_FIRST_QTR;
        } else {
            break;
        }
        d->low = (d->low * 2) & AC_TOP;
        d->high = ((d->high * 2) + 1) & AC_TOP;
        d->value = ((d->value * 2) + arith_read_bit(d)) & AC_TOP;
    }

    return sym;
}

/* ---------- Compress ---------- */
static int do_compress(const char *model_path, const char *input_path, const char *output_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input: %s\n", input_path); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    if (fread(data, 1, n, fin) != n) { fprintf(stderr, "Read error\n"); return -1; }
    fclose(fin);

    fprintf(stderr, "Compressing %ld bytes...\n", n);
    clock_t t0 = clock();

    ArithEncoder enc;
    arith_init_enc(&enc);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];

    for (long i = 0; i < n; i++) {
        if (i == 0) {
            /* Uniform prior for first byte */
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step_dispatch(data[i - 1], h, c, probs);  /* logits -> probs via softmax */
            /* lstm_step writes logits, convert to probs */
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
        }

        probs_to_freqs(probs, freqs, cf);
        uint32_t total = cf[VOCAB];
        arith_encode(&enc, data[i], cf, total);

        if ((i + 1) % 10000 == 0) {
            fprintf(stderr, "  byte %ld/%ld  bits=%zu\n", i + 1, n, enc.bits_count);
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
static int do_decompress(const char *model_path, const char *input_path, const char *output_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input: %s\n", input_path); return -1; }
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

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];

    uint8_t *out = malloc(n);

    for (uint32_t i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step_dispatch(out[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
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

/* ---------- Test (compress + verify round-trip) ---------- */
static int do_test(const char *model_path, const char *test_path) {
    if (load_model(model_path) != 0) return -1;

    FILE *fin = fopen(test_path, "rb");
    if (!fin) { fprintf(stderr, "Cannot open input: %s\n", test_path); return -1; }
    fseek(fin, 0, SEEK_END);
    long n = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *data = malloc(n);
    fread(data, 1, n, fin);
    fclose(fin);

    fprintf(stderr, "Testing on %ld bytes...\n", n);
    clock_t t0 = clock();

    /* Compress */
    ArithEncoder enc;
    arith_init_enc(&enc);

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    float probs[VOCAB];
    uint32_t freqs[VOCAB], cf[VOCAB + 1];
    double total_neglog = 0.0;
    uint32_t acc;

    for (long i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
            total_neglog += -log2f(1.0f / VOCAB + 1e-12f);
        } else {
            lstm_step_dispatch(data[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
            total_neglog += -log2f(probs[data[i]] + 1e-12f);
        }

        /* probs_to_freqs inline */
        uint32_t f_arr[VOCAB];
        uint32_t total = 0;
        for (int v = 0; v < VOCAB; v++) {
            uint32_t f = (uint32_t)(probs[v] * (65536u - VOCAB) + 0.5f) + 1;
            f_arr[v] = f;
            total += f;
        }
        int32_t diff = (int32_t)65536 - (int32_t)total;
        if (diff != 0) {
            int best = 0;
            for (int v = 1; v < VOCAB; v++) if (probs[v] > probs[best]) best = v;
            f_arr[best] += (uint32_t)diff;
        }
        cf[0] = 0;
        uint32_t acc = 0;
        for (int v = 0; v < VOCAB; v++) { acc += f_arr[v]; cf[v + 1] = acc; }

        arith_encode(&enc, data[i], cf, total);

        if ((i + 1) % 100000 == 0) {
            fprintf(stderr, "  byte %ld/%ld\n", i + 1, n);
        }
    }

    size_t enc_len;
    uint8_t *encoded = arith_flush(&enc, &enc_len);
    double theory_bpc = total_neglog / n;
    double actual_bpc = (4 + enc_len) * 8.0 / n;

    /* Decompress */
    ArithDecoder dec;
    arith_init_dec(&dec, encoded, enc_len);

    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    uint8_t *out = malloc(n);
    for (uint32_t i = 0; i < n; i++) {
        if (i == 0) {
            for (int v = 0; v < VOCAB; v++) probs[v] = 1.0f / VOCAB;
        } else {
            lstm_step_dispatch(out[i - 1], h, c, probs);
            float max_val = probs[0];
            for (int v = 1; v < VOCAB; v++) if (probs[v] > max_val) max_val = probs[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { probs[v] = expf(probs[v] - max_val); sum += probs[v]; }
            for (int v = 0; v < VOCAB; v++) probs[v] /= sum;
        }

        uint32_t f_arr2[VOCAB];
        uint32_t total2 = 0;
        for (int v = 0; v < VOCAB; v++) {
            uint32_t f = (uint32_t)(probs[v] * (65536u - VOCAB) + 0.5f) + 1;
            f_arr2[v] = f;
            total2 += f;
        }
        int32_t diff2 = (int32_t)65536 - (int32_t)total2;
        if (diff2 != 0) {
            int best = 0;
            for (int v = 1; v < VOCAB; v++) if (probs[v] > probs[best]) best = v;
            f_arr2[best] += (uint32_t)diff2;
        }
        cf[0] = 0;
        acc = 0;
        for (int v = 0; v < VOCAB; v++) { acc += f_arr2[v]; cf[v + 1] = acc; }

        int sym = arith_decode(&dec, cf, total2);
        out[i] = (uint8_t)sym;
    }

    int round_trip = (memcmp(out, data, n) == 0);
    clock_t t1 = clock();
    double secs = (double)(t1 - t0) / CLOCKS_PER_SEC;

    printf("--- Results ---\n");
    printf("  Theoretical bpc: %.4f\n", theory_bpc);
    printf("  Actual bpc:      %.4f\n", actual_bpc);
    printf("  Actual size:     %zu bytes\n", 4 + enc_len);
    printf("  Round-trip OK:   %s\n", round_trip ? "True" : "False");
    printf("  Time:            %.1fs  %.0f bytes/sec\n", secs, n / secs);

    free(encoded);
    free(data);
    free(out);
    return round_trip ? 0 : 1;
}

/* ---------- Main ---------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rhe1_compress <compress|decompress|test> <model.bin> <input> [output]\n");
        return 1;
    }

    const char *cmd = argv[1];

    if (strcmp(cmd, "compress") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: rhe1_compress compress <model.bin> <input> <output>\n"); return 1; }
        return do_compress(argv[2], argv[3], argv[4]);
    } else if (strcmp(cmd, "decompress") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: rhe1_compress decompress <model.bin> <input> <output>\n"); return 1; }
        return do_decompress(argv[2], argv[3], argv[4]);
    } else if (strcmp(cmd, "test") == 0) {
        if (argc < 4) { fprintf(stderr, "Usage: rhe1_compress test <model.bin> <input>\n"); return 1; }
        return do_test(argv[2], argv[3]);
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
        return 1;
    }
}