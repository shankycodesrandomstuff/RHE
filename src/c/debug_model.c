/* Quick debug: load model, run one LSTM step, print probs */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define VOCAB 256
#define D_EMB 128
#define D_HID 256

static float W_e[VOCAB * D_EMB];
static float W_ih[4 * D_HID * D_EMB];
static float W_hh[4 * D_HID * D_HID];
static float b_ih[4 * D_HID];
static float b_hh[4 * D_HID];
static float W_hy[VOCAB * D_HID];
static float b_y[VOCAB];

static int load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open model: %s\n", path); return -1; }
    char magic[4]; int32_t d_emb, d_hid, vocab;
    fread(magic, 1, 4, f); fread(&d_emb, 4, 1, f); fread(&d_hid, 4, 1, f); fread(&vocab, 4, 1, f);
    if (memcmp(magic, "RHE1", 4) != 0 || d_emb != D_EMB || d_hid != D_HID || vocab != VOCAB) {
        fprintf(stderr, "Bad model header\n"); return -1;
    }
    fread(W_e, sizeof(float), VOCAB * D_EMB, f);
    fread(W_ih, sizeof(float), 4 * D_HID * D_EMB, f);
    fread(W_hh, sizeof(float), 4 * D_HID * D_HID, f);
    fread(b_ih, sizeof(float), 4 * D_HID, f);
    fread(b_hh, sizeof(float), 4 * D_HID, f);
    fread(W_hy, sizeof(float), VOCAB * D_HID, f);
    fread(b_y, sizeof(float), VOCAB, f);
    fclose(f);
    return 0;
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

static void lstm_step(uint8_t x_byte, float *h, float *c, float *logits) {
    const float *x = &W_e[x_byte * D_EMB];
    float gates[4 * D_HID];
    for (int g = 0; g < 4 * D_HID; g++) gates[g] = b_ih[g] + b_hh[g];
    for (int g = 0; g < 4 * D_HID; g++) {
        const float *w = &W_ih[g * D_EMB];
        float sum = 0.0f;
        for (int e = 0; e < D_EMB; e++) sum += w[e] * x[e];
        gates[g] += sum;
    }
    for (int g = 0; g < 4 * D_HID; g++) {
        const float *w = &W_hh[g * D_HID];
        float sum = 0.0f;
        for (int hid = 0; hid < D_HID; hid++) sum += w[hid] * h[hid];
        gates[g] += sum;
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
        float sum = b_y[v];
        const float *w = &W_hy[v * D_HID];
        for (int k = 0; k < D_HID; k++) sum += w[k] * h_new[k];
        logits[v] = sum;
    }
    memcpy(h, h_new, D_HID * sizeof(float));
    memcpy(c, c_new, D_HID * sizeof(float));
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: debug_model <model.bin>\n"); return 1; }
    if (load_model(argv[1]) != 0) return 1;

    float h[D_HID], c[D_HID];
    for (int k = 0; k < D_HID; k++) { h[k] = 0.0f; c[k] = 0.0f; }

    float logits[VOCAB];
    /* Test with byte 'H' = 72 */
    lstm_step(72, h, c, logits);

    float max_val = logits[0];
    for (int v = 1; v < VOCAB; v++) if (logits[v] > max_val) max_val = logits[v];
    float sum = 0.0f;
    float probs[VOCAB];
    for (int v = 0; v < VOCAB; v++) { probs[v] = expf(logits[v] - max_val); sum += probs[v]; }
    for (int v = 0; v < VOCAB; v++) probs[v] /= sum;

    /* Top 10 predictions */
    int order[VOCAB];
    for (int v = 0; v < VOCAB; v++) order[v] = v;
    for (int i = 0; i < VOCAB - 1; i++)
        for (int j = i + 1; j < VOCAB; j++)
            if (probs[order[j]] > probs[order[i]]) { int t = order[i]; order[i] = order[j]; order[j] = t; }

    printf("Logits range: %.4f to %.4f\n", logits[order[VOCAB-1]], logits[order[0]]);
    printf("Top 10 predictions after byte 'H' (72):\n");
    for (int i = 0; i < 10; i++) {
        int v = order[i];
        printf("  byte %d (%c): prob=%.6f logit=%.4f\n", v, (v >= 32 && v < 127) ? (char)v : '?', probs[v], logits[v]);
    }

    /* Check if any prob is extremely close to 1.0 */
    printf("Max prob: %.10f\n", probs[order[0]]);
    printf("Sum of probs: %.10f\n", sum);

    return 0;
}