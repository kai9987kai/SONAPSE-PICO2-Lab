/* Scalar reference kernels: f16 decode, CRC-32, exp/sigmoid/tanh, packed matrix-vector products. */
#include "pico2_rt.h"

typedef union { float f; uint32_t u; } p2_fu;

float pico2_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    p2_fu r;
    if (e == 0) {
        if (m == 0) { r.u = s; return r.f; }
        /* subnormal: normalise */
        e = 127 - 15 + 1;
        while ((m & 0x400u) == 0) { m <<= 1; e--; }
        m &= 0x3FFu;
        r.u = s | (e << 23) | (m << 13);
        return r.f;
    }
    if (e == 31) { r.u = s | 0x7F800000u | (m << 13); return r.f; }
    r.u = s | ((e + 127 - 15) << 23) | (m << 13);
    return r.f;
}

uint32_t pico2_crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    size_t i;
    int k;
    for (i = 0; i < n; i++) {
        c ^= p[i];
        for (k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

/* exp(x) by range reduction x = n ln2 + r, |r| <= ln2/2, degree-7 Taylor/Horner polynomial (rel. err ~2e-7),
 * then scaling by 2^n through the exponent bits.  Deterministic for a given IEEE-754 binary32 implementation. */
float pico2_expf(float x) {
    const float LOG2E = 1.44269504088896341f, LN2_HI = 0.693145751953125f, LN2_LO = 1.42860682030941723e-6f;
    float fn, r, p;
    int n;
    p2_fu s;
    if (x != x) return x;
    if (x > 88.0f) x = 88.0f;
    if (x < -87.0f) return 0.0f;
    fn = x * LOG2E;
    n = (int)(fn >= 0.0f ? fn + 0.5f : fn - 0.5f);
    fn = (float)n;
    r = x - fn * LN2_HI;
    r = r - fn * LN2_LO;
    p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    s.u = (uint32_t)(n + 127) << 23;
    return p * s.f;
}

float pico2_sigmoidf(float x) { return 1.0f / (1.0f + pico2_expf(-x)); }

float pico2_tanhf(float x) {
    float e;
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    e = pico2_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static float rd_f32(const uint8_t *p) {
    p2_fu v;
    v.u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return v.f;
}
static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static float bias_at(const Pico2Tensor *b, uint32_t i) {
    if (!b) return 0.0f;
    return b->dtype == PICO2_DT_F32 ? rd_f32(b->data + 4u * i) : pico2_f16_to_f32(rd_u16(b->data + 2u * i));
}

#define I4(b, hi) ((float)((((hi) ? ((b) >> 4) : ((b) & 0x0F)) ^ 8) - 8))

/* y[r] = scale_r * sum_j w[r,j] x[j] + b[r].
 * Accumulation: four partial sums a0..a3 over j mod 4 (after an optional leading odd nibble, which goes to a0),
 * combined as (a0 + a1) + (a2 + a3).  The order is fixed by this source, so every build that honours
 * IEEE-754 binary32 and -ffp-contract=off (native and wasm) produces bit-identical results. */
int pico2_matvec(const Pico2Tensor *t, const float *x, const Pico2Tensor *bias, float *y) {
    uint32_t r, j, R, C;
    if (!t || !x || !y) return PICO2_E_ARG;
    R = t->rows; C = t->cols;
    for (r = 0; r < R; r++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, sc = 1.0f, acc;
        j = 0;
        if (t->dtype == PICO2_DT_I4) {
            uint32_t k = r * C;
            const uint8_t *d = t->data;
            sc = pico2_f16_to_f32(rd_u16(t->scales + 2u * r));
            if (k & 1u) { a0 += I4(d[k >> 1], 1) * x[0]; j = 1; k++; }
            for (; j + 3 < C; j += 4, k += 4) {
                uint8_t b0 = d[k >> 1], b1 = d[(k >> 1) + 1];
                a0 += I4(b0, 0) * x[j];
                a1 += I4(b0, 1) * x[j + 1];
                a2 += I4(b1, 0) * x[j + 2];
                a3 += I4(b1, 1) * x[j + 3];
            }
            for (; j < C; j++, k++) a0 += I4(d[k >> 1], k & 1u) * x[j];
        } else if (t->dtype == PICO2_DT_I8) {
            const int8_t *d = (const int8_t *)(const void *)(t->data + (size_t)r * C);
            sc = pico2_f16_to_f32(rd_u16(t->scales + 2u * r));
            for (; j + 3 < C; j += 4) {
                a0 += (float)d[j] * x[j]; a1 += (float)d[j + 1] * x[j + 1];
                a2 += (float)d[j + 2] * x[j + 2]; a3 += (float)d[j + 3] * x[j + 3];
            }
            for (; j < C; j++) a0 += (float)d[j] * x[j];
        } else if (t->dtype == PICO2_DT_F16) {
            const uint8_t *d = t->data + 2u * (size_t)r * C;
            for (; j + 3 < C; j += 4) {
                a0 += pico2_f16_to_f32(rd_u16(d + 2u * j)) * x[j];
                a1 += pico2_f16_to_f32(rd_u16(d + 2u * j + 2u)) * x[j + 1];
                a2 += pico2_f16_to_f32(rd_u16(d + 2u * j + 4u)) * x[j + 2];
                a3 += pico2_f16_to_f32(rd_u16(d + 2u * j + 6u)) * x[j + 3];
            }
            for (; j < C; j++) a0 += pico2_f16_to_f32(rd_u16(d + 2u * j)) * x[j];
        } else {
            const uint8_t *d = t->data + 4u * (size_t)r * C;
            for (; j + 3 < C; j += 4) {
                a0 += rd_f32(d + 4u * j) * x[j]; a1 += rd_f32(d + 4u * j + 4u) * x[j + 1];
                a2 += rd_f32(d + 4u * j + 8u) * x[j + 2]; a3 += rd_f32(d + 4u * j + 12u) * x[j + 3];
            }
            for (; j < C; j++) a0 += rd_f32(d + 4u * j) * x[j];
        }
        acc = (a0 + a1) + (a2 + a3);
        y[r] = acc * sc + bias_at(bias, r);
    }
    return PICO2_OK;
}
