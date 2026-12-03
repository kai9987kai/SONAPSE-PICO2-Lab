/* .pico2 v1 loader: validates every field before use; zero-copy (tensors point into the caller's buffer). */
#include "pico2_rt.h"

#define P2_HEADER 64u
#define P2_ENTRY 32u
#define P2_SENTINEL 0x32434950u /* "PIC2" */

static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

const char *pico2_strerror(int e) {
    switch (e) {
    case PICO2_OK: return "ok";
    case PICO2_E_ARG: return "bad argument";
    case PICO2_E_SIZE: return "size mismatch";
    case PICO2_E_MAGIC: return "bad magic";
    case PICO2_E_VERSION: return "unsupported version";
    case PICO2_E_CRC: return "CRC mismatch";
    case PICO2_E_ARCH: return "unsupported architecture";
    case PICO2_E_TABLE: return "malformed tensor table";
    case PICO2_E_TENSOR: return "malformed tensor";
    case PICO2_E_MISSING: return "required tensor missing";
    case PICO2_E_STATE: return "state not initialised for this model";
    default: return "unknown error";
    }
}

static void zero_model(Pico2Model *m) {
    uint8_t *p = (uint8_t *)m;
    size_t i;
    for (i = 0; i < sizeof(*m); i++) p[i] = 0;
}

static int expected_shape(const Pico2Model *m, uint16_t id, uint32_t *rows, uint32_t *cols) {
    uint32_t H = m->hidden, A = m->act_dim, D = m->obs_dim, E = m->enc_dim, In = E ? E : D;
    switch (id) {
    case PICO2_T_ENC_W: *rows = E; *cols = D; break;
    case PICO2_T_ENC_B: *rows = 1; *cols = E; break;
    case PICO2_T_W_IH: *rows = 3 * H; *cols = In; break;
    case PICO2_T_W_HH: *rows = 3 * H; *cols = H; break;
    case PICO2_T_B_IH: case PICO2_T_B_HH: *rows = 1; *cols = 3 * H; break;
    case PICO2_T_HEAD_W: *rows = A; *cols = H; break;
    case PICO2_T_HEAD_B: *rows = 1; *cols = A; break;
    case PICO2_T_OCC_W: *rows = 243; *cols = H; break;
    case PICO2_T_OCC_B: *rows = 1; *cols = 243; break;
    case PICO2_T_RES_W: case PICO2_T_VIS_W: *rows = 81; *cols = H; break;
    case PICO2_T_RES_B: case PICO2_T_VIS_B: *rows = 1; *cols = 81; break;
    case PICO2_T_FR_W: *rows = 5; *cols = H; break;
    case PICO2_T_FR_B: *rows = 1; *cols = 5; break;
    default: return 0;
    }
    return 1;
}

static int is_weight(uint16_t id) {
    return id == PICO2_T_ENC_W || id == PICO2_T_W_IH || id == PICO2_T_W_HH || id == PICO2_T_HEAD_W ||
           id == PICO2_T_OCC_W || id == PICO2_T_RES_W || id == PICO2_T_VIS_W || id == PICO2_T_FR_W;
}

int pico2_load(Pico2Model *m, const void *data, size_t len) {
    const uint8_t *b = (const uint8_t *)data;
    uint32_t file_bytes, toff, moff, mbytes, poff, pbytes, i;
    if (!m || !data) return PICO2_E_ARG;
    zero_model(m);
    if (len < P2_HEADER + 4u || len > 0x7FFFFFFFu) return PICO2_E_SIZE;
    if (b[0] != 'P' || b[1] != 'I' || b[2] != 'C' || b[3] != '2') return PICO2_E_MAGIC;
    if (u16(b + 4) != PICO2_VERSION_MAJOR) return PICO2_E_VERSION;
    if (u32(b + 8) != P2_HEADER) return PICO2_E_TABLE;
    file_bytes = u32(b + 12);
    if (file_bytes != len) return PICO2_E_SIZE;
    if (pico2_crc32(b, len - 4u) != u32(b + len - 4u)) return PICO2_E_CRC;
    m->arch = u16(b + 16);
    m->flags = u16(b + 18);
    m->obs_dim = u16(b + 20);
    m->act_dim = u16(b + 22);
    m->hidden = u16(b + 24);
    m->enc_dim = u16(b + 26);
    m->n_tensors = u16(b + 28);
    if (m->arch != 1) return PICO2_E_ARCH;
    if (!m->obs_dim || !m->act_dim || !m->hidden || m->obs_dim > PICO2_MAX_DIM || m->act_dim > PICO2_MAX_DIM ||
        m->hidden > PICO2_MAX_DIM || m->enc_dim > PICO2_MAX_DIM || ((m->flags & 1u) != 0) != (m->enc_dim != 0))
        return PICO2_E_TABLE;
    toff = u32(b + 32); moff = u32(b + 36); mbytes = u32(b + 40); poff = u32(b + 44); pbytes = u32(b + 48);
    if (m->n_tensors == 0 || m->n_tensors > PICO2_MAX_TENSORS || toff != P2_HEADER) return PICO2_E_TABLE;
    if (moff != toff + P2_ENTRY * m->n_tensors) return PICO2_E_TABLE;
    if (mbytes > len || moff > len - 4u - mbytes) return PICO2_E_TABLE;
    if (poff < moff + mbytes || (poff & 3u) || poff > len - 4u || pbytes != (uint32_t)(len - 4u) - poff)
        return PICO2_E_TABLE;
    for (i = 0; i < m->n_tensors; i++) {
        const uint8_t *e = b + toff + i * P2_ENTRY;
        Pico2Tensor *t = &m->tensors[i];
        uint32_t rows, cols, doff, dbytes, soff, sbytes, er, ec;
        uint64_t cnt, need;
        t->id = u16(e);
        t->dtype = e[2];
        rows = u32(e + 4); cols = u32(e + 8); doff = u32(e + 12); dbytes = u32(e + 16);
        soff = u32(e + 20); sbytes = u32(e + 24);
        if (t->id >= PICO2_T_MAXID || !expected_shape(m, t->id, &er, &ec)) return PICO2_E_TENSOR;
        if (m->by_id[t->id]) return PICO2_E_TENSOR; /* duplicate */
        if (rows != er || cols != ec || rows == 0 || cols == 0) return PICO2_E_TENSOR;
        if (t->dtype > PICO2_DT_I4) return PICO2_E_TENSOR;
        if (!is_weight(t->id) && t->dtype != PICO2_DT_F32 && t->dtype != PICO2_DT_F16) return PICO2_E_TENSOR;
        cnt = (uint64_t)rows * cols;
        need = t->dtype == PICO2_DT_F32 ? 4u * cnt : t->dtype == PICO2_DT_F16 ? 2u * cnt
             : t->dtype == PICO2_DT_I8 ? cnt : (cnt + 1u) / 2u;
        if ((uint64_t)dbytes != need || (doff & 3u) || doff > pbytes || dbytes > pbytes - doff) return PICO2_E_TENSOR;
        if (t->dtype == PICO2_DT_I8 || t->dtype == PICO2_DT_I4) {
            uint32_t r;
            if (sbytes != 2u * rows || (soff & 1u) || soff > pbytes || sbytes > pbytes - soff) return PICO2_E_TENSOR;
            t->scales = b + poff + soff;
            for (r = 0; r < rows; r++) { /* reject non-finite scales (exponent all ones) */
                uint16_t h = u16(t->scales + 2u * r);
                if ((h & 0x7C00u) == 0x7C00u) return PICO2_E_TENSOR;
            }
        } else if (sbytes != 0) {
            return PICO2_E_TENSOR;
        }
        t->rows = rows; t->cols = cols;
        t->data = b + poff + doff;
        m->by_id[t->id] = t;
    }
    if (!m->by_id[PICO2_T_W_IH] || !m->by_id[PICO2_T_W_HH] || !m->by_id[PICO2_T_B_IH] || !m->by_id[PICO2_T_B_HH] ||
        !m->by_id[PICO2_T_HEAD_W] || !m->by_id[PICO2_T_HEAD_B])
        return PICO2_E_MISSING;
    if (m->enc_dim && (!m->by_id[PICO2_T_ENC_W] || !m->by_id[PICO2_T_ENC_B])) return PICO2_E_MISSING;
    m->buf = b;
    m->len = len;
    m->magic_ok = P2_SENTINEL;
    return PICO2_OK;
}

void pico2_free(Pico2Model *m) {
    if (m) zero_model(m); /* the model never owns memory */
}
