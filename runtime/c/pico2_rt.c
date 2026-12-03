/* Recurrent step, state management, diagnostic heads and the VoteMap hybrid filter. */
#include "pico2_rt.h"

#define P2_SENTINEL 0x32434950u

size_t pico2_persistent_state_bytes(const Pico2Model *m) {
    return (m && m->magic_ok == P2_SENTINEL) ? (size_t)m->hidden * sizeof(float) : 0;
}

size_t pico2_state_bytes(const Pico2Model *m) {
    if (!m || m->magic_ok != P2_SENTINEL) return 0;
    return ((size_t)m->hidden + (size_t)m->enc_dim + 6u * (size_t)m->hidden) * sizeof(float);
}

int pico2_state_init(const Pico2Model *m, Pico2State *s, void *mem, size_t mem_bytes) {
    if (!m || !s || !mem || m->magic_ok != P2_SENTINEL) return PICO2_E_ARG;
    if (((uintptr_t)mem & 3u) != 0) return PICO2_E_ARG;
    if (mem_bytes < pico2_state_bytes(m)) return PICO2_E_SIZE;
    s->h = (float *)mem;
    s->scratch = s->h + m->hidden;
    s->hidden = m->hidden;
    pico2_reset(s);
    return PICO2_OK;
}

void pico2_reset(Pico2State *s) {
    uint32_t i;
    if (!s || !s->h) return;
    for (i = 0; i < s->hidden; i++) s->h[i] = 0.0f;
    s->steps = 0;
}

int pico2_argmax(const float *v, int n) {
    int i, best = 0;
    if (!v || n <= 0) return -1;
    for (i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

int pico2_step(const Pico2Model *m, Pico2State *s, const float *obs, float *out) {
    uint32_t H, i;
    float *enc, *gi, *gh;
    const float *x = obs;
    int rc;
    if (!m || !s || !obs || m->magic_ok != P2_SENTINEL) return PICO2_E_ARG;
    if (!s->h || s->hidden != m->hidden) return PICO2_E_STATE;
    H = m->hidden;
    enc = s->scratch;
    gi = enc + m->enc_dim;
    gh = gi + 3u * H;
    if (m->enc_dim) {
        rc = pico2_matvec(m->by_id[PICO2_T_ENC_W], obs, m->by_id[PICO2_T_ENC_B], enc);
        if (rc) return rc;
        for (i = 0; i < m->enc_dim; i++) if (enc[i] < 0.0f) enc[i] = 0.0f;
        x = enc;
    }
    rc = pico2_matvec(m->by_id[PICO2_T_W_IH], x, m->by_id[PICO2_T_B_IH], gi);
    if (rc) return rc;
    rc = pico2_matvec(m->by_id[PICO2_T_W_HH], s->h, m->by_id[PICO2_T_B_HH], gh);
    if (rc) return rc;
    for (i = 0; i < H; i++) {
        float r = pico2_sigmoidf(gi[i] + gh[i]);
        float z = pico2_sigmoidf(gi[H + i] + gh[H + i]);
        float n = pico2_tanhf(gi[2u * H + i] + r * gh[2u * H + i]);
        s->h[i] = (1.0f - z) * n + z * s->h[i];
    }
    s->steps++;
    if (out) return pico2_matvec(m->by_id[PICO2_T_HEAD_W], s->h, m->by_id[PICO2_T_HEAD_B], out);
    return PICO2_OK;
}

int pico2_aux(const Pico2Model *m, const Pico2State *s, int wid, float *out, size_t out_len) {
    const Pico2Tensor *w, *b;
    int rc;
    if (!m || !s || !out || m->magic_ok != P2_SENTINEL || wid < 0 || wid + 1 >= PICO2_T_MAXID) return PICO2_E_ARG;
    if (wid != PICO2_T_OCC_W && wid != PICO2_T_RES_W && wid != PICO2_T_VIS_W && wid != PICO2_T_FR_W)
        return PICO2_E_ARG;
    w = m->by_id[wid];
    b = m->by_id[wid + 1];
    if (!w || !b) return PICO2_E_MISSING;
    if (out_len < w->rows) return PICO2_E_SIZE;
    rc = pico2_matvec(w, s->h, b, out);
    return rc ? rc : (int)w->rows;
}

/* ---------------- VoteMap (see pico2/memory/belief_filter.py for the reference semantics) ---------------- */
#define VT PICO2_VM_T
static int vm_wv(const Pico2VoteMap *v, int c) { int n = v->cell[c] & 0x0F; return (n ^ 8) - 8; }
static int vm_rv(const Pico2VoteMap *v, int c) { int n = v->cell[c] >> 4; return (n ^ 8) - 8; }
static void vm_set(Pico2VoteMap *v, int c, int wv, int rv) {
    v->cell[c] = (uint8_t)((wv & 0x0F) | ((rv & 0x0F) << 4));
}
static int vm_vis(const Pico2VoteMap *v, int c) { return (v->vis[c >> 3] >> (c & 7)) & 1; }
static int clampi(int a, int lo, int hi) { return a < lo ? lo : a > hi ? hi : a; }
static int wrap(int a) { return ((a % VT) + VT) % VT; }

void pico2_votemap_reset(Pico2VoteMap *v) {
    size_t i;
    uint8_t *p = (uint8_t *)v;
    for (i = 0; i < sizeof(*v); i++) p[i] = 0;
}

int pico2_votemap_step(Pico2VoteMap *v, const float *obs, float *out) {
    static const int DY[4] = {-1, 1, 0, 0}, DX[4] = {0, 0, -1, 1};
    int a = -1, k, i, j, cy, cx;
    int ow[25], orr[25], wv[25], rv[25], vis[25], cid[25];
    for (k = 0; k < 4; k++) if (obs[50 + k] > 0.5f) { a = k; break; }
    if (a >= 0) {
        int ny = wrap(v->y + DY[a]), nx = wrap(v->x + DX[a]);
        if (vm_wv(v, ny * VT + nx) <= 0) { v->y = (uint8_t)ny; v->x = (uint8_t)nx; }
    }
    cy = v->y; cx = v->x;
    v->vis[(cy * VT + cx) >> 3] |= (uint8_t)(1u << ((cy * VT + cx) & 7));
    for (i = 0; i < 5; i++)
        for (j = 0; j < 5; j++) {
            int idx = i * 5 + j, c = wrap(cy + i - 2) * VT + wrap(cx + j - 2);
            cid[idx] = c;
            ow[idx] = obs[idx] > 0.5f;
            orr[idx] = obs[25 + idx] > 0.5f;
            wv[idx] = vm_wv(v, c);
            rv[idx] = vm_rv(v, c);
            vis[idx] = vm_vis(v, c);
        }
    if (!v->gate) {
        int bad = ow[12];
        for (k = 0; k < 25 && !bad; k++)
            bad = (wv[k] >= 2 && !ow[k]) || (wv[k] <= -2 && ow[k]) || (orr[k] && vis[k]);
        if (bad) v->gate = 1;
    }
    for (k = 0; k < 25; k++) {
        wv[k] = clampi(wv[k] + (ow[k] ? 1 : -1), -8, 7);
        rv[k] = clampi(rv[k] + (orr[k] ? 1 : -1), -8, 7);
        if (vis[k]) rv[k] = -8;
        vm_set(v, cid[k], wv[k], rv[k]);
    }
    if (out != obs) for (k = 0; k < 55; k++) out[k] = obs[k];
    if (!v->gate) return 0;
    for (k = 0; k < 25; k++) {
        int wall = wv[k] > 0 ? 1 : (wv[k] < 0 ? 0 : ow[k]);
        int res = rv[k] >= 2 && !vis[k] && !wall;
        if (k == 12) { wall = 0; res = 0; }
        out[k] = (float)wall;
        out[25 + k] = (float)res;
    }
    return 1;
}
