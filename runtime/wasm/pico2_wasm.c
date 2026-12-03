/* WebAssembly glue for the portable C99 runtime (no libc, no WASI).  The SAME pico2_rt.c / pico2_model.c /
 * pico2_kernels.c sources are compiled; this file only provides a static arena and flat exported functions.
 *
 * Memory: a fixed arena (PICO2_WASM_ARENA bytes) holds the model image + state; JS writes the model bytes into
 * the arena (pico2w_model_buffer), then calls pico2w_load(len).  Up to PICO2_WASM_SLOTS independent agents
 * (recurrent state + VoteMap) share one model.
 */
#include "../c/pico2_rt.h"

#ifndef PICO2_WASM_ARENA
#define PICO2_WASM_ARENA (1024 * 1024)
#endif
#define PICO2_WASM_SLOTS 4
#define PICO2_WASM_STATE_MAX (64 * 1024)

#define EXPORT(name) __attribute__((export_name(#name)))

/* freestanding helpers the compiler may emit calls to */
void *memset(void *d, int c, unsigned long n) {
    unsigned char *p = (unsigned char *)d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void *memcpy(void *d, const void *s, unsigned long n) {
    unsigned char *p = (unsigned char *)d;
    const unsigned char *q = (const unsigned char *)s;
    while (n--) *p++ = *q++;
    return d;
}

static unsigned char g_model_buf[PICO2_WASM_ARENA] __attribute__((aligned(16)));
static float g_state_mem[PICO2_WASM_SLOTS][PICO2_WASM_STATE_MAX / 4];
static Pico2Model g_model;
static Pico2State g_state[PICO2_WASM_SLOTS];
static Pico2VoteMap g_vm[PICO2_WASM_SLOTS];
static float g_obs[PICO2_WASM_SLOTS][4096];
static float g_filt[PICO2_WASM_SLOTS][64];
static float g_out[PICO2_WASM_SLOTS][256];
static int g_loaded;

EXPORT(pico2w_model_buffer) unsigned char *pico2w_model_buffer(void) { return g_model_buf; }
EXPORT(pico2w_model_capacity) int pico2w_model_capacity(void) { return PICO2_WASM_ARENA; }

EXPORT(pico2w_load) int pico2w_load(int len) {
    int rc, s;
    g_loaded = 0;
    if (len <= 0 || len > PICO2_WASM_ARENA) return PICO2_E_SIZE;
    rc = pico2_load(&g_model, g_model_buf, (size_t)len);
    if (rc) return rc;
    if (pico2_state_bytes(&g_model) > PICO2_WASM_STATE_MAX || g_model.act_dim > 256 || g_model.obs_dim > 4096)
        return PICO2_E_SIZE;
    for (s = 0; s < PICO2_WASM_SLOTS; s++) {
        rc = pico2_state_init(&g_model, &g_state[s], g_state_mem[s], sizeof(g_state_mem[s]));
        if (rc) return rc;
        pico2_votemap_reset(&g_vm[s]);
    }
    g_loaded = 1;
    return 0;
}

static int slot_ok(int s) { return g_loaded && s >= 0 && s < PICO2_WASM_SLOTS; }

EXPORT(pico2w_obs_ptr) float *pico2w_obs_ptr(int s) { return slot_ok(s) ? g_obs[s] : 0; }
EXPORT(pico2w_out_ptr) float *pico2w_out_ptr(int s) { return slot_ok(s) ? g_out[s] : 0; }
EXPORT(pico2w_filt_ptr) float *pico2w_filt_ptr(int s) { return slot_ok(s) ? g_filt[s] : 0; }
EXPORT(pico2w_hidden_ptr) float *pico2w_hidden_ptr(int s) { return slot_ok(s) ? g_state[s].h : 0; }
EXPORT(pico2w_info) int pico2w_info(int field) {
    if (!g_loaded) return -1;
    switch (field) {
    case 0: return g_model.obs_dim;
    case 1: return g_model.act_dim;
    case 2: return g_model.hidden;
    case 3: return g_model.enc_dim;
    case 4: return g_model.flags;
    case 5: return (int)pico2_state_bytes(&g_model);
    case 6: return (int)pico2_persistent_state_bytes(&g_model);
    case 7: return (int)sizeof(Pico2VoteMap);
    case 8: return (int)g_model.len;
    default: return -1;
    }
}

EXPORT(pico2w_reset) void pico2w_reset(int s) {
    if (!slot_ok(s)) return;
    pico2_reset(&g_state[s]);
    pico2_votemap_reset(&g_vm[s]);
}

/* use_filter: 1 -> pass observation through the VoteMap first (requires obs_dim == 55).
 * Returns the argmax action, or a negative error. Logits in out_ptr, filtered obs in filt_ptr. */
EXPORT(pico2w_step) int pico2w_step(int s, int use_filter) {
    const float *x;
    int rc;
    if (!slot_ok(s)) return PICO2_E_STATE;
    x = g_obs[s];
    if (use_filter) {
        if (g_model.obs_dim != 55) return PICO2_E_ARG;
        pico2_votemap_step(&g_vm[s], g_obs[s], g_filt[s]);
        x = g_filt[s];
    }
    rc = pico2_step(&g_model, &g_state[s], x, g_out[s]);
    if (rc) return rc;
    return pico2_argmax(g_out[s], g_model.act_dim);
}

EXPORT(pico2w_gate) int pico2w_gate(int s) { return slot_ok(s) ? g_vm[s].gate : -1; }

/* diagnostic head (e.g. 16 = occupancy); writes rows values to out_ptr; returns rows or <0 */
EXPORT(pico2w_aux) int pico2w_aux(int s, int wid) {
    if (!slot_ok(s)) return PICO2_E_STATE;
    return pico2_aux(&g_model, &g_state[s], wid, g_out[s], 256);
}
