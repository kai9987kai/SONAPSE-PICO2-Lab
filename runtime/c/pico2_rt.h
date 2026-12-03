/* SONAPSE-PICO2 portable C99 inference runtime.
 *
 * - No dependencies beyond <stddef.h>/<stdint.h>; no libm, no malloc in the core (pico2_model.c,
 *   pico2_kernels.c, pico2_rt.c).  The CLI (pico2_cli.c) uses stdio/stdlib.
 * - Models are borrowed zero-copy from a caller-owned buffer that must outlive the Pico2Model.
 * - Packed INT4/INT8 weights are used directly by the matrix-vector kernels (never expanded to FP32).
 * - Recurrent state + activation scratch live in caller memory sized by pico2_state_bytes().
 * - Transcendentals are implemented in pico2_kernels.c with fixed operation order; build with
 *   -ffp-contract=off so native and WebAssembly builds produce identical results.
 */
#ifndef PICO2_RT_H
#define PICO2_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PICO2_VERSION_MAJOR 1
#define PICO2_MAX_TENSORS 32
#define PICO2_MAX_DIM 4096

enum {
    PICO2_OK = 0,
    PICO2_E_ARG = -1,       /* NULL pointer / bad argument */
    PICO2_E_SIZE = -2,      /* buffer too small / size mismatch */
    PICO2_E_MAGIC = -3,
    PICO2_E_VERSION = -4,
    PICO2_E_CRC = -5,
    PICO2_E_ARCH = -6,      /* unsupported architecture */
    PICO2_E_TABLE = -7,     /* malformed tensor table / offsets */
    PICO2_E_TENSOR = -8,    /* bad tensor id, dtype, shape or range */
    PICO2_E_MISSING = -9,   /* required tensor absent */
    PICO2_E_STATE = -10     /* state not initialised for this model */
};

enum { PICO2_DT_F32 = 0, PICO2_DT_F16 = 1, PICO2_DT_I8 = 2, PICO2_DT_I4 = 3 };

enum {
    PICO2_T_ENC_W = 1, PICO2_T_ENC_B = 2, PICO2_T_W_IH = 3, PICO2_T_W_HH = 4, PICO2_T_B_IH = 5,
    PICO2_T_B_HH = 6, PICO2_T_HEAD_W = 7, PICO2_T_HEAD_B = 8,
    PICO2_T_OCC_W = 16, PICO2_T_OCC_B = 17, PICO2_T_RES_W = 18, PICO2_T_RES_B = 19,
    PICO2_T_VIS_W = 20, PICO2_T_VIS_B = 21, PICO2_T_FR_W = 22, PICO2_T_FR_B = 23,
    PICO2_T_MAXID = 24
};

typedef struct {
    uint16_t id;
    uint8_t dtype;
    uint32_t rows, cols;
    const uint8_t *data;    /* points into the model buffer */
    const uint8_t *scales;  /* f16 per row (i8/i4) or NULL */
} Pico2Tensor;

typedef struct {
    const uint8_t *buf;
    size_t len;
    uint16_t arch, flags, obs_dim, act_dim, hidden, enc_dim, n_tensors;
    Pico2Tensor tensors[PICO2_MAX_TENSORS];
    const Pico2Tensor *by_id[PICO2_T_MAXID];
    uint32_t magic_ok;      /* set to a sentinel by pico2_load */
} Pico2Model;

typedef struct {
    float *h;        /* hidden state [hidden] (persistent) */
    float *scratch;  /* activations: enc [enc_dim] + gi [3H] + gh [3H] */
    uint32_t steps;
    uint32_t hidden; /* copy for validation */
} Pico2State;

/* Load and validate a .pico2 image (zero-copy). Returns PICO2_OK or a negative error. */
int pico2_load(Pico2Model *model, const void *data, size_t length);
void pico2_free(Pico2Model *model);
const char *pico2_strerror(int err);

/* Bytes of caller memory needed for one recurrent state (persistent h + scratch). */
size_t pico2_state_bytes(const Pico2Model *model);
size_t pico2_persistent_state_bytes(const Pico2Model *model);
int pico2_state_init(const Pico2Model *model, Pico2State *state, void *mem, size_t mem_bytes);
void pico2_reset(Pico2State *state);

/* One recurrent step: observation [obs_dim] -> logits [act_dim] (output may be NULL). */
int pico2_step(const Pico2Model *model, Pico2State *state, const float *observation, float *output);
int pico2_argmax(const float *v, int n);

/* Optional diagnostic heads (PICO2_T_OCC_W etc.); out_len must be >= rows. Returns rows or <0. */
int pico2_aux(const Pico2Model *model, const Pico2State *state, int weight_id, float *out, size_t out_len);

/* Kernels (exposed for tests). */
float pico2_expf(float x);
float pico2_sigmoidf(float x);
float pico2_tanhf(float x);
float pico2_f16_to_f32(uint16_t h);
uint32_t pico2_crc32(const uint8_t *p, size_t n);
int pico2_matvec(const Pico2Tensor *t, const float *x, const Pico2Tensor *bias, float *y);

/* ---- VoteMap hybrid belief filter (T = 16 torus, 292 bytes) ---- */
#define PICO2_VM_T 16
typedef struct {
    uint8_t cell[PICO2_VM_T * PICO2_VM_T];          /* low nibble wall vote, high nibble resource vote (int4) */
    uint8_t vis[PICO2_VM_T * PICO2_VM_T / 8];       /* visited bits */
    uint8_t y, x, gate, reserved;
} Pico2VoteMap;
void pico2_votemap_reset(Pico2VoteMap *vm);
/* obs: 55-float PICO observation; writes filtered observation to out (may alias obs). Returns gate state. */
int pico2_votemap_step(Pico2VoteMap *vm, const float *obs, float *out);

#ifdef __cplusplus
}
#endif
#endif
