/* pico2_cli: inspect, trace-run and benchmark .pico2 models.
 *   pico2_cli info  model.pico2
 *   pico2_cli run   model.pico2 in.trc out.bin [--votemap]
 *        in.trc : u32 n, u32 dim, then n records of (1 + dim) float32: reset flag, observation
 *        out.bin: n records of float32: act_dim logits [, 55 filtered observation values if --votemap]
 *   pico2_cli bench model.pico2 [steps] [--votemap]   per-step latency (mean/median/p95/p99, ns)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pico2_rt.h"

#ifdef _WIN32
#include <windows.h>
static double now_ns(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e9 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    long n;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = (unsigned char *)malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static const char *DTN[4] = {"f32", "f16", "i8", "i4"};

int main(int argc, char **argv) {
    Pico2Model m;
    Pico2State st;
    unsigned char *buf;
    void *mem;
    size_t len = 0;
    int rc, vm = 0, i;
    if (argc < 3) {
        fprintf(stderr, "usage: %s info|run|bench model.pico2 ...\n", argv[0]);
        return 2;
    }
    for (i = 3; i < argc; i++) if (!strcmp(argv[i], "--votemap")) vm = 1;
    buf = read_file(argv[2], &len);
    if (!buf) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    rc = pico2_load(&m, buf, len);
    if (rc) { fprintf(stderr, "load failed: %s (%d)\n", pico2_strerror(rc), rc); free(buf); return 3; }
    mem = malloc(pico2_state_bytes(&m));
    if (!mem || pico2_state_init(&m, &st, mem, pico2_state_bytes(&m))) { fprintf(stderr, "state alloc\n"); return 1; }

    if (!strcmp(argv[1], "info")) {
        printf("{\"file_bytes\":%u,\"obs_dim\":%u,\"act_dim\":%u,\"hidden\":%u,\"enc_dim\":%u,\"flags\":%u,"
               "\"state_bytes\":%u,\"persistent_state_bytes\":%u,\"model_struct_bytes\":%u,"
               "\"votemap_bytes\":%u,\"tensors\":[",
               (unsigned)len, m.obs_dim, m.act_dim, m.hidden, m.enc_dim, m.flags, (unsigned)pico2_state_bytes(&m),
               (unsigned)pico2_persistent_state_bytes(&m), (unsigned)sizeof(Pico2Model),
               (unsigned)sizeof(Pico2VoteMap));
        for (i = 0; i < m.n_tensors; i++)
            printf("%s{\"id\":%u,\"dtype\":\"%s\",\"rows\":%u,\"cols\":%u}", i ? "," : "", m.tensors[i].id,
                   DTN[m.tensors[i].dtype], m.tensors[i].rows, m.tensors[i].cols);
        printf("]}\n");
    } else if (!strcmp(argv[1], "run")) {
        size_t tlen = 0;
        unsigned char *tb;
        unsigned int n, dim, k;
        FILE *fo;
        float *logits, filt[55];
        Pico2VoteMap v;
        if (argc < 5) { fprintf(stderr, "run needs in.trc out.bin\n"); return 2; }
        tb = read_file(argv[3], &tlen);
        if (!tb || tlen < 8) { fprintf(stderr, "bad trace\n"); return 1; }
        memcpy(&n, tb, 4);
        memcpy(&dim, tb + 4, 4);
        if (dim != m.obs_dim || (size_t)n * (dim + 1) * 4 + 8 != tlen || (vm && dim != 55)) {
            fprintf(stderr, "trace size/dim mismatch\n");
            return 1;
        }
        logits = (float *)malloc(sizeof(float) * m.act_dim);
        fo = fopen(argv[4], "wb");
        if (!fo || !logits) return 1;
        pico2_votemap_reset(&v);
        for (k = 0; k < n; k++) {
            float rec[1 + 4096];
            const float *obs;
            memcpy(rec, tb + 8 + (size_t)k * (dim + 1) * 4, (dim + 1) * 4);
            if (rec[0] > 0.5f) { pico2_reset(&st); pico2_votemap_reset(&v); }
            obs = rec + 1;
            if (vm) { pico2_votemap_step(&v, obs, filt); obs = filt; }
            rc = pico2_step(&m, &st, obs, logits);
            if (rc) { fprintf(stderr, "step failed %d\n", rc); return 1; }
            fwrite(logits, sizeof(float), m.act_dim, fo);
            if (vm) fwrite(filt, sizeof(float), 55, fo);
        }
        fclose(fo);
        free(tb);
        free(logits);
    } else if (!strcmp(argv[1], "bench")) {
        int steps = argc > 3 && argv[3][0] != '-' ? atoi(argv[3]) : 20000, s, act = 0;
        double *t = (double *)malloc(sizeof(double) * (size_t)steps), sum = 0;
        float obs[4096], logits[64], filt[55];
        unsigned int seed = 12345u;
        Pico2VoteMap v;
        if (!t || m.act_dim > 64) return 1;
        pico2_votemap_reset(&v);
        for (s = -1000; s < steps; s++) {
            double t0;
            unsigned int j;
            for (j = 0; j < m.obs_dim; j++) { seed = seed * 1103515245u + 12345u; obs[j] = (float)((seed >> 16) & 1u); }
            t0 = now_ns();
            if (vm) { pico2_votemap_step(&v, obs, filt); pico2_step(&m, &st, filt, logits); }
            else pico2_step(&m, &st, obs, logits);
            act += pico2_argmax(logits, m.act_dim);
            if (s >= 0) t[s] = now_ns() - t0;
            if (s % 60 == 59) { pico2_reset(&st); pico2_votemap_reset(&v); }
        }
        for (s = 0; s < steps; s++) sum += t[s];
        qsort(t, (size_t)steps, sizeof(double), cmp_d);
        printf("{\"steps\":%d,\"mean_ns\":%.1f,\"median_ns\":%.1f,\"p95_ns\":%.1f,\"p99_ns\":%.1f,\"checksum\":%d}\n",
               steps, sum / steps, t[steps / 2], t[(int)(steps * 0.95)], t[(int)(steps * 0.99)], act);
        free(t);
    } else {
        fprintf(stderr, "unknown command\n");
        return 2;
    }
    free(mem);
    free(buf);
    return 0;
}
