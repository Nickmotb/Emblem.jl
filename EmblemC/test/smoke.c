// libemblem smoke test (C): start, init, layout, cold + seeded solve of the reference cells, compare, finalize.
// usage: smoke <tables_dir> <tag> <ref_dir> <nthreads>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "emblem.h"

static double *read_doubles(const char *dir, const char *name, long *count) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    double *a = malloc(nb);
    if (fread(a, 1, nb, f) != (size_t)nb) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    *count = nb / (long)sizeof(double);
    return a;
}

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

#define CHECK(c) do { int32_t r_ = (c); if (r_ != EMBLEM_OK) { fprintf(stderr, "%s -> %d\n", #c, r_); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: smoke <tables_dir> <tag> <ref_dir> <nthreads>\n"); return 2; }
    double t0 = now();
    int nt = emblem_start(atoi(argv[4]));
    double t1 = now();
    CHECK(emblem_init(argv[1], argv[2], EMBLEM_DEVICE_AUTO, 64));
    double t2 = now();

    int32_t sz[6];
    CHECK(emblem_layout(sz));
    if (sz[0] != EMBLEM_NIN || sz[1] != EMBLEM_NOUT || sz[2] != EMBLEM_NSTATE || sz[3] != EMBLEM_NEXTRA) {
        fprintf(stderr, "layout mismatch\n"); return 1;
    }
    if (emblem_nthreads() != nt) { fprintf(stderr, "threads %d != %d\n", emblem_nthreads(), nt); return 1; }

    long nin, nref, nst;
    double *in  = read_doubles(argv[3], "in.bin", &nin);
    double *ref = read_doubles(argv[3], "out.bin", &nref);
    double *rst = read_doubles(argv[3], "status.bin", &nst);
    int n = (int)(nin / EMBLEM_NIN);
    double  *state  = malloc(sizeof(double) * EMBLEM_NSTATE * n);
    double  *out    = malloc(sizeof(double) * EMBLEM_NOUT * n);
    int32_t *status = malloc(sizeof(int32_t) * n);

    CHECK(emblem_reset_state(n, state));
    double t3 = now();
    CHECK(emblem_solve_cells(n, in, state, 1, out, status));      // blank states: cold
    double t4 = now();

    long bad = 0, badst = 0;
    for (long i = 0; i < (long)EMBLEM_NOUT * n; i++) {
        if (i % EMBLEM_NOUT == EMBLEM_OUT_solve_us) continue;     // wall time: run-dependent
        double a = out[i], b = ref[i];
        int same = (isnan(a) && isnan(b)) || a == b || fabs(a - b) <= 1e-12 * (fabs(a) + fabs(b)) + 1e-18;
        bad += !same;
    }
    for (int k = 0; k < n; k++) badst += status[k] != (int32_t)rst[k];

    double tm[EMBLEM_NTIMING];
    CHECK(emblem_last_timing(tm));
    for (int k = 0; k < n; k++) in[k * EMBLEM_NIN + EMBLEM_IN_T] += 10.0;   // next step, seeded
    double t5 = now();
    CHECK(emblem_solve_cells(n, in, state, 1, out, status));
    double t6 = now();
    double ts[EMBLEM_NTIMING];
    CHECK(emblem_last_timing(ts));
    CHECK(emblem_solve_cell(in, state, 1, out, status));
    if (emblem_solve_cells(-1, in, state, 1, out, status) != EMBLEM_ERR_ARGUMENT) { fprintf(stderr, "n<0\n"); return 1; }
    CHECK(emblem_finalize());

    printf("threads %d  start %.2f s  init %.2f s  cells %d\n", nt, t1 - t0, t2 - t1, n);
    printf("cold   %.3f s (%.1f us/cell, busy max %.3f min %.3f)  mismatched values %ld  statuses %ld\n",
           t4 - t3, 1e6 * (t4 - t3) / n, tm[1], tm[2], bad, badst);
    printf("seeded %.3f s (%.1f us/cell)  seeded %g cold %g retry %g  mean iters %.2f\n",
           t6 - t5, 1e6 * (t6 - t5) / n, ts[3], ts[4], ts[5], ts[6]);
    emblem_stop();
    return (bad == 0 && badst == 0) ? 0 : 1;
}
