// libemblem smoke test (C): start, init, layout, cold + seeded solve of the reference cells, compare, finalize.
// usage: smoke <tables_dir> <tag> <ref_dir> <nthreads> [device_mode precision rtol]  (default: CPU, 64, 1e-12)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

#ifdef _WIN32
#include <windows.h>
static double now(void) {
    LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
#endif

#define CHECK(c) do { int32_t r_ = (c); if (r_ != EMBLEM_OK) { fprintf(stderr, "%s -> %d\n", #c, r_); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: smoke <tables_dir> <tag> <ref_dir> <nthreads> [device precision rtol]\n"); return 2; }
    int32_t mode = argc > 5 ? atoi(argv[5]) : EMBLEM_DEVICE_CPU;
    int32_t prec = argc > 6 ? atoi(argv[6]) : 64;
    double rtol  = argc > 7 ? atof(argv[7]) : 1e-12;
    double t0 = now();
    int nt = emblem_start(atoi(argv[4]));
    double t1 = now();
    CHECK(emblem_init(argv[1], argv[2], mode, prec));
    double t2 = now();

    int32_t sz[7];
    CHECK(emblem_layout(sz));
    if (sz[0] != EMBLEM_NIN || sz[1] != EMBLEM_NOUT || sz[2] != EMBLEM_NSTATE || sz[3] != EMBLEM_NEXTRA ||
        sz[6] != EMBLEM_NSET) {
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

    long bad = 0, badst = 0, worst = -1;
    double maxrel = 0.0;
    for (long i = 0; i < (long)EMBLEM_NOUT * n; i++) {
        if (i % EMBLEM_NOUT == EMBLEM_OUT_solve_us) continue;     // wall time: run-dependent
        double a = out[i], b = ref[i];
        int same = (isnan(a) && isnan(b)) || a == b || fabs(a - b) <= rtol * (fabs(a) + fabs(b)) + 1e-18;
        bad += !same;
        double rel = fabs(a - b) / (fabs(a) + fabs(b) + 1e-300);
        if (!same && rel > maxrel) { maxrel = rel; worst = i; }
    }
    if (bad > 0) printf("max relative difference %.2e (row %ld, cell %ld)\n", maxrel, worst % EMBLEM_NOUT, worst / EMBLEM_NOUT);
    for (int k = 0; k < n; k++) badst += status[k] != (int32_t)rst[k];

    double tm[EMBLEM_NTIMING], dev[EMBLEM_NDEVICE];
    CHECK(emblem_last_timing(tm));
    CHECK(emblem_device_info(dev));
    if ((int32_t)tm[EMBLEM_TIMING_device] != mode) {
        fprintf(stderr, "cold call on device %g, not %d\n", tm[EMBLEM_TIMING_device], mode); return 1;
    }
    for (int k = 0; k < n; k++) in[k * EMBLEM_NIN + EMBLEM_IN_T] += 10.0;   // next step, seeded
    double t5 = now();
    CHECK(emblem_solve_cells(n, in, state, 1, out, status));
    double t6 = now();
    double ts[EMBLEM_NTIMING];
    CHECK(emblem_last_timing(ts));
    CHECK(emblem_solve_cell(in, state, 1, out, status));
    if (emblem_solve_cells(-1, in, state, 1, out, status) != EMBLEM_ERR_ARGUMENT) { fprintf(stderr, "n<0\n"); return 1; }

    // Capacities without a solve
    int32_t csz[2];
    CHECK(emblem_cap_layout(csz));
    if (csz[0] != EMBLEM_NCIN || csz[1] != EMBLEM_NCOUT) { fprintf(stderr, "capacity layout mismatch\n"); return 1; }
    long ncin, ncref, ncst;
    double *cin  = read_doubles(argv[3], "cap_in.bin", &ncin);
    double *cref = read_doubles(argv[3], "cap_out.bin", &ncref);
    double *cst  = read_doubles(argv[3], "cap_status.bin", &ncst);
    int nc = (int)(ncin / EMBLEM_NCIN);
    double  *cout = malloc(sizeof(double) * EMBLEM_NCOUT * nc);
    double t7 = now();
    CHECK(emblem_capacity_cells(nc, cin, cout, status));
    double t8 = now();
    long cbad = 0;
    for (long i = 0; i < (long)EMBLEM_NCOUT * nc; i++) {
        double a = cout[i], b = cref[i];
        cbad += !((isnan(a) && isnan(b)) || a == b || fabs(a - b) <= rtol * (fabs(a) + fabs(b)) + 1e-18);
    }
    for (int k = 0; k < nc; k++) cbad += status[k] != (int32_t)cst[k];

    // IW of solved cells (no solve)
    int32_t wsz[2];
    CHECK(emblem_iw_layout(wsz));
    if (wsz[0] != EMBLEM_NIWIN || wsz[1] != EMBLEM_NIWOUT) { fprintf(stderr, "IW layout mismatch\n"); return 1; }
    long nwin, nwref, nwst;
    double *win  = read_doubles(argv[3], "iw_in.bin", &nwin);
    double *wref = read_doubles(argv[3], "iw_out.bin", &nwref);
    double *wst  = read_doubles(argv[3], "iw_status.bin", &nwst);
    int nw = (int)(nwin / EMBLEM_NIWIN);
    double *wout = malloc(sizeof(double) * EMBLEM_NIWOUT * nw);
    double t9 = now();
    CHECK(emblem_iw_cells(nw, win, wout, status));
    double t10 = now();
    long wbad = 0;
    for (long i = 0; i < (long)EMBLEM_NIWOUT * nw; i++) {
        double a = wout[i], b = wref[i];
        wbad += !((isnan(a) && isnan(b)) || a == b || fabs(a - b) <= rtol * (fabs(a) + fabs(b)) + 1e-18);
    }
    for (int k = 0; k < nw; k++) wbad += status[k] != (int32_t)wst[k];

    CHECK(emblem_finalize());

    // Exotic slices by name, on the reference's synthetic set: a name it lacks (ERR_EXOTIC), then kreepx, crustx
    char exo_dir[4096] = {0};
    {
        char path[4096]; snprintf(path, sizeof(path), "%s/exo_dir.txt", argv[3]);
        FILE *f = fopen(path, "r"); if (!f || !fgets(exo_dir, sizeof(exo_dir), f)) { fprintf(stderr, "no exo_dir\n"); return 2; }
        fclose(f);
    }
    char unknown_nm[EMBLEM_EXO_NLEN], nm[2 * EMBLEM_EXO_NLEN];
    memset(unknown_nm, ' ', sizeof(unknown_nm)); memcpy(unknown_nm, "nosuch", 6);
    memset(nm, ' ', sizeof(nm)); memcpy(nm, "kreepx", 6); memcpy(nm + EMBLEM_EXO_NLEN, "crustx", 6);
    CHECK(emblem_exotic_setup(1, unknown_nm));
    if (emblem_init(exo_dir, "coarse", mode, prec) != EMBLEM_ERR_EXOTIC) { fprintf(stderr, "unknown slice accepted\n"); return 1; }
    CHECK(emblem_exotic_setup(2, nm));
    CHECK(emblem_init(exo_dir, "coarse", mode, prec));
    int32_t esz[7]; CHECK(emblem_layout(esz));
    double ew[2 * EMBLEM_NOX], es0 = 0, es1 = 0; CHECK(emblem_exotic_oxides(2, ew));
    for (int o = 0; o < EMBLEM_NOX; o++) { es0 += ew[o]; es1 += ew[EMBLEM_NOX + o]; }
    if (fabs(es0 - 1) > 1e-12 || fabs(es1 - 1) > 1e-12 || ew[2] == ew[EMBLEM_NOX + 2]) { fprintf(stderr, "exotic oxides\n"); return 1; }
    const int ne_in = EMBLEM_NIN + 4;
    if (esz[0] != ne_in) { fprintf(stderr, "exotic layout %d != %d\n", esz[0], ne_in); return 1; }
    long nei, ner, nes;
    double *ein = read_doubles(argv[3], "exo_in.bin", &nei);
    double *eref = read_doubles(argv[3], "exo_out.bin", &ner);
    double *est = read_doubles(argv[3], "exo_status.bin", &nes);
    int ne = (int)(nei / ne_in);
    double *estate = malloc(sizeof(double) * EMBLEM_NSTATE * ne), *eout = malloc(sizeof(double) * EMBLEM_NOUT * ne);
    int32_t *estat = malloc(sizeof(int32_t) * ne);
    CHECK(emblem_reset_state(ne, estate));
    CHECK(emblem_solve_cells(ne, ein, estate, 1, eout, estat));
    long ebad = 0;
    for (long i = 0; i < (long)EMBLEM_NOUT * ne; i++) {
        if (i % EMBLEM_NOUT == EMBLEM_OUT_solve_us) continue;
        double a = eout[i], b = eref[i];
        ebad += !((isnan(a) && isnan(b)) || a == b || fabs(a - b) <= rtol * (fabs(a) + fabs(b)) + 1e-18);
    }
    for (int k = 0; k < ne; k++) ebad += estat[k] != (int32_t)est[k];
    CHECK(emblem_finalize());
    CHECK(emblem_exotic_setup(0, NULL));

    printf("threads %d  device %d  precision %g  start %.2f s  init %.2f s  cells %d\n", nt, mode,
           dev[EMBLEM_DEVICE_precision], t1 - t0, t2 - t1, n);
    printf("cold   %.3f s (%.1f us/cell, busy max %.3f min %.3f, re-solved on the CPU %g)  mismatched values %ld  "
           "statuses %ld\n", t4 - t3, 1e6 * (t4 - t3) / n, tm[1], tm[2], tm[EMBLEM_TIMING_n_redo], bad, badst);
    printf("seeded %.3f s (%.1f us/cell)  seeded %g cold %g retry %g  mean iters %.2f\n",
           t6 - t5, 1e6 * (t6 - t5) / n, ts[3], ts[4], ts[5], ts[6]);
    printf("capacities %.3f s (%.1f us/item, %d items)  mismatched values or statuses %ld\n",
           t8 - t7, 1e6 * (t8 - t7) / nc, nc, cbad);
    printf("IW %.3f s (%.1f us/item, %d items)  mismatched values or statuses %ld\n",
           t10 - t9, 1e6 * (t10 - t9) / nw, nw, wbad);
    printf("exotic slices by name (kreepx, crustx): %d cells, stride %d  mismatched values or statuses %ld\n", ne, ne_in, ebad);
    emblem_stop();
    return (bad == 0 && badst == 0 && cbad == 0 && wbad == 0 && ebad == 0) ? 0 : 1;
}
