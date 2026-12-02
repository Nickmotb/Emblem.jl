// Runtime start for libemblem: thread count per rank, MPI-safe environment, Julia init and shutdown.
// Compiled into the library next to PackageCompiler's julia_init.c (init_julia, shutdown_julia).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sched.h>
#endif
#include "julia_init.h"

static int emblem_started = 0;
static int emblem_threads_used = 0;

static int env_int(const char *name) {
    const char *s = getenv(name);
    return (s != NULL && *s != '\0') ? atoi(s) : 0;
}

// Threads: explicit > EMBLEM_NUM_THREADS > SLURM_CPUS_PER_TASK > 1 under Slurm/MPI launchers > affinity (Linux) > 1
static int emblem_resolve_threads(int req) {
    int n;
    if (req > 0) return req;
    if ((n = env_int("EMBLEM_NUM_THREADS")) > 0) return n;
    if ((n = env_int("SLURM_CPUS_PER_TASK")) > 0) return n;
    // ranks without --cpus-per-task: one thread each (the affinity mask may span a socket)
    if (getenv("SLURM_JOB_ID") != NULL || env_int("OMPI_COMM_WORLD_LOCAL_SIZE") > 1 ||
        env_int("MPI_LOCALNRANKS") > 1 || env_int("PMI_LOCAL_SIZE") > 1)
        return 1;
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) return CPU_COUNT(&set);
#endif
    return 1;
}

// Start Julia once per process; returns the thread count (or the count of the earlier start)
int emblem_start(int nthreads_req) {
    if (emblem_started) return emblem_threads_used;
    int nt = emblem_resolve_threads(nthreads_req);
    // UCX (OpenMPI) and Julia both handle SIGSEGV: leave it to Julia (only if unset)
#ifdef _WIN32
    if (getenv("UCX_ERROR_SIGNALS") == NULL) _putenv_s("UCX_ERROR_SIGNALS", "");
#else
    setenv("UCX_ERROR_SIGNALS", "", 0);
#endif
    char targ[32];
    snprintf(targ, sizeof(targ), "--threads=%d", nt);
    char *argv[] = {"emblem", targ, NULL};
    init_julia(2, argv);
    emblem_started = 1;
    emblem_threads_used = nt;
    return nt;
}

void emblem_stop(void) {
    if (!emblem_started) return;
    shutdown_julia(0);
    emblem_started = 0;
}
