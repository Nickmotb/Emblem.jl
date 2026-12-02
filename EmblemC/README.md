# EmblemC: EMBLEM as a shared library

`libemblem` exposes EMBLEM's cell equilibration through a C ABI, for StagYY (Fortran via `iso_c_binding`).
EmblemC is a subproject: `using Emblem` never loads it, and its build tools (PackageCompiler) live in `build/`.

## Build

```sh
julia --project=EmblemC/build EmblemC/build/build_library.jl            # generic CPU target
julia --project=EmblemC/build EmblemC/build/build_library.jl --cpu=native   # this machine only
julia --project=EmblemC EmblemC/test/runtests.jl                         # entry points as Julia functions
julia --project=EmblemC EmblemC/test/smoke.jl                            # C and Fortran callers against the library
```

The output goes to `EmblemC/build/libemblem/{lib,include,share}`. Build on each target architecture (Euler for production).
`include/emblem.h` and `fortran/emblem_api.f90` are generated from `src/layout.jl` (`build/gen_interfaces.jl`).

Link: `-L<libemblem>/lib -lemblem -Wl,-rpath,<libemblem>/lib -Wl,-rpath,<libemblem>/lib/julia`.

## Calls

| Call | Purpose |
|---|---|
| `emblem_start(n)` | start the runtime once per rank; returns the thread count |
| `emblem_init(dir, tag, device, precision)` | load the tables, one workspace per thread |
| `emblem_layout_ok()` (Fortran) | compiled constants match the library |
| `emblem_reset_state(n, state)` | blank warm-start states (allocation, restart) |
| `emblem_solve_cells(n, in, state, seeded, out, status)` | closed solve of n cells, threaded |
| `emblem_solve_cell(in, state, seeded, out, status)` | one cell, serial (Darcy sweep) |
| `emblem_solve_cells_at_fO2(n, in, fO2, frame, state, seeded, out, status)` | imposed fO2 (absolute, ΔFMQ, ΔIW); implied Oex in the last output |
| `emblem_last_timing(t)`, `emblem_device_info(info)` | diagnostics |
| `emblem_finalize()`, `emblem_stop()` | release workspaces, shut the runtime down |

Pass `seeded = 1` always: a cell is warm-started only when its previous solve converged, and a seeded failure is retried cold.

## Threads and Slurm

Threads per rank: the `emblem_start` argument if > 0, else `EMBLEM_NUM_THREADS`, else `SLURM_CPUS_PER_TASK`,
else 1 under Slurm or an MPI launcher, else the affinity mask (Linux), else 1. Only Fortran's main thread calls MPI
(`MPI_THREAD_FUNNELED` suffices). `UCX_ERROR_SIGNALS=""` is set if unset (UCX and Julia both handle SIGSEGV).

**(a) One rank per core (default).** EMBLEM runs single-threaded in each rank.

```sh
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
srun ./stagyy par
```

**(b) Hybrid, for melt-rich runs with high rank imbalance.** Fewer ranks, each with c EMBLEM threads.

```sh
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=4
srun --cpu-bind=cores ./stagyy par
```

The output row `solve_us` holds the wall time spent on each cell in the call (cold retry included), the cell's
predicted cost at the next step: the weights for distributing cells between ranks.

Choose from `emblem_last_timing` (wall, max and min busy time per rank and step): large max/min ratios across
ranks favour (b).

## Tables

`emblem_init` takes the tables directory and tag (e.g. `gen`, `default`). The tables are memory-mapped read-only,
so ranks on a node share the page cache.
