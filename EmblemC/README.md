# EmblemC: EMBLEM as a shared library

`libemblem` exposes EMBLEM's cell equilibration through a C ABI, for StagYY (Fortran via `iso_c_binding`).
EmblemC is a subproject: `using Emblem` never loads it, and its build tools (PackageCompiler) live in `build/`.

## Build

```sh
julia --project=EmblemC/build EmblemC/build/build_library.jl            # CPU flavour, generic CPU target
julia --project=EmblemC/build EmblemC/build/build_library.jl --cpu=native   # this machine only
julia --project=EmblemC/build EmblemC/build/build_library.jl --gpu=cuda     # GPU flavour (cuda, metal, amdgpu)
julia --project=EmblemC EmblemC/test/runtests.jl                         # entry points as Julia functions
julia --project=EmblemC EmblemC/test/smoke.jl                            # C and Fortran callers against the library
```

The output goes to `EmblemC/build/libemblem/{lib,include,share}` (a GPU flavour: `build/libemblem-<gpu>/`; Windows:
the DLLs in `bin/`). Build on each target
architecture (Euler for production). `include/emblem.h`, `fortran/emblem_api.f90` and `fortran/emblem_api_dummy.f90`
(the same module with failing stubs and `EMB_LIB_PRESENT = .false.`, for consumer builds without the library) are
generated from `src/layout.jl` (`build/gen_interfaces.jl`). The C compiler: `--cc`, else `JULIA_CC`, else the first of cc, gcc,
clang that links; on Windows PackageCompiler's own MinGW if none.

Link: `-L<libemblem>/lib -lemblem -Wl,-rpath,<libemblem>/lib -Wl,-rpath,<libemblem>/lib/julia` (Windows:
`-L<libemblem>/bin -lemblem`, and `bin/` on `PATH` at run time).

**Flavours.** One API and layout; the flavour only decides which devices `emblem_init` can use. The CPU flavour
compiles EmblemC alone. A GPU flavour (`--gpu=cuda|metal|amdgpu`) compiles a generated project,
`build/flavour/<gpu>/` (EmblemC, Emblem and the backend package), so the library also holds the backend and
`EmblemC<Backend>Ext`, and bundles the backend's runtime (lazy artifacts: for CUDA, CUDA_Runtime_jll). Build a GPU
flavour where that GPU is present: its precompile run then exercises the GPU branch. A GPU flavour's default CPU
target is PackageCompiler's with `+aes` in every clone (Random123, in every GPU stack, emits AES intrinsics that
Julia's named targets cannot compile; AES: x86_64 since 2010, ARMv8 crypto). The kernel itself is compiled at run
time, in `emblem_init` (CUDA on the RTX 4070 SUPER: ~37 s Float64, ~23 s Float32). Its tests and smoke run from the
flavour project:

```sh
julia --project=EmblemC/build/flavour/cuda EmblemC/test/runtests.jl           # CPU tests + GPU branch tests
julia --project=EmblemC/build/flavour/cuda EmblemC/test/smoke.jl --device=gpu [--precision=32]
julia --project=EmblemC EmblemC/test/smoke.jl --flavour=cuda                  # the CUDA build on the CPU
```

## Calls

| Call | Purpose |
|---|---|
| `emblem_start(n)` | start the runtime once per rank; returns the thread count |
| `emblem_settings(values)` | before `emblem_init`: EMBLEM settings (`SET` rows: `fluid_Pmax`, `silicate`, `slopes`), NaN = default |
| `emblem_init(dir, tag, device, precision)` | load the tables, one workspace per thread |
| `emblem_layout_ok()` (Fortran) | compiled constants match the library |
| `emblem_reset_state(n, state)` | blank warm-start states (allocation, restart) |
| `emblem_solve_cells(n, in, state, seeded, out, status)` | closed solve of n cells, threaded |
| `emblem_solve_cell(in, state, seeded, out, status)` | one cell, serial (Darcy sweep) |
| `emblem_solve_cells_at_fO2(n, in, fO2, frame, state, seeded, out, status)` | imposed fO2 (absolute, ΔFMQ, ΔIW); implied Oex in the last output |
| `emblem_capacity_cells(n, in, out, status)` | no solve: a_H2O = 1 solid capacity and melt solubility (`CIN` rows P, T, x_solid, x_melt, FeR; `COUT` rows Csat_solid, Csat_melt, wt%), threaded, CPU; off-grid points take the edge values (not flagged) |
| `emblem_cap_layout(sizes)`, `emblem_cap_layout_ok()` (Fortran) | capacity-call layout [NCIN, NCOUT] matches the library |
| `emblem_iw_cells(n, in, out, status)` | iron-wüstite buffer of solved cells (`IWIN` rows P, T, logfO2; `IWOUT` rows IW, dIW): a solve's ΔIW from its output, not a solve row; no tables needed |
| `emblem_iw_layout(sizes)`, `emblem_iw_layout_ok()` (Fortran) | IW-call layout [NIWIN, NIWOUT] matches the library |
| `emblem_last_timing(t)`, `emblem_device_info(info)` | diagnostics |
| `emblem_finalize()`, `emblem_stop()` | release workspaces, shut the runtime down |

Pass `seeded = 1` always: a cell is warm-started only when its previous solve converged, and a seeded failure is retried cold.

## Melting

EMBLEM does not change the melt fraction. A solve partitions at the cell's `phi` and reports how far the cell is from
its melting temperature; the caller finds `phi` with its own melting model and solves again.

| Row | Meaning |
|---|---|
| in `Tdry` | the caller's dry melting temperature of the cell at its `phi` [K]; NaN or ≤ 0: EMBLEM's default dry solidus |
| out `dT` | depression of that temperature by the volatiles in the melt [K] (no melt: the incipient one). The cell melts further where T > Tdry − dT |
| out `ddT_dphi`, `ddT_dT` | its slopes at fixed budgets and `Tdry`; setting `slopes` = 1 (two more seeded solves per cell, three without melt, CPU), else NaN. Without melt `ddT_dphi` is the first melt's, NaN where `S_eq` > 0 |
| out `S_eq`, `w_silicate` | melt-free cell with a free liquid: the silicate that liquid holds beside the solid [g / g cell], at most the whole rock (1; so near and above `Tdry`), and its mass fraction in the liquid. A cell that melts starts from `phi` = `S_eq`: with less melt than that the melt is this liquid with too little silicate. `dT` is that of the liquid without its silicate, hence large |

Setting `silicate` = 0 restores a pure C-O-H fluid (a_H2O = 1 beside free water; `S_eq` = 0).

## Devices

`emblem_init(dir, tag, device, precision)`: `EMBLEM_DEVICE_CPU`, `EMBLEM_DEVICE_GPU` or `EMBLEM_DEVICE_AUTO`;
`precision` 64 or 32 (the GPU's; the CPU always solves in Float64; Metal has no Float64 and runs 32). The rows,
statuses and states are the same on every device: states move freely between devices and calls. Only
`emblem_solve_cells` runs on the GPU; `emblem_solve_cell` and `emblem_solve_cells_at_fO2` stay on the CPU.

- **GPU** without a usable device or in the CPU flavour: `EMBLEM_ERR_NO_GPU`. **AUTO** then runs on the CPU
  (`reason` in `emblem_device_info`: `REASON_NO_GPU_LIB`, `REASON_NO_DEVICE`). To hide the devices from a GPU
  flavour: `CUDA_VISIBLE_DEVICES=-1` (an empty value is dropped on Windows).
- **A/B on the caller's cells.** The first seeded call of at least 1024 cells (90 % of them warm) runs on the CPU,
  the next on the GPU, both timed. A rank calls with its own cells every step, so this settles it for that call
  size: AUTO keeps the faster device (`n_star` = the probed call size if the GPU won, Inf if the CPU did; calls of
  at least `n_star` cells go to the GPU). GPU mode stays on the GPU and warns once, with the ratio, if the CPU was
  faster. `cpu_rate` and `gpu_rate` (cells/s) report the A/B.
- **Device failure** during a call (memory, launch, kernel): that call is re-run on the CPU and returns `OK`; the
  process stays on the CPU (`REASON_GPU_FAILED`).
- **GPU cells** solved on the CPU, in Float64: cells the kernel hands back (`n_redo` in `emblem_last_timing`) and
  cold retries of failed seeded cells (`n_retry`, as on the CPU). `solve_us` of a GPU cell is the call's wall
  time over its cells (plus the cell's own time where the CPU re-solved it).
- **Ranks and devices.** The device is the node-local rank (`SLURM_LOCALID`, `OMPI_COMM_WORLD_LOCAL_RANK`,
  `MPI_LOCALRANKID`, `PMI_LOCAL_RANK`) modulo the visible devices. The batch (up to 2^16 cells) is sized so that
  two buffer sets take at most half the device's free memory (`gpu_mem_gb`); ranks share a device.
- **When the GPU pays.** Only the root solve runs on the device; curve assembly (staging) stays on the rank's CPU
  threads (~6 µs per cell on one thread; a whole CPU solve ~11 µs). On StagYY cells with an RTX 4070 SUPER (consumer
  card, Float64 at 1/64 rate), 49152 cells per call and about a time step between calls, the GPU is ~1.3× the CPU
  on 1 thread and ~0.4× on 16 in Float64, ~1.8× and ~1.1× in Float32; smaller calls favour the CPU.
  Each GPU process holds ~3.1 GB (Float64; ~1.7 GB Float32) of device
  memory, mostly the kernel's reserved local memory: count ranks per GPU accordingly. Data-centre GPUs (Float64 at
  half rate) and large calls per rank (3D, or one rank gathering its node's cells) are where it is meant to pay; AUTO
  measures it per rank.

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
