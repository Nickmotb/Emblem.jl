# Parallelization

## CPU batch solve

- `solve_points` / `solve_points!` with `CPUDevice`: threads, chunks, one workspace per task.
- `PointState`: seeding across time steps.
- Errors and statuses per point.
- Throughput: cold versus seeded, threads.

```@docs
solve_points
solve_points!
PointState
CPUDevice
Emblem.Workspace
Emblem.workspace
```

## GPU batch solve

- `GPUDevice`: backend, precision, batch size.
- Host stage on the CPU, the kernel, deferred points re-solved on the CPU.
- What differs from the CPU path (one corrected R pass, Float32).
- Throughput and when the GPU pays off.

```@docs
GPUDevice
```
