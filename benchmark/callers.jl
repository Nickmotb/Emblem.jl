# EMBLEM callers: every way of calling the solver, each block timed with BenchmarkTools.
#
# Every block is standalone: it loads what it needs and can be pasted into a REPL on its own (a table set already
# loaded as `src` is reused). Run the whole file from the repository root, all threads for the bulk blocks:
#     julia --project=benchmark -t auto benchmark/callers.jl
# The `# Measured:` line under each header gives the median and mean time of one call and the throughput it implies
# (Apple M2 Ultra, 16 performance + 8 efficiency cores, Julia 1.13.4, TableSource(:default), Float64; bulk blocks:
# 20 000 random points from 0.5 to 125 GPa; measured 2026-11-30). GPU blocks (section D): NVIDIA RTX 4070 SUPER (12 GB,
# CUDA 6.5.1) with an AMD Ryzen 7 9800X3D host (8 cores, 16 threads), Windows 11, Julia 1.13.4, TableSource(:default),
# 100 000 points, measured 2026-11-30.
#
#   A. One point, one thread                        B. Bulk, one thread (ntasks = 1)
#      A1 closed system, cold                          B1 closed system, cold
#      A2 closed system, seeded (next time step)       B2 closed system, seeded
#      A3 imposed fO2 -> implied budgets               B3 imposed fO2 -> implied budgets
#      A4 imposed fO2 and fH2                       C. Bulk, all CPU threads
#      A5 imposed carbon activity                      C1 closed system, cold
#      A6 graphite + fH2 + fluid, fO2 from S = 1       C2 closed system, seeded
#      A7 lean (GPU) profile on the CPU                C3 imposed fO2 -> implied budgets
#      A8 live MAGEMin records                      D. Bulk, GPU (CUDA)
#                                                      D1 cold, Float32   D2 seeded, Float32   D3 cold, Float64



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A1. ONE POINT, closed system, cold: P, T, X, phi, Oex, C, H -> fO2 and the state                          ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 92.6 µs, mean 98.3 µs -> 10 800 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))            # tabled MAGEMin records (thread-safe, GPU-ready)
s = Settings()
p = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
          solid = Composition(HARZBURGITE), melt = Composition(BASALT))
b = @benchmark solve_point($p, $src, $s)
display(b)
println("A1 closed, cold: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A2. ONE POINT, closed system, seeded: the same cell one time step later, started from its last solution    ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 83.1 µs, mean 87.9 µs -> 12 000 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s    = Settings()
p    = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
             solid = Composition(HARZBURGITE), melt = Composition(BASALT))
prev = solve_point(p, src, s)                                 # the cell's solution at the previous step
q    = Point(P = 1.002p.P, T = p.T + 2, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = p.solid, melt = p.melt)
b = @benchmark solve_point($q, $src, $s, CPUDevice(), $prev)
display(b)
println("A2 closed, seeded: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A3. ONE POINT, imposed fO2 -> the state and the budgets it implies (Oex; buffered or sensor experiments)   ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 46.6 µs, mean 49.8 µs -> 21 400 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s = Settings()
p = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,   # p.Oex is not used
          solid = Composition(HARZBURGITE), melt = Composition(BASALT))
f = -6.0                                                      # log10 fO2
b = @benchmark solve_at_fO2($p, $src, $s, $f)                 # = solve_point(p, src, s; fix = Fix(fO2 = f)); `.Oex`: implied
display(b)
println("A3 imposed fO2: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A4. ONE POINT, imposed fO2 and fH2 (double capsule): O and H opened, their budgets are outputs             ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 47.5 µs, mean 50.6 µs -> 21 000 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
p   = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
            solid = Composition(HARZBURGITE), melt = Composition(BASALT))
ref = solve_point(p, src, s)                                  # a closed solution supplies consistent intensives
fix = Fix(fO2 = ref.result.logfO2, fH2 = exp(ref.inner.y))    # fH2 [bar]
b = @benchmark solve_point($p, $src, $s; fix = $fix)          # outputs(sol).H_exchange: H given to the outside
display(b)
println("A4 imposed fO2 + fH2: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A5. ONE POINT, imposed carbon activity: C opened (exchanged with the outside), fO2 solved                  ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 72.5 µs, mean 76.5 µs -> 13 800 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
p   = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
            solid = Composition(HARZBURGITE), melt = Composition(BASALT))
ref = solve_point(p, src, s)
fix = Fix(aC = exp(ref.inner.x))                              # or Fix(aC = :saturated): graphite/carbonate capsule
b = @benchmark solve_point($p, $src, $s; fix = $fix)          # outputs(sol).C_exchange: C given to the outside
display(b)
println("A5 imposed a_C: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A6. ONE POINT, a_C + fH2 + fluid amount imposed: fO2 from fluid saturation (S = 1), O opened               ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 48.7 µs, mean 51.7 µs -> 20 500 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
p   = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
            solid = Composition(HARZBURGITE), melt = Composition(BASALT))
ref = solve_point(p, src, s)
fix = Fix(aC = exp(ref.inner.x), fH2 = exp(ref.inner.y), n = ref.inner.n, open = :O)   # n: mol fluid / g point
b = @benchmark solve_point($p, $src, $s; fix = $fix)          # sol.point.Oex: the implied budget
display(b)
println("A6 fO2 from S = 1: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A7. ONE POINT, lean (GPU-kernel) solver profile run on the CPU: hard points come back DEFERRED             ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 92.2 µs, mean 96.9 µs -> 10 800 calls/s on one thread
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
@isdefined(src) || (src = TableSource(:default))
s = Settings()
p = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
          solid = Composition(HARZBURGITE), melt = Composition(BASALT))
b = @benchmark solve_point($p, $src, $s, GPUDevice())         # profile tag only: no backend needed
display(b)
println("A7 lean profile: median $(round(median(b).time / 1e3; digits = 1)) µs, mean $(round(mean(b).time / 1e3; digits = 1)) µs, ",
        "$(round(Int, 1e9 / median(b).time)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  A8. ONE POINT, live MAGEMin records (any bulk, any CurveSettings; MAGEMin_C loaded on first use)           ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 78.7 ms, mean 77.7 ms -> 12.7 calls/s (MAGEMin on all threads)
using Emblem, BenchmarkTools, Statistics
using Emblem: HARZBURGITE, BASALT
s    = Settings()
live = LiveSource(CurveSettings())
p    = Point(P = 5.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-2,
             solid = Composition(HARZBURGITE), melt = Composition(BASALT))
b = @benchmark solve_point($p, $live, $s) samples = 20 seconds = 60
display(b)
println("A8 live MAGEMin: median $(round(median(b).time / 1e6; digits = 1)) ms, mean $(round(mean(b).time / 1e6; digits = 1)) ms, ",
        "$(round(1e9 / median(b).time; digits = 1)) calls/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  B1. BULK, one thread, closed system, cold                                                                 ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 1.473 s, mean 1.476 s per 20 000 points -> 73.7 µs/point, 13 600 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)                                     # random cells: 0.5-125 GPa, 60 % with melt
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)            # or solve_points(pts, src, s; ...)
b = @benchmark solve_points!($out, $pts, $src, $s; ntasks = 1) samples = 10 seconds = 120 evals = 1
display(b)
println("B1 bulk 1 thread, cold: median $(round(median(b).time / 1e9; digits = 3)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 1)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  B2. BULK, one thread, closed system, seeded: one PointState per cell, kept between time steps              ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 0.914 s, mean 0.914 s per 20 000 points -> 45.7 µs/point, 21 900 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
moved = [Point(P = 1.002x.P, T = x.T + 2, phi = x.phi, Oex = x.Oex, C = x.C, H = x.H, solid = x.solid, melt = x.melt)
         for x in pts]                                        # the same cells one step later
out   = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
step1 = fill(PointState{Float64}(s), N)                       # unsolved: the first call is cold
solve_points!(out, pts, src, s; state = step1, ntasks = 1)    # step 1 fills the states
b = @benchmark solve_points!($out, $moved, $src, $s; state = st, ntasks = 1) setup = (st = copy($step1)) samples = 10 seconds = 120 evals = 1
display(b)
println("B2 bulk 1 thread, seeded: median $(round(median(b).time / 1e9; digits = 3)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 1)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  B3. BULK, one thread, imposed fO2 per point -> states and implied budgets (one Fix per point)              ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured: median 0.700 s, mean 0.701 s per 20 000 points -> 35.0 µs/point, 28 600 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
ref = solve_points(pts, src, s)                               # an fO2 per cell (here: its closed solution, + 0.5)
fix = [Fix(fO2 = isfinite(r.logfO2) ? r.logfO2 + 0.5 : -8.0) for r in ref]   # one Fix type for all points
b = @benchmark solve_points!($out, $pts, $src, $s; fix = $fix, ntasks = 1) samples = 10 seconds = 120 evals = 1
display(b)
println("B3 bulk 1 thread, imposed fO2: median $(round(median(b).time / 1e9; digits = 3)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 1)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  C1. BULK, all CPU threads, closed system, cold (tasks take chunks of points as they finish)                ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (24 threads): median 0.0830 s, mean 0.0830 s per 20 000 points -> 4.15 µs/point, 241 000 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
b = @benchmark solve_points!($out, $pts, $src, $s; ntasks = Threads.nthreads()) samples = 30 seconds = 60 evals = 1
display(b)
println("C1 bulk $(Threads.nthreads()) threads, cold: median $(round(median(b).time / 1e9; digits = 4)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  C2. BULK, all CPU threads, closed system, seeded (time stepping)                                          ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (24 threads): median 0.0519 s, mean 0.0523 s per 20 000 points -> 2.60 µs/point, 385 000 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
moved = [Point(P = 1.002x.P, T = x.T + 2, phi = x.phi, Oex = x.Oex, C = x.C, H = x.H, solid = x.solid, melt = x.melt)
         for x in pts]
out   = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
step1 = fill(PointState{Float64}(s), N)
solve_points!(out, pts, src, s; state = step1)
b = @benchmark solve_points!($out, $moved, $src, $s; state = st, ntasks = Threads.nthreads()) setup = (st = copy($step1)) samples = 30 seconds = 60 evals = 1
display(b)
println("C2 bulk $(Threads.nthreads()) threads, seeded: median $(round(median(b).time / 1e9; digits = 4)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  C3. BULK, all CPU threads, imposed fO2 per point -> states and implied budgets                             ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (24 threads): median 0.0397 s, mean 0.0398 s per 20 000 points -> 1.99 µs/point, 504 000 points/s
using Emblem, BenchmarkTools, Statistics, Random
using Emblem: BASALT, table_solid
@isdefined(src) || (src = TableSource(:default))
s   = Settings()
N   = 20_000
rng = MersenneTwister(14)
pts = map(1:N) do _
    k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
    Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
          Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
          solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
end
out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
ref = solve_points(pts, src, s)
fix = [Fix(fO2 = isfinite(r.logfO2) ? r.logfO2 + 0.5 : -8.0) for r in ref]
b = @benchmark solve_points!($out, $pts, $src, $s; fix = $fix, ntasks = Threads.nthreads()) samples = 30 seconds = 60 evals = 1
display(b)
println("C3 bulk $(Threads.nthreads()) threads, imposed fO2: median $(round(median(b).time / 1e9; digits = 4)) s, ",
        "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")



# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  D. GPU (CUDA). Closed system here (`fix` works too: one kernel per set of Fix modes); TableSource only.   ║
# ║     Curves are built on the host threads, points solved in batches on the device, DEFERRED points          ║
# ║     re-solved on the CPU.                                                                                  ║
# ║     Setup on the CUDA machine (once):  julia --project=benchmark -e 'using Pkg; Pkg.add("CUDA")'           ║
# ║     (Julia 1.13: CUDA and MAGEMin_C 2.4 conflict, so use a separate env with Emblem (dev), CUDA,           ║
# ║     BenchmarkTools and Statistics, and run the D blocks from it)                                           ║
# ║     The D blocks run only with EMBLEM_GPU=1 in the environment, all host threads:                          ║
# ║       bash:        EMBLEM_GPU=1 julia --project=benchmark -t auto benchmark/callers.jl                     ║
# ║       PowerShell:  $env:EMBLEM_GPU=1; julia --project=benchmark -t auto benchmark/callers.jl               ║
# ║     (or set ENV["EMBLEM_GPU"] = "1" and paste a D block alone)                                             ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝

# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  D1. BULK, GPU (CUDA), Float32 kernels, cold                                                               ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (RTX 4070 SUPER, 16 host threads): median 0.390 s, mean 0.396 s per 100 000 points -> 3.90 µs/point,
#   256 000 points/s (CPU, 16 threads, same points: 0.539 s, 185 000 points/s)
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using CUDA                                                # loads EMBLEM's GPU extension
end
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using Emblem, BenchmarkTools, Statistics, Random
    using Emblem: BASALT, table_solid
    @isdefined(src) || (src = TableSource(:default))
    s   = Settings()
    N   = 100_000
    rng = MersenneTwister(14)
    pts = map(1:N) do _
        k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
        Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
              Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
              solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
    end
    out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
    gpu = GPUDevice(CUDABackend())                            # precision = Float32 (default); devices = all
    solve_points!(out, pts, src, s, gpu)                      # first call compiles the kernel
    b = @benchmark solve_points!($out, $pts, $src, $s, $gpu; batch = 2^16, ntasks = Threads.nthreads()) samples = 20 seconds = 120 evals = 1
    display(b)
    println("D1 GPU Float32, cold: median $(round(median(b).time / 1e9; digits = 4)) s, ",
            "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")
end

# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  D2. BULK, GPU (CUDA), Float32 kernels, seeded (time stepping)                                             ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (RTX 4070 SUPER, 16 host threads): median 0.293 s, mean 0.292 s per 100 000 points -> 2.93 µs/point,
#   342 000 points/s
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using CUDA
end
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using Emblem, BenchmarkTools, Statistics, Random
    using Emblem: BASALT, table_solid
    @isdefined(src) || (src = TableSource(:default))
    s   = Settings()
    N   = 100_000
    rng = MersenneTwister(14)
    pts = map(1:N) do _
        k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
        Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
              Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
              solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
    end
    moved = [Point(P = 1.002x.P, T = x.T + 2, phi = x.phi, Oex = x.Oex, C = x.C, H = x.H, solid = x.solid, melt = x.melt)
             for x in pts]
    out   = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
    gpu   = GPUDevice(CUDABackend())
    step1 = fill(PointState{Float64}(s), N)
    solve_points!(out, pts, src, s, gpu; state = step1)       # step 1 (also compiles the kernel)
    b = @benchmark solve_points!($out, $moved, $src, $s, $gpu; state = st) setup = (st = copy($step1)) samples = 20 seconds = 120 evals = 1
    display(b)
    println("D2 GPU Float32, seeded: median $(round(median(b).time / 1e9; digits = 4)) s, ",
            "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")
end

# ╔════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  D3. BULK, GPU (CUDA), Float64 kernels, cold (CUDA has Float64; slower on consumer cards)                  ║
# ╚════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
# Measured (RTX 4070 SUPER, 16 host threads): median 1.033 s, mean 1.045 s per 100 000 points -> 10.33 µs/point,
#   96 800 points/s
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using CUDA
end
if get(ENV, "EMBLEM_GPU", "0") == "1"
    using Emblem, BenchmarkTools, Statistics, Random
    using Emblem: BASALT, table_solid
    @isdefined(src) || (src = TableSource(:default))
    s   = Settings()
    N   = 100_000
    rng = MersenneTwister(14)
    pts = map(1:N) do _
        k = rand(rng, 1:3); P = k == 1 ? 0.5 + 6rand(rng) : k == 2 ? 7 + 18rand(rng) : 25 + 100rand(rng)
        Point(P = P, T = k == 1 ? 1100 + 800rand(rng) : 1400 + 2000rand(rng), phi = rand(rng) < 0.4 ? 0.0 : 0.005 + 0.15rand(rng),
              Oex = 10.0^(-4 + 2rand(rng)) * rand(rng, (-1, 1)), C = 10.0^(-4 + 1.5rand(rng)), H = 10.0^(-3.5 + 2rand(rng)),
              solid = table_solid(rand(rng)^2), melt = Composition(BASALT))
    end
    out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, N)
    gpu = GPUDevice(CUDABackend(); precision = Float64)
    solve_points!(out, pts, src, s, gpu)
    b = @benchmark solve_points!($out, $pts, $src, $s, $gpu; batch = 2^16, ntasks = Threads.nthreads()) samples = 20 seconds = 120 evals = 1
    display(b)
    println("D3 GPU Float64, cold: median $(round(median(b).time / 1e9; digits = 4)) s, ",
            "$(round(median(b).time / 1e3 / N; digits = 2)) µs/point, $(round(Int, N * 1e9 / median(b).time)) points/s")
end
