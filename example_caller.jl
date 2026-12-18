# Example caller: how to call EMBLEM. Run with `julia -t auto example_caller.jl` (threads for bulk solves).
#
#   1. Inputs: a point                       5. Single point, live MAGEMin            (RUN_LIVE)
#   2. Solid curves: the source              6. Bulk solves on CPU threads, cold and seeded
#  2b. Table sets: generate, delete          7. Bulk solves on the GPU, cold and seeded (RUN_GPU)
#   3. Single point, tabled
#   4. Single point, seeded (next time step)
#  4b. Single point at an imposed fO2 (buffered experiments)

push!(LOAD_PATH, @__DIR__) # Alternatively, '] activate .'
using Emblem

const RUN_LIVE = false          # live MAGEMin calls: needs MAGEMin_C installed, ~0.1-0.3 s per point
const RUN_GPU  = false          # GPU bulk: needs a backend package (Metal on Apple silicon; CUDA or AMDGPU elsewhere)



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  1. INPUTS: a point                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# --- Budgets as mass fractions of the point (H as H2O-equivalent); oxides in OX order
#     (SiO2 MgO FeO CaO Al2O3 Na2O Cr2O3, normalised on construction)
p = Point(P     = 1.0,                        # pressure [GPa]
          T     = 1600.0,                      # temperature [K]
          phi   = 0.05,                        # melt mass fraction [-]
          Oex   = 1e-4,                        # excess oxygen [-], may be < 0
          C     = 1e-4,                        # carbon [-]
          H     = 5e-2,                        # hydrogen as H2O [-]
          solid = Composition(HARZBURGITE),    # or table_solid(x): harzburgite-basalt mix, x = basalt fraction
          melt  = Composition(BASALT));


# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  2. SOLID CURVES: the source                                                       ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# --- Live: MAGEMin at every point (slow; any CurveSettings, e.g. DHMS off, or one R pass as TOex)
live = LiveSource(CurveSettings(dhms = true, R_consistent = true));

# --- Tables: MAGEMin records generated once into gen/<set>, interpolated (fast, thread-safe; needed for bulk/GPU).
#     A set solves with the CurveSettings, composition line and phase flags it was generated with.
list_tables()                        # sets in gen/: line, axes, fe/water/carb completeness, size
src = TableSource(:default);          # Earth, default resolution;  TableSource(:default, :moon) → gen/moon_default


# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  2b. TABLE SETS: generate, delete                                                  ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# generate_tables prints grid, MAGEMin runs, time and disk estimate, then requires confirmation.
# Done in chunks -> Same call again resumes an interrupted set.
# Needs MAGEMin_C; runs on all Julia threads (julia -t auto).
#
#   generate_tables(res = :coarse)                          # presets :coarse (tests) | :default | :fine
#   generate_tables(res = (nP = 50, nT = 50, nX = 7),       # custom axes (missing ones from :default)
#                   fe = (nR = 36,), water = (na = 12,),    #  per-table axes: fe nR; water nRw, na, nRu
#                   tag = "mytest")                         #  folder name (else built from the axes)
#   generate_tables(res = :default, tables = :carb)         # add one table (:fe, :water, :carb) to an existing set
#
# Another body: its line end-members em0 (x = 0) and em1 (x = 1) plus a name → folder "<name>_<res>".
# A Composition takes oxide names in any order (missing = 0) or a vector in OX order; any units, normalised.
moon_harz   = Composition([:SiO2, :MgO, :FeO, :CaO, :Al2O3, :Na2O, :Cr2O3], [43.4, 32.0, 13.0, 4.5, 6.0, 0.09, 0.61]);
moon_basalt = Composition([:SiO2, :MgO, :FeO, :CaO, :Al2O3, :Na2O], [50.47, 7.58, 10.43, 11.39, 14.70, 2.79]);
#   generate_tables(res = :default, name = :moon,
#                   endmembers = (em0 = moon_harz, em1 = moon_basalt),   # optional: h2o_excess = (80.0, 800.0)
#                   hydrous = false,      # no hydrous phases in the buffered runs (anhydrous body; changes the tables)
#                   dhms = false)         # no DHMS term (assembly only: on a finished set it just updates the header) → gen/moon_default
#  points on its line: table_solid(x, TableSource(:default, :moon))
#
# Other keywords: cs = CurveSettings(...) (stored with the set), sectors (three P-T boxes), dir, resume = false
# (start over), chunk (MAGEMin runs between progress saves). A set keeps its line and hydrous flag: to change them,
# delete it first.
#
#   clear_tables("moon_coarse")                  # delete one set
#   clear_tables("default"; tables = :carb)      # delete one table of a set
#   clear_tables()                               # delete EVERY set in gen/



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  3. SINGLE POINT, tabled                                                           ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# --- Settings: solver knobs (defaults shown in src/types.jl) and extra Outputs fields carried in Result.extras
s = Settings(extras = select_outputs(:dFMQ, :FeR_solid, :aH2O));

# --- Solve (CPUDevice: full profile; GPUDevice: lean profile, as inside a kernel, hard points DEFERRED)
sol = solve_point(p, src, s, CPUDevice());
r   = sol.result
r.status == CONVERGED || @warn "not converged: $(r.status)"   # also OVER_/UNDER_BUDGET, BRACKET_FAILED, ...
dFMQ, FeR, aH2O = r.extras                                    # Settings.extras order

# --- Report:
report(p, sol, s, extras=true)



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  4. SINGLE POINT, seeded (from 'sol') (the same cell one time step later)          ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

q    = Point(P = p.P * 1.002, T = p.T + 2, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = p.solid, melt = p.melt)
next = solve_point(q, src, s, CPUDevice(), sol)
println("seeded: $(next.result.status), log10 fO2 = $(round(next.result.logfO2; digits = 3)), ",
        "$(next.result.iters) outer iterations")



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  4b. SINGLE POINT at an imposed fO2 (buffered or sensor-measured experiments)      ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

fmq = r.logfO2 - dFMQ
fx  = solve_at_fO2(p, src, s, fmq - 1)
println("at FMQ-1: $(fx.result.status), implied Oex = $(round(fx.Oex; sigdigits = 3)) (budget given: $(p.Oex))")
report(fx)


# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  5. SINGLE POINT, live MAGEMin                                                     ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

if RUN_LIVE
    lsol = solve_point(p, live, s)
    println("live: $(lsol.result.status), log10 fO2 = $(round(lsol.result.logfO2; digits = 3))")
end



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  6. BULK SOLVES on CPU threads                                                     ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# --- A batch of cells (here: cells along a P-T path, solids along the harzburgite-basalt line)
n   = 49152 # 512 x 96
pts = [Point(P = 5.0 + 20i / n, T = 1500.0 + 300i / n, phi = isodd(i) ? 0.0 : 0.02, Oex = 2e-4 * cos(i),
             C = 1e-4, H = 5e-3, solid = table_solid(0.3 * (i % 10) / 10), melt = Composition(BASALT)) for i in 1:n]

# --- Cold: one Result per point
#     ntasks: parallel tasks (default Threads.nthreads()); chunk: points per hand-out (0: automatic)
res = solve_points(pts, src, s; ntasks = Threads.nthreads(), chunk = 0)
println("bulk cold on $(Threads.nthreads()) thread(s): $(count(x -> x.status == CONVERGED, res)) / $n converged")

# --- One cell of the batch. Its Result gives the lean report (inputs from its point, no re-solve). Re-solving that
#     point alone gives the full one, equal to res[i] for a cold batch.
i = 2
report(pts[i], res[i], s)

# --- Time stepping: one PointState per cell, kept between calls. Each call seeds every cell from its state.
state = fill(PointState{Float64}(s), n)   # unsolved: the first call is cold
out   = solve_points(pts, src, s; state)  # step 1
moved = [Point(P = x.P * 1.002, T = x.T + 2, phi = x.phi, Oex = x.Oex, C = x.C, H = x.H, solid = x.solid,
               melt = x.melt) for x in pts]
t = @elapsed solve_points!(out, moved, src, s; state)  # step 2, seeded
println("bulk seeded: $(count(x -> x.status == CONVERGED, out)) / $n converged, $(round(1e6t / n; digits = 1)) µs/point")

# --- ΔIW of a step, only when needed (e.g. output steps): one batch call after the solve, threaded like it
#     (delta_IW!(iw, moved, out) reuses a buffer; delta_IW(P, T, logfO2) for a single value)
iw = delta_IW(moved, out; ntasks = Threads.nthreads())
println("ΔIW of cell $i: $(round(iw[i].dIW; digits = 2))")

# --- Live sources solve one point at a time (MAGEMin threads inside each point) and warn: use tables for bulk
RUN_LIVE && solve_points(pts[1:4], live, s)



# ╔════════════════════════════════════════════════════════════════════════════════════╗
# ║  7. BULK SOLVES on the GPU (TableSource only)                                           ║
# ╚════════════════════════════════════════════════════════════════════════════════════╝

# --- Loading the backend package loads EMBLEM's GPU extension (a separate statement: the next one sees it)
if RUN_GPU
    using CUDA                                               # or: using CUDA / using AMDGPU / using Metal
end

# --- GPUDevice(backend; devices, precision)
#       backend:    MetalBackend(), CUDABackend(), ROCBackend()
#       precision:  kernel float type: Float32 (default); Float64 where the backend has it (not Metal)
#       devices:    device ids of the backend (default: all), one driver task per device (multi-GPU)

if RUN_GPU
    gpu  = GPUDevice(CUDABackend())                          # first call compiles the kernel (~20-30 s on Metal)
    gres = solve_points(pts, src, s, gpu; batch = 2^16, ntasks = Threads.nthreads())
    println("GPU bulk cold: $(count(x -> x.status == CONVERGED, gres)) / $n converged")

    gstate = fill(PointState{Float64}(s), n)                  # time stepping, as on the CPU
    gout   = solve_points(pts, src, s, gpu; state = gstate)   # step 1
    t = @elapsed solve_points!(gout, moved, src, s, gpu; state = gstate)   # step 2, seeded
    println("GPU bulk seeded: $(count(x -> x.status == CONVERGED, gout)) / $n converged, ",
            "$(round(1e6t / n; digits = 1)) µs/point")
end
