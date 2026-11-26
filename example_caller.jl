# Local caller (gitignored): how to call EMBLEM. Run with `julia -t auto example_caller.jl` (threads for bulk solves).
#   1. Inputs: a point            4. Single point, seeded (next time step)
#   2. Solid curves: the source   5. Single point, live MAGEMin (RUN_LIVE)
#   3. Single point, tabled       6. Bulk solves on CPU threads, cold and seeded
# ====================================================================================

push!(LOAD_PATH, @__DIR__)
using EMBLEM
using EMBLEM: HARZBURGITE, BASALT, table_solid, select_outputs, list_tables

const RUN_LIVE = false          # live MAGEMin calls: needs MAGEMin_C installed, ~0.1-0.3 s per point


# 1. Inputs: a point
# ====================================================================================

# --- Budgets as mass fractions of the point (H as H2O-equivalent); oxides in OX order
#     (SiO2 MgO FeO CaO Al2O3 Na2O Cr2O3, normalised on construction)
p = Point(P     = 21.0,                        # pressure [GPa]
          T     = 1600.0,                      # temperature [K]
          phi   = 0.05,                        # melt mass fraction [-]
          Oex   = 1e-4,                        # excess oxygen [-], may be < 0
          C     = 1e-4,                        # carbon [-]
          H     = 1e-2,                        # hydrogen as H2O [-]
          solid = Composition(HARZBURGITE),    # or table_solid(x): harzburgite-basalt mix, x = basalt fraction
          melt  = Composition(BASALT))


# 2. Solid curves: the source
# ====================================================================================

# --- Tabled MAGEMin records (interpolated; fast, thread-safe). Generate a set once first:
#       generate_tables(res = :default)            # :coarse | :default | :fine, asks before running
#     Curve settings are those the set was generated with.
list_tables()                                      # sets in gen/: axes, completeness, size
src = TableSource(:default)

# --- Live MAGEMin records at each point (slow; any CurveSettings, e.g. DHMS off or one R pass as TOex)
live = LiveSource(CurveSettings(dhms = true, R_consistent = true))


# 3. Single point, tabled
# ====================================================================================

# --- Settings: solver knobs (defaults shown in src/types.jl) and extra Outputs fields carried in Result.extras
s = Settings(extras = select_outputs(:dFMQ, :FeR_solid, :aH2O))

# --- Solve (CPUDevice: full profile; GPUDevice: lean profile, as inside a kernel, hard points DEFERRED)
sol = solve_point(p, src, s, CPUDevice())
r   = sol.result
r.status == CONVERGED || @warn "not converged: $(r.status)"   # also OVER_/UNDER_BUDGET, BRACKET_FAILED, ...
dFMQ, FeR, aH2O = r.extras                                     # Settings.extras order

# --- Full report (CPU, post hoc): buffers, Fe redox, shares, fluid, water, regimes, flags
display(outputs(p, sol, s))


# 4. Single point, seeded (the same cell one time step later)
# ====================================================================================

q    = Point(P = 21.1, T = 1605.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 1e-2,
             solid = Composition(HARZBURGITE), melt = Composition(BASALT))
next = solve_point(q, src, s, CPUDevice(), sol)
println("seeded: $(next.result.status), log10 fO2 = $(round(next.result.logfO2; digits = 3)), ",
        "$(next.result.iters) outer iterations")


# 5. Single point, live MAGEMin
# ====================================================================================

if RUN_LIVE
    lsol = solve_point(p, live, s)
    println("live: $(lsol.result.status), log10 fO2 = $(round(lsol.result.logfO2; digits = 3))")
end


# 6. Bulk solves on CPU threads
# ====================================================================================

# --- A batch of cells (here: random cells along a P-T path, solids along the harzburgite-basalt line)
n   = 10_000
pts = [Point(P = 5.0 + 20i / n, T = 1500.0 + 300i / n, phi = isodd(i) ? 0.0 : 0.02, Oex = 2e-4 * cos(i),
             C = 1e-4, H = 5e-3, solid = table_solid(0.3 * (i % 10) / 10), melt = Composition(BASALT)) for i in 1:n]

# --- Cold: one Result per point
#     ntasks: parallel tasks (default Threads.nthreads()); chunk: points per hand-out (0: automatic)
res = solve_points(pts, src, s; ntasks = Threads.nthreads(), chunk = 0)
println("bulk cold on $(Threads.nthreads()) thread(s): $(count(x -> x.status == CONVERGED, res)) / $n converged")

# --- Time stepping: one PointState per cell, kept between calls. Each call seeds every cell from its state
#     (cold where the last solve failed) and overwrites it. In-place results: solve_points!(out, pts, src, s; state)
state = fill(PointState{Float64}(s), n)                       # unsolved: the first call is cold
out   = solve_points(pts, src, s; state)                      # step 1
moved = [Point(P = x.P * 1.002, T = x.T + 2, phi = x.phi, Oex = x.Oex, C = x.C, H = x.H, solid = x.solid,
               melt = x.melt) for x in pts]
t = @elapsed solve_points!(out, moved, src, s; state)          # step 2, seeded
println("bulk seeded: $(count(x -> x.status == CONVERGED, out)) / $n converged, $(round(1e6t / n; digits = 1)) µs/point")

# --- Live sources solve one point at a time (MAGEMin threads inside each point) and warn: use tables for bulk
RUN_LIVE && solve_points(pts[1:4], live, s)
