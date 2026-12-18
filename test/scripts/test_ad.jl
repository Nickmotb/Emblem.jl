# ForwardDiff through the table-mode point solve (plan step 25): directional derivatives at the default settings
# against central differences of tight-tolerance Float64 solves, at every entry point. One shared tag and one partial,
# so each entry point compiles once. Local only (dual compilation ~1 min per entry point). gen/default if present
# (DHMS, exotic slices), else the synthetic set.
using Emblem, Test, ForwardDiff
using Emblem: Fix, PointState, GEN_DIR, outputs, delta_IW, water_capacity, exotic_names, solve_points
@isdefined(synthetic_set) || include("synthetic_set.jl")

const FDf = ForwardDiff
struct _ADTag end
const _TG = FDf.Tag{_ADTag,Float64}

# --- d/dt f(x + t v) at t = 0 (duals of the shared tag)
_ddir(f, x, v) = FDf.partials.(f(FDf.Dual{_TG}.(x, v)), 1)

# --- Central differences along v at two steps; components where they disagree (kinks, solver noise) are skipped;
#     returns the number of components off by more than tol (relative)
function _dir_bad(f, x, v, d; tol = 2e-3)
    y  = f(x)
    d1 = (f(x + 1e-6v) - f(x - 1e-6v)) / 2e-6
    d2 = (f(x + 1e-5v) - f(x - 1e-5v)) / 2e-5
    sc = abs.(d1) .+ 1e-6 .* (abs.(y) .+ 1e-12)
    ok = abs.(d1 .- d2) .<= 1e-3 .* sc
    return count(ok .& (abs.(d .- d1) .> tol .* sc))
end

@testset "AD (ForwardDiff)" begin
    real = isdir(joinpath(GEN_DIR, "default"))
    src  = real ? TableSource(:default) : TableSource(synthetic_set(mktempdir()))
    sA   = Settings()
    sF   = Settings(tol = 1e-14, tol_floor = 1e-18, f_tol = 1e-14, inner_tol = 1e-14, phi_tol = 1e-14, maxiter = 300,
                    inner_maxiter = 200)
    mk(v) = Point(P = v[1], T = v[2], phi = v[3], Oex = v[4], C = v[5], H = v[6], solid = table_solid(v[7], src),
                  melt = table_solid(v[8], src))
    out(sol) = (r = sol.result; [r.logfO2, r.Csat_solid, r.Csat_melt, r.H_solid, r.O_solid])
    # Off the laws' calibration-box edges (e.g. opx, stishovite clamp T at 1500 K) and corners (the carbonated solidus at
    # 3 GPa): AD gives the one-sided slope there, central differences the mean of both sides
    xs = [[3.1, 1550.0, 0.05, 1e-4, 1e-4, 5e-3, 0.2, 0.9], [15.0, 1900.0, 0.02, -2e-4, 3e-4, 2e-3, 0.6, 0.8],
          [60.0, 2600.0, 0.01, 5e-4, 1e-4, 1e-3, 0.4, 0.9]]
    dirs(x) = [x .* [1, 0, 0, 0, 0, 0, 0, 0], x .* [0, 1e-3, 0, 0, 0, 0, 0, 0], x .* [0, 0, 1, 1, 1, 1, 0, 0],
               [0, 0, 0, 0, 0, 0, 0.1, 0.05], x .* [0.5, 2e-4, -0.3, 0.7, -0.2, 0.4, 0.1, -0.05]]
    check(fA, fF, x, v) = _dir_bad(fF, x, v, _ddir(fA, x, v))

    @testset "solve_point, seeded (Float64 seed), solve_at_fO2, Fix" begin
        mv(z) = z .* [1.002, 1, 1, 1, 1, 1, 1, 1] .+ [0, 2, 0, 0, 0, 0, 0, 0]
        for x in xs, v in dirs(x)
            @test check(z -> out(solve_point(mk(z), src, sA)), z -> out(solve_point(mk(z), src, sF)), x, v) == 0
        end
        for x in xs
            sd = solve_point(mk(x), src, sA)
            v  = dirs(x)[end]
            @test check(z -> out(solve_point(mk(mv(z)), src, sA, CPUDevice(), sd)),
                        z -> out(solve_point(mk(mv(z)), src, sF, CPUDevice(), sd)), x, v) == 0
            xf, vf = vcat(x, -7.0), vcat(v, 0.3)                           # + the imposed log10 fO2
            @test check(z -> out(solve_at_fO2(mk(z[1:8]), src, sA, z[9])), z -> out(solve_at_fO2(mk(z[1:8]), src, sF, z[9])),
                        xf, vf) == 0
            x[1] < 25 || continue                                          # fH2 / fluid only below fluid_Pmax
            xc, vc = vcat(x, 0.4), vcat(v, 0.1)                            # + the imposed a_C
            @test check(z -> out(solve_point(mk(z[1:8]), src, sA; fix = Fix(aC = z[9]))),
                        z -> out(solve_point(mk(z[1:8]), src, sF; fix = Fix(aC = z[9]))), xc, vc) == 0
        end
    end

    @testset "water_capacity, exotic fractions" begin
        wc(z) = collect(water_capacity(z[1], z[2], z[3], z[4], z[5], src))
        for z in ([3.0, 1550.0, 0.2, 0.9, 0.02], [15.0, 1900.0, 0.6, 0.5, -0.1], [60.0, 2600.0, 0.4, 0.8, 0.1])
            v = z .* [0.5, 1e-3, 0.3, -0.2, 0.5]
            @test _dir_bad(wc, z, v, _ddir(wc, z, v)) == 0
        end
        if real && !isempty(exotic_names(src))
            n  = Symbol(first(exotic_names(src)))
            ey(z, s) = out(solve_point(Point(P = z[1], T = z[2], phi = 0.05, Oex = 1e-4, C = 1e-4, H = 5e-3,
                                             solid = table_solid(z[3], NamedTuple{(n,)}((z[4],)), src),
                                             melt = table_solid(0.9, src)), src, s))
            z, v = [3.0, 1550.0, 0.3, 0.2], [0.5, 0.5, 0.05, 0.1]
            @test check(q -> ey(q, sA), q -> ey(q, sF), z, v) == 0
        end
    end

    @testset "bulk, states, outputs; live refuses duals" begin
        x0 = xs[1]; v = dirs(x0)[end]
        d  = _ddir(z -> [r.logfO2 for r in solve_points([mk(z), mk(z .* [1, 1, 1, 2, 1, 1, 1, 1])], src, sA; ntasks = 2)], x0, v)
        @test d[1] ≈ _ddir(z -> [solve_point(mk(z), src, sA).result.logfO2], x0, v)[1]
        o  = solve_point(mk(FDf.Dual{_TG}.(x0, v)), src, sA)
        @test PointState(o).result.logfO2 isa FDf.Dual                     # R stays Float64 unless a pass moved it
        @test outputs(o).dFMQ isa FDf.Dual && delta_IW(o.point, o.result).dIW isa FDf.Dual
        @test_throws ArgumentError solve_point(mk(FDf.Dual{_TG}.(x0, v)), LiveSource(), sA)
    end
end
