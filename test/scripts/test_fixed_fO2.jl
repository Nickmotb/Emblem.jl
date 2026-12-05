# solve_at_fO2: the state at an imposed fO2 (buffered experiments). Its implied Oex is the budget at which
# solve_point finds the same state (round trip both ways); the O hosts sum to it; outputs and report work on it.
using Emblem: solve_at_fO2, solve_point, outputs, report, Settings, TableSource, CONVERGED, select_outputs, Fix,
              PointState, CPUDevice
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Solve at a given fO2" begin
    src = TableSource(synthetic_set(mktempdir()))
    pts, _ = synthetic_points(24)
    s   = Settings(extras = select_outputs(:dFMQ, :aH2O))
    Osum(r) = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2

    @testset "Round trip from solve_point" begin
        n = 0; bst, bf, bO, bOs = (Int[] for _ in 1:4)                        # failing points
        for (j, p) in enumerate(pts)
            sol = solve_point(p, src, s)
            sol.result.status == CONVERGED || continue
            n += 1
            fx = solve_at_fO2(p, src, s, sol.result.logfO2)
            fx.result.status == CONVERGED && fx.result.iters == 0 || push!(bst, j)
            fx.result.logfO2 == sol.result.logfO2 || push!(bf, j)
            # Same budget up to the R pass solve_point may skip (R_skip): a relative change of the water capacity only
            abs(fx.Oex - p.Oex) <= 1e-2 * (abs(p.Oex) + p.C + p.H) || push!(bO, j)
            isapprox(fx.result.O_solid, sol.result.O_solid; rtol = 1e-2, atol = 1e-12) || push!(bOs, j)
        end
        @test bst == Int[]; @test bf == Int[]; @test bO == Int[]; @test bOs == Int[]
        @test n >= 16
    end

    @testset "Imposed fO2 -> budget -> solve_point" begin
        bO, bp, bb = (Tuple{Int,Float64}[] for _ in 1:3)                     # failing (point, df)
        for (j, p) in enumerate(pts[1:8]), df in (-3.0, 0.0, 2.0)
            f  = solve_point(p, src, s).result.logfO2
            isfinite(f) || continue
            fx = solve_at_fO2(p, src, s, f + df)
            fx.result.status == CONVERGED || continue
            isapprox(Osum(fx.result), fx.Oex; rtol = 1e-10, atol = 1e-15) || push!(bO, (j, df))
            fx.point.Oex == fx.Oex && fx.point.P == p.P && fx.point.solid.w ≈ p.solid.w || push!(bp, (j, df))
            # solve_point may stop an R pass short (water capacity change < R_skip), solve_at_fO2 never: ~1e-3 apart
            back = solve_point(fx.point, src, s)
            back.result.status == CONVERGED && (isapprox(back.result.logfO2, f + df; atol = 5e-3) || push!(bb, (j, df)))
        end
        @test bO == Tuple{Int,Float64}[]                                      # the O hosts hold exactly Oex
        @test bp == Tuple{Int,Float64}[]                                      # Point renormalises
        @test bb == Tuple{Int,Float64}[]
    end

    # Seeded (solve_point with a previous state and a fixed fO2): curves at the previous R, warm inner start. Same
    # state as cold up to the R step (R_tol) the seeded path may keep; a failed previous solve falls back to cold
    @testset "Seeded imposed fO2" begin
        n = 0; bst, bO, bH, bbl = (Tuple{Int,Float64}[] for _ in 1:4)         # failing (point, df)
        for (j, p) in enumerate(pts[1:12]), df in (0.0, 0.3)
            sol = solve_point(p, src, s)
            sol.result.status == CONVERGED || continue
            f    = sol.result.logfO2 + df
            prev = PointState(solve_at_fO2(p, src, s, sol.result.logfO2))
            cold = solve_at_fO2(p, src, s, f)
            warm = solve_point(p, src, s, CPUDevice(), prev; fix = Fix(fO2 = f))
            cold.result.status == CONVERGED || continue
            n += 1
            warm.result.status == CONVERGED && warm.result.logfO2 == f || push!(bst, (j, df))
            isapprox(warm.Oex, cold.Oex; rtol = 1e-2, atol = 1e-3 * (abs(p.Oex) + p.C + p.H)) || push!(bO, (j, df))
            isapprox(warm.result.H_solid, cold.result.H_solid; rtol = 1e-2, atol = 1e-12) || push!(bH, (j, df))
            blank = PointState{Float64}(s)                                # NOT_SOLVED: cold path
            isequal(solve_point(p, src, s, CPUDevice(), blank; fix = Fix(fO2 = f)).result, cold.result) ||
                push!(bbl, (j, df))
        end
        @test bst == Tuple{Int,Float64}[]; @test bO == Tuple{Int,Float64}[]; @test bH == Tuple{Int,Float64}[]
        @test bbl == Tuple{Int,Float64}[]                                     # blank state = cold
        @test n >= 8
    end
end
