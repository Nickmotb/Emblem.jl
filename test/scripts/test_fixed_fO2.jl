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
        n = 0
        for p in pts
            sol = solve_point(p, src, s)
            sol.result.status == CONVERGED || continue
            n += 1
            fx = solve_at_fO2(p, src, s, sol.result.logfO2)
            @test fx.result.status == CONVERGED && fx.result.iters == 0
            @test fx.result.logfO2 == sol.result.logfO2
            # Same budget up to the R pass solve_point may skip (R_skip): a relative change of the water capacity only
            @test abs(fx.Oex - p.Oex) <= 1e-2 * (abs(p.Oex) + p.C + p.H)
            @test fx.result.O_solid ≈ sol.result.O_solid rtol = 1e-2 atol = 1e-12
        end
        @test n >= 16
    end

    @testset "Imposed fO2 -> budget -> solve_point" begin
        for p in pts[1:8], df in (-3.0, 0.0, 2.0)
            f  = solve_point(p, src, s).result.logfO2
            isfinite(f) || continue
            fx = solve_at_fO2(p, src, s, f + df)
            fx.result.status == CONVERGED || continue
            @test Osum(fx.result) ≈ fx.Oex rtol = 1e-10 atol = 1e-15          # the O hosts hold exactly Oex
            @test fx.point.Oex == fx.Oex && fx.point.P == p.P && fx.point.solid.w ≈ p.solid.w  # Point renormalises
            # solve_point may stop an R pass short (water capacity change < R_skip), solve_at_fO2 never: ~1e-3 apart
            back = solve_point(fx.point, src, s)
            back.result.status == CONVERGED && @test back.result.logfO2 ≈ f + df atol = 5e-3
        end
    end

    # Seeded (solve_point with a previous state and a fixed fO2): curves at the previous R, warm inner start. Same
    # state as cold up to the R step (R_tol) the seeded path may keep; a failed previous solve falls back to cold
    @testset "Seeded imposed fO2" begin
        n = 0
        for p in pts[1:12], df in (0.0, 0.3)
            sol = solve_point(p, src, s)
            sol.result.status == CONVERGED || continue
            f    = sol.result.logfO2 + df
            prev = PointState(solve_at_fO2(p, src, s, sol.result.logfO2))
            cold = solve_at_fO2(p, src, s, f)
            warm = solve_point(p, src, s, CPUDevice(), prev; fix = Fix(fO2 = f))
            cold.result.status == CONVERGED || continue
            n += 1
            @test warm.result.status == CONVERGED && warm.result.logfO2 == f
            @test warm.Oex ≈ cold.Oex rtol = 1e-2 atol = 1e-3 * (abs(p.Oex) + p.C + p.H)
            @test warm.result.H_solid ≈ cold.result.H_solid rtol = 1e-2 atol = 1e-12
            blank = PointState{Float64}(s)                                # NOT_SOLVED: cold path
            @test isequal(solve_point(p, src, s, CPUDevice(), blank; fix = Fix(fO2 = f)).result, cold.result)
        end
        @test n >= 8
    end
end
