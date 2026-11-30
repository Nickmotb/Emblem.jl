# Open-system constraints (Fix): imposed fO2, a_C, fH2, fluid amount. A closed solution's own intensives give back
# its state (the opened budget equal to the input); saturated a_C, sub-saturated a_C, fluid suppressed, fO2 from
# fluid saturation (double capsules), pure C-O-H mode; validation; bulk.
using Emblem: Fix, solve_point, solve_points, outputs, report, Settings, TableSource, Point, Composition, CONVERGED,
              CLOSURE_FAILED, C_UNDERSATURATED, HARZBURGITE, BASALT, PointState
using ForwardDiff
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Open-system constraints (Fix)" begin
    src = TableSource(synthetic_set(mktempdir()))
    pts, _ = synthetic_points(24)
    s   = Settings()
    sols = [solve_point(p, src, s) for p in pts]
    ok   = [i for i in eachindex(pts) if sols[i].result.status == CONVERGED]
    @test length(ok) >= 16

    @testset "Fix() is the closed system" begin
        for i in ok[1:6]
            o = solve_point(pts[i], src, s; fix = Fix())
            @test isequal(o.result, sols[i].result)
        end
    end

    @testset "A closed solution's intensives give back its state" begin
        nC = nH = nN = nS = 0
        for i in ok
            p, sol = pts[i], sols[i]; r, inn, f = sol.result, sol.inner, sol.result.logfO2
            if p.C > 0 && isfinite(inn.x)                                     # a_C: C opened, budget given back
                o = solve_point(p, src, s; fix = Fix(aC = exp(inn.x)))
                @test o.result.status == CONVERGED
                @test o.result.logfO2 ≈ f atol = 1e-3
                @test abs(outputs(o).C_exchange) <= 1e-2 * p.C
                nC += 1
            end
            if p.H > 0 && isfinite(inn.y) && p.P <= s.fluid_Pmax              # fO2 + fH2: O and H opened
                o = solve_point(p, src, s; fix = Fix(fO2 = f, fH2 = exp(inn.y)))
                @test o.result.status == CONVERGED
                @test o.Oex ≈ p.Oex rtol = 1e-2 atol = 1e-8
                @test abs(outputs(o).H_exchange) <= 2e-2 * p.H
                nH += 1
            end
            if inn.n > 0                                                      # n with H opened
                o = solve_point(p, src, s; fix = Fix(n = inn.n, open = :H))
                @test o.result.status == CONVERGED
                @test o.result.logfO2 ≈ f atol = 1e-6
                @test o.inner.n ≈ inn.n rtol = 1e-10
                nN += 1
                if p.C > 0 && p.P <= s.fluid_Pmax                             # fO2 from S = 1: Oex given back
                    # (with the silicate carbonate cap ln S need not be monotone in fO2: another root is valid too)
                    o = solve_point(p, src, s; fix = Fix(aC = exp(inn.x), fH2 = exp(inn.y), n = inn.n, open = :O))
                    @test o.result.status == CONVERGED
                    @test outputs(o).S_fluid ≈ 1 atol = 1e-8
                    if abs(o.result.logfO2 - f) <= 1e-6
                        # up to the R pass solve_point may skip (R_skip): solid water only, as in test_fixed_fO2
                        @test abs(o.point.Oex - p.Oex) <= 1e-2 * (abs(p.Oex) + p.C + p.H)
                        nS += 1
                    end
                end
            end
        end
        @test nC >= 8 && nH >= 8 && nN >= 4 && nS >= 2
    end

    @testset "Saturated and sub-saturated a_C" begin
        for i in ok[1:12]
            p = pts[i]; p.C > 0 || continue
            o = solve_point(p, src, s; fix = Fix(aC = :saturated))
            @test o.result.status in (CONVERGED, C_UNDERSATURATED)
            if o.result.status == CONVERGED                                   # graphite/carbonate hold the rest
                @test o.result.C_graphite + o.result.C_carbonate >= 0
                @test abs(outputs(o).C_exchange) <= 1e-6 * p.C
            end
            # Well below the cap: no solid carbon, the rest of p.C goes out
            sub = solve_point(p, src, s; fix = Fix(aC = 1e-6 * exp(min(0.0, sols[i].inner.x))))
            sub.result.status == CONVERGED || continue
            @test abs(sub.result.C_graphite + sub.result.C_carbonate) <= 1e-8 * p.C
            @test outputs(sub).C_exchange ≈ p.C - sub.result.C_melt - sub.result.C_fluid rtol = 1e-10
        end
        # No carbon given at saturation: melt and fluid carbon cannot be paid for
        p = pts[ok[1]]
        q = Point(P = p.P, T = p.T, phi = 0.1, Oex = p.Oex, C = 0.0, H = p.H, solid = p.solid, melt = p.melt)
        @test solve_point(q, src, s; fix = Fix(aC = :saturated)).result.status == C_UNDERSATURATED
    end

    @testset "Fluid suppressed" begin
        nconv = 0
        for i in ok[1:8]
            o = solve_point(pts[i], src, s; fix = Fix(n = :none))
            # Hydrogen beyond what solid and melt hold at a_H2O = 1 cannot close without a fluid
            @test o.result.status in (CONVERGED, CLOSURE_FAILED)
            @test o.result.C_fluid == 0 && o.result.H_fluid == 0
            o.result.status == CONVERGED || continue
            nconv += 1
            @test o.inner.n == 0 && isfinite(outputs(o).S_fluid)
            sols[i].inner.n == 0 && @test o.result.logfO2 ≈ sols[i].result.logfO2 atol = 1e-8   # no fluid anyway
        end
        @test nconv >= 4
    end

    @testset "Double capsule: graphite + fH2, fO2 from fluid saturation (pure C-O-H)" begin
        q  = Point(P = 1.0, T = 1073.15, phi = 0.0, Oex = 0.0, C = 0.2, H = 0.2, solid = Composition(HARZBURGITE),
                   melt = Composition(BASALT))
        sc = Settings(carbonate = false)
        fx(fH2) = Fix(aC = :saturated, fH2 = fH2, n = 1e-3, open = :O)
        o  = solve_point(q, src, sc; fix = fx(8.4))
        out = outputs(o)
        @test o.result.status == CONVERGED
        @test out.S_fluid ≈ 1 atol = 1e-8
        @test out.fH2 ≈ 8.4 rtol = 1e-10
        @test out.graphite && !out.carbonate
        @test o.point.Oex ≈ sum(getfield(o.result, k) for k in (:O_solid, :O_melt, :O_meltCO2, :O_carbonate, :O_fluid,
                                                                  :O_meltH2)) rtol = 1e-10
        # Lower fH2 at graphite saturation: more oxidised fluid
        @test solve_point(q, src, sc; fix = fx(2.0)).result.logfO2 > o.result.logfO2
        # d log fO2 / d ln fH2: ForwardDiff through the S = 1 root vs a central difference (curves held: the
        # solid-curve chain is not Dual-generic yet, plan step 25)
        pcq = Emblem.point_constants(q.P * Emblem.GPA_TO_BAR, q.T)
        g(l) = Emblem.solve_fO2(q, pcq, sc, Emblem.point_terms(q, pcq, sc, o.curves.fe, o.curves.water, fx(exp(l)))).result.logfO2
        l0 = log(8.4); h = 1e-4
        @test ForwardDiff.derivative(g, l0) ≈ (g(l0 + h) - g(l0 - h)) / 2h rtol = 1e-4
        # Same fluid with the silicate carbonate cap: above EMOG the carbon turns to carbonate, a_C < 1
        oc = solve_point(q, src, s; fix = Fix(fO2 = o.result.logfO2, aC = :saturated))
        @test oc.result.status in (CONVERGED, C_UNDERSATURATED)
        @test outputs(oc).aC_capped == false
        report(devnull, o)
    end

    @testset "Validation" begin
        @test_throws ArgumentError Fix(n = 1e-3)                           # a fixed amount needs an opened budget
        @test_throws ArgumentError Fix(open = :H)                          # open without a fixed amount
        @test_throws ArgumentError Fix(fO2 = -8.0, n = 1e-3, open = :O)    # nothing left for S = 1
        @test_throws ArgumentError Fix(aC = 0.5, n = 1e-3, open = :C)
        @test_throws ArgumentError Fix(fH2 = 1.0, n = 1e-3, open = :H)
        @test_throws ArgumentError Fix(aC = :graphite)
        @test_throws ArgumentError Fix(aC = -1.0)
        @test_throws ArgumentError Fix(fH2 = 0.0)
        @test_throws ArgumentError Fix(n = :zero)
        @test_throws ArgumentError Fix(n = 1e-3, open = :X)
        deep = Point(P = 60.0, T = 2500.0, phi = 0.0, Oex = 1e-4, C = 1e-4, H = 1e-3, solid = pts[1].solid,
                     melt = pts[1].melt)
        @test_throws ArgumentError solve_point(deep, src, s; fix = Fix(fH2 = 10.0))
        @test_throws ArgumentError Emblem.solve_at_fO2(pts[1], src, s, -8.0; fix = Fix(fO2 = -7.0))
        @test sprint(show, Fix(aC = :saturated, fH2 = 8.4, n = 1e-3, open = :O)) ==
              "Fix(aC = :saturated, fH2 = 8.4, n = 0.001, open = :O)"
    end

    @testset "Bulk: one Fix or one per point" begin
        P  = pts[ok[1:6]]
        fx = [Fix(fO2 = sols[i].result.logfO2) for i in ok[1:6]]
        rb = solve_points(P, src, s; fix = fx, ntasks = 2)
        @test all(k -> isequal(rb[k], solve_point(P[k], src, s; fix = fx[k]).result), eachindex(P))
        r1 = solve_points(P, src, s; fix = Fix(n = :none), ntasks = 2, state = [PointState{Float64}(s) for _ in P])
        @test all(r -> r.C_fluid == 0 && r.H_fluid == 0, r1)
        @test_throws DimensionMismatch solve_points(P, src, s; fix = fx[1:2])
        @test_throws ArgumentError solve_points(P, src, s; fix = [isodd(k) ? Fix() : Fix(n = :none) for k in eachindex(P)])
        @test_throws ArgumentError solve_points(P, src, s, Emblem.GPUDevice(); fix = Fix(n = :none))
    end
end
