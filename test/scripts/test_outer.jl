using ForwardDiff
using EMBLEM: solve_fO2, _solve_fO2, oxygen_demand, oxygen_partition, oxygen, Result, CONVERGED, BRACKET_FAILED,
              point_terms, point_constants, InnerTrial, solve_inner, Settings, SolidFeCurve, SolidWaterCurve,
              Composition, Point, SVector

@testset "Outer solver" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    fe     = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc     = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])   # synthetic [wt%]
    s      = Settings()
    pt(; P = 3.0, T = 1600.0, phi = 0.05, Oex = 0.0, C = 1e-3, H = 2e-2) =
        Point(P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = harz, melt = basalt)

    function setup(p)
        pc = point_constants(1e4 * p.P, p.T)
        return pc, point_terms(p, pc, s, fe, wc)
    end

    # Planted root: the demand of the inner solution at f* becomes the budget
    function plant(; f_rel, kw...)
        p0 = pt(; kw...)
        pc, tm = setup(p0)
        f  = pc.logfO2_EMOG + f_rel
        tr = InnerTrial(p0, pc, s, tm, f)
        r  = solve_inner(tr, tm, s)
        p  = pt(; Oex = oxygen_demand(tr, tm, r), kw...)
        return p, pc, tm, f, r
    end

    @testset "Planted roots" begin
        nfluid = nnone = 0
        for P in (1.0, 3.0, 8.0), T in (1300.0, 1700.0), phi in (0.0, 0.05), (C, H) in ((1e-3, 2e-2), (5e-3, 1e-3)),
            df in (-4.0, 0.0, 2.0)
            p, pc, tm, f, r0 = plant(; P = P, T = T, phi = phi, C = C, H = H, f_rel = df)
            o = solve_fO2(p, pc, s, tm)
            r0.n > 0 ? (nfluid += 1) : (nnone += 1)
            @test o.result.status == CONVERGED
            @test isapprox(o.result.logfO2, f; atol = 1e-6)
            @test isapprox(o.inner.n, r0.n; rtol = 1e-5, atol = 1e-12)
            O = o.result
            @test isapprox(O.O_solid + O.O_melt + O.O_meltCO2 + O.O_carbonate + O.O_fluid + O.O_meltH2, p.Oex;
                           rtol = 1e-7)
        end
        @test nfluid >= 20 && nnone >= 20
    end

    @testset "Newton and Illinois agree; warm and cold agree" begin
        itN = itI = inW = inC = 0
        for P in (1.0, 8.0), (C, H) in ((1e-3, 2e-2), (5e-3, 1e-3)), df in (-4.0, -1.0, 1.0)
            p, pc, tm, f, _ = plant(; P = P, C = C, H = H, f_rel = df)
            oN = _solve_fO2(p, pc, s, tm, true, true)
            oI = _solve_fO2(p, pc, s, tm, false, true)
            oC = _solve_fO2(p, pc, s, tm, true, false)
            @test isapprox(oN.result.logfO2, oI.result.logfO2; atol = 1e-6)
            @test isapprox(oN.result.logfO2, oC.result.logfO2; atol = 1e-6)
            itN += oN.result.iters; itI += oI.result.iters
            inW += oN.inner_iters;  inC += oC.inner_iters
        end
        @test itN < itI
        @test inW < inC
    end

    @testset "Limit cases" begin
        # Iron only; root on a solid-curve node (f = -8)
        p0 = pt(C = 0.0, H = 0.0)
        pc, tm = setup(p0)
        D  = oxygen(tm.iron_solid, -8.0) + oxygen(tm.iron_melt, -8.0)
        o  = solve_fO2(pt(C = 0.0, H = 0.0, Oex = D), pc, s, tm)
        @test o.result.status == CONVERGED && isapprox(o.result.logfO2, -8.0; atol = 1e-6)
        @test o.result.O_fluid == 0 && o.inner.n == 0
        # Beyond every capacity, and below the all-metal floor: no root
        for Oex in (0.5, -0.5)
            p = pt(Oex = Oex)
            pc, tm = setup(p)
            @test solve_fO2(p, pc, s, tm).result.status == BRACKET_FAILED
        end
    end

    @testset "Derivatives of the root" begin
        p, pc, tm, f, _ = plant(; f_rel = -1.0)
        fO(Oex, C) = begin
            q = pt(Oex = Oex, C = C)
            solve_fO2(q, pc, s, point_terms(q, pc, s, fe, wc)).result.logfO2
        end
        ad = ForwardDiff.derivative(o -> fO(o, p.C), p.Oex)
        h  = 1e-6 * p.Oex
        @test isapprox(ad, (fO(p.Oex + h, p.C) - fO(p.Oex - h, p.C)) / 2h; rtol = 1e-6)
        ad = ForwardDiff.derivative(c -> fO(p.Oex, c), p.C)
        h  = 1e-6 * p.C
        @test isapprox(ad, (fO(p.Oex, p.C + h) - fO(p.Oex, p.C - h)) / 2h; rtol = 1e-6)
    end

    @testset "Precision and allocations" begin
        p, pc, tm, f, _ = plant(; f_rel = -1.0)
        F   = Float32
        p32 = Point(P = F(3), T = F(1600), phi = F(0.05), Oex = F(p.Oex), C = F(1e-3), H = F(2e-2),
                    solid = Composition(SVector{7,F}(harz.w)), melt = Composition(SVector{7,F}(basalt.w)))
        s32 = Settings{F}()
        pc32 = point_constants(F(3e4), F(1600))
        tm32 = point_terms(p32, pc32, s32, SolidFeCurve{F,Vector{F}}(F.(fe.w), F.(fe.f), F.(fe.metal), F(fe.w_floor)),
                           SolidWaterCurve{F,Vector{F}}(F.(wc.la), F.(wc.lC)))
        o32 = solve_fO2(p32, pc32, s32, tm32)
        @test o32.result isa Result{Float32} && o32.result.status == CONVERGED
        @test isapprox(o32.result.logfO2, f; atol = 1e-2)
        alloc(p, pc, tm) = @allocated solve_fO2(p, pc, s, tm)
        alloc(p, pc, tm)
        @test alloc(p, pc, tm) == 0
        @static if RUN_JET
            JET.@test_opt solve_fO2(p, pc, s, tm)
        end
    end

end
