using ForwardDiff
using Emblem: Composition, Point, SVector
using Emblem: deng20_dV_integral, melt_iron_dV_integral, _deng_volume, DENG20_FE12_FIT, DENG20_FE25_FIT,
              DENG20_TO_J, DENG20_INTERP, DENG20_FE12, DENG20_FE25, ZHANG24, ZHANG24_FIT, DENG20_R12, DENG20_O12,
              MeltIronTerm, SolidIronTerm, SolidFeCurve, oxygen, logfO2, FeMg, HIRSCHMANN22, point_constants, Settings

@testset "Iron terms" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    pt(; P = 5.0, phi = 0.2) = Point(P = P, T = 1800.0, phi = phi, Oex = 0.0, C = 0.0, H = 0.0,
                                     solid = harz, melt = basalt)
    pc = point_constants(5.0e4, 1800.0)
    s  = Settings()

    @testset "Melt iron term" begin
        t = MeltIronTerm(pt(), pc, s)
        for f in (-12.0, -6.0, 0.0)
            @test isapprox(logfO2(t, oxygen(t, f)), f; atol = 1e-9)
        end
        @test isapprox(oxygen(t, 200.0), t.cap; rtol = 1e-12)
        @test oxygen(t, -200.0) < 1e-30 * t.cap
        @test oxygen(MeltIronTerm(pt(phi = 0.0), pc, s), -6.0) == 0
        # AD derivative vs the logistic: d/df = cap·a·ln10·ρ/(1+ρ)²
        f  = -7.0
        ρ  = exp10(HIRSCHMANN22.a * f - t.logK)
        @test isapprox(ForwardDiff.derivative(x -> oxygen(t, x), f), t.cap * HIRSCHMANN22.a * log(10) * ρ / (1 + ρ)^2; rtol = 1e-12)
    end

    @testset "Melt volume term (Zhang et al. 2024 fit 1)" begin
        @test Settings().melt_dV == ZHANG24
        # Only K0, K' differ from Deng 12.5 %
        for (z, d) in ((ZHANG24_FIT.red, DENG20_R12), (ZHANG24_FIT.ox, DENG20_O12))
            @test keys(z) == keys(d)
            @test all(getfield(z, k) == getfield(d, k) for k in (:V0, :Kpp, :a, :b, :c))
        end
        # 1-bar ΔV at 1773 K: ~7.0 cm³/mol in the paper (Fig. S14); 6.70 with K0, K' at their printed precision
        v(d) = _deng_volume(1e-4, 1773.0, d)
        @test isapprox((v(ZHANG24_FIT.ox) - v(ZHANG24_FIT.red)) * DENG20_TO_J / 1e3 / ZHANG24_FIT.nFe, 6.70; atol = 0.01)
        # Zero at 1 bar, independent of Fe/(Fe+Mg), and below Deng 12.5 % at magma-ocean conditions (more Fe3+)
        @test abs(melt_iron_dV_integral(1.0, 2000.0, 0.2, ZHANG24)) < 1e-9
        @test melt_iron_dV_integral(5e5, 4000.0, 0.1, ZHANG24) == melt_iron_dV_integral(5e5, 4000.0, 0.3, ZHANG24)
        @test melt_iron_dV_integral(5e5, 4000.0, 0.2, ZHANG24) < melt_iron_dV_integral(5e5, 4000.0, 0.2, DENG20_FE12)
        # Through the melt term, with a pressure Dual
        sD = Settings(melt_dV = DENG20_FE12)
        @test MeltIronTerm(pt(P = 30.0), pc, s).logK < MeltIronTerm(pt(P = 30.0), pc, sD).logK
        @test ForwardDiff.derivative(P -> MeltIronTerm(pt(P = P), pc, s).logK, 30.0) isa Float64
    end

    @testset "Solid iron term" begin
        w    = SVector{21}(range(-0.004, 0.006; length = 21))
        fc   = SVector{21}(@. -10 + 400w + 2e4w^2 * sign(w))
        term = SolidIronTerm(pt(phi = 0.1), pc, s, SolidFeCurve(w, fc, zero(w), -0.0186))
        # Round trip inside and above the scan
        for f in (-11.0, -9.0, -6.0, 0.0, 3.0)
            @test isapprox(logfO2(term, oxygen(term, f)), f; atol = 1e-9)
        end
        # Continuity at the scan top
        sN = w[end] * term.Ms
        @test isapprox(logfO2(term, sN * (1 + 1e-9)), logfO2(term, sN); atol = 1e-6)
        # Source to all-metal, sink to all-ferric
        @test oxygen(term, -50.0) == -term.floor
        @test oxygen(term, 50.0) ≈ term.stoich
        # Dual through the inverse
        @test ForwardDiff.derivative(x -> oxygen(term, x), -6.0) > 0
    end

    @testset "Types and allocations" begin
        w     = SVector{21}(range(-0.004, 0.006; length = 21))
        curve = SolidFeCurve(w, w .* 1000, zero(w), -0.0186)
        p  = pt()
        mt = MeltIronTerm(p, pc, s)
        st = SolidIronTerm(pt(phi = 0.1), pc, s, curve)
        @test isbits(mt) && isbits(st)
        D = ForwardDiff.Dual{Nothing,Float64,1}
        @test isbitstype(MeltIronTerm{D})
        mtd = MeltIronTerm(pt(P = ForwardDiff.Dual{Nothing}(5.0, 1.0)), pc, s)
        @test mtd.logK isa ForwardDiff.Dual
        alloc_m(t, f) = @allocated oxygen(t, f)
        alloc_b(q, c, o) = @allocated MeltIronTerm(q, c, o)
        alloc_m(mt, -6.0); alloc_m(st, -6.0); alloc_b(p, pc, s)
        @test alloc_m(mt, -6.0) == 0
        @test alloc_m(st, -6.0) == 0
        @test alloc_b(p, pc, s) == 0
        @static if RUN_JET
            JET.@test_opt oxygen(mt, -6.0)
            JET.@test_opt oxygen(st, -6.0)
            JET.@test_opt MeltIronTerm(p, pc, s)
        end
    end

end
