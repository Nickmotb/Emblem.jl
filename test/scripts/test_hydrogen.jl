using ForwardDiff
using Emblem: Composition, Point, SVector
using Emblem: WaterActivity, ln_aw, MeltH2Term, XH2, MeltWaterTerm, solubility, SolidWaterTerm, SolidWaterCurve,
              capacity, hydrogen, oxygen, point_constants, Settings, H2_BASALT, H2_ANDESITE, H2_PERIDOTITE,
              HIRSCHMANN12_H2, SUNYAO26, R_GAS, ATOMIC_MASS, LN10

@testset "Hydrogen terms" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    pt(; P = 3.0, T = 1600.0, phi = 0.1) =
        Point(P = P, T = T, phi = phi, Oex = 1e-3, C = 1e-4, H = 1e-3, solid = harz, melt = basalt)
    p  = pt()
    pc = point_constants(3.0e4, 1600.0)
    s  = Settings()
    d(g, v) = ForwardDiff.derivative(g, v)

    @testset "Melt H2" begin
        t = MeltH2Term(p, pc, s)
        ylo, yhi = -t.lnK - 12, -t.lnK + 12            # v = e⁻¹², e¹²
        @test XH2(t, ylo) ≈ exp(t.lnK + ylo) rtol = 1e-6
        @test XH2(t, yhi) ≈ t.Xmax rtol = 1e-6
        X = XH2(t, -t.lnK - 2)
        @test hydrogen(t, -t.lnK - 2) ≈ 2t.n_ox * X / (1 - X)
        @test oxygen(t, -t.lnK - 2) ≈ -ATOMIC_MASS.O * hydrogen(t, -t.lnK - 2) / 2
        v = exp(t.lnK + ylo)                            # below the cap σ → 1: slope 2 n_ox v/(1 − X)²
        @test d(y -> hydrogen(t, y), ylo) ≈ 2t.n_ox * v / (1 - XH2(t, ylo))^2 rtol = 1e-6
        # ∂lnK/∂P [GPa] = −0.1 ΔV·1e4/(R T)
        @test d(P -> MeltH2Term(pt(P = P), pc, s).lnK, 3.0) ≈ -1e3 * HIRSCHMANN12_H2.basalt.ΔV / (R_GAS * 1600)
        lnK(m) = MeltH2Term(p, pc, Settings(melt_H2 = m)).lnK
        @test allunique((lnK(H2_BASALT), lnK(H2_ANDESITE), lnK(H2_PERIDOTITE)))
        @test hydrogen(MeltH2Term(pt(phi = 0.0), pc, s), 5.0) == 0
    end

    @testset "Melt water" begin
        mw(q) = MeltWaterTerm(q, pc, s)
        t0 = mw(pt(P = 0.05))                                   # Sun & Yao alone below 0.1 GPa
        @test d(la -> log(solubility(t0, la).H2O), -1.0) ≈ SUNYAO26.a[1]
        @test d(la -> log(solubility(t0, la).OH),  -1.0) ≈ SUNYAO26.a[6]
        t = mw(p)
        S = solubility(t, -1.0)
        @test hydrogen(t, -1.0) ≈ 0.1 * 2e-2 * (S.H2O + S.OH) / Emblem.SPECIES_MASS.H2O
        @test mw(pt(P = 3.0)).kSm == mw(pt(P = 5.0)).kSm       # P clamp at 2 GPa
        @test mw(pt(T = 800.0)).kSo == mw(pt(T = 900.0)).kSo   # T clamp at 933.15 K
        @test hydrogen(mw(pt(phi = 0.0)), -1.0) == 0
    end

    @testset "Solid water" begin
        la, lC = [-6.0, -3.0, -1.0, 0.0], [-5.0, -2.0, -0.5, 0.2]
        t = SolidWaterTerm(p, pc, s, SolidWaterCurve(la, lC))
        @test all(capacity(t, la[k]) ≈ exp(lC[k]) for k in eachindex(la))
        @test d(a -> log(capacity(t, a)), -2.0) ≈ (lC[3] - lC[2]) / (la[3] - la[2])
        @test d(a -> log(capacity(t, a)), -9.0) ≈ (lC[2] - lC[1]) / (la[2] - la[1])   # extrapolated
        @test capacity(t, 0.5) == exp(lC[end]) && d(a -> capacity(t, a), 0.5) == 0     # a ≥ 1
        @test hydrogen(t, -2.0) ≈ 0.9 * 2e-2 * capacity(t, -2.0) / Emblem.SPECIES_MASS.H2O
        @test hydrogen(SolidWaterTerm(pt(phi = 1.0), pc, s, SolidWaterCurve(la, lC)), -2.0) == 0
    end

    @testset "Types and allocations" begin
        wa = WaterActivity(p, pc, s)
        mh = MeltH2Term(p, pc, s)
        mw = MeltWaterTerm(p, pc, s)
        sw = SolidWaterTerm(p, pc, s, SolidWaterCurve([-6.0, -3.0, 0.0], [-4.0, -1.0, 0.0]))
        @test isbits(wa) && isbits(mh) && isbits(mw)
        D = ForwardDiff.Dual{Nothing,Float64,1}
        @test isbitstype(MeltH2Term{D}) && isbitstype(MeltWaterTerm{D}) && isbitstype(WaterActivity{D})
        yd = ForwardDiff.Dual{Nothing}(5.0, 1.0)
        @test oxygen(mh, yd) isa ForwardDiff.Dual
        @test hydrogen(sw, ln_aw(wa, yd, -8.0)) isa ForwardDiff.Dual
        alloc(t, v) = @allocated hydrogen(t, v)
        alloc(mh, 5.0); alloc(mw, -1.0); alloc(sw, -1.0)
        @test alloc(mh, 5.0) == 0 && alloc(mw, -1.0) == 0 && alloc(sw, -1.0) == 0
        @static if RUN_JET
            JET.@test_opt hydrogen(mh, 5.0)
            JET.@test_opt hydrogen(mw, -1.0)
            JET.@test_opt hydrogen(sw, -1.0)
            JET.@test_opt ln_aw(wa, 5.0, -8.0)
            JET.@test_opt MeltH2Term(p, pc, s)
            JET.@test_opt MeltWaterTerm(p, pc, s)
        end
    end

end
