# Melt water term: Sun & Yao (2026) -> Burnham (1994) -> Gerya et al. (2026) by pressure (src/terms/hydrogen.jl)
using Emblem: Composition, Point, MeltWaterTerm, solubility, point_constants, Settings, SUNYAO26, MELT_SY_P, MELT_GERYA_P

@testset "Melt water: Sun & Yao, Burnham, Gerya et al." begin

    morb = Composition(["SiO2", "Al2O3", "FeO", "MgO", "CaO", "Na2O"], [50.5, 15.0, 9.5, 8.0, 11.5, 2.7])
    pyr  = Composition(["SiO2", "Al2O3", "FeO", "MgO", "CaO", "Na2O"], [45.0, 4.5, 8.0, 38.0, 3.5, 0.3])
    term(m, P, T) = MeltWaterTerm(Point(P = P, T = T, phi = 0.1, Oex = 0.0, C = 0.0, H = 1e-3, solid = m, melt = m),
                                  point_constants(1e4P, T), Settings())
    S(t, a) = (s = solubility(t, log(a)); s.H2O + s.OH)
    back(t, a, nM) = (s = S(t, a); r = s / (100 - s); r / (r + nM))              # mole fraction of water in the melt

    @testset "Weights and segments" begin
        @test term(morb, 0.05, 1573.15).w == 0 && term(morb, MELT_SY_P[2], 1573.15).w == 1
        @test term(morb, sum(MELT_SY_P) / 2, 1573.15).w ≈ 0.5
        @test term(pyr, MELT_GERYA_P[1], 1973.15).wG == 0 && term(pyr, MELT_GERYA_P[2], 1973.15).wG == 1
        @test term(pyr, sum(MELT_GERYA_P) / 2, 1973.15).wG ≈ 0.5
        # Burnham (3 GPa): a = k X_w^2 on the 8-oxygen basis while X_w <= 1/2
        t = term(morb, 3.0, 1573.15)
        for a in (0.05, 0.2)
            X = back(t, a, t.nuM)
            @test X <= 0.5
            @test exp(t.lnk) * X^2 ≈ a rtol = 1e-10
        end
        # Gerya et al. (15 GPa): ideal, X_H = a on the single-oxide-mole basis
        t = term(pyr, 15.0, 1973.15)
        @test all(back(t, a, t.noM) ≈ a for a in (0.05, 0.3, 0.8))
        # Speciation split kept from Sun & Yao
        t = term(morb, 3.0, 1573.15); s = solubility(t, log(0.3))
        Sm = exp(SUNYAO26.a[1] * log(0.3) + t.kSm); So = exp(SUNYAO26.a[6] * log(0.3) + t.kSo)
        @test s.H2O / (s.H2O + s.OH) ≈ Sm / (Sm + So)
    end

    @testset "Rises with pressure across both windows" begin
        Ps = 0.05:0.01:25.0
        for (m, T) in ((morb, 1573.15), (pyr, 1973.15)), a in (1.0, 0.5)
            v = [S(term(m, P, T), a) for P in Ps]
            @test all(diff(v) .>= -1e-9 .* v[1:end-1])
        end
        @test S(term(pyr, 12.0, 1973.15), 1.0) > 99                # miscible: melt and water mix at a = 1
    end

    @testset "Outside the calibrations: finite, precision kept" begin
        t = term(morb, 64.0, 377.0)                                   # cold deep point (Burnham's 6.52 - 2667/T < 0)
        @test all(isfinite, (S(t, 0.1), S(t, 1.0), S(t, 2.0)))
        t32 = MeltWaterTerm(Point(P = 3.0f0, T = 1600.0f0, phi = 0.1f0, Oex = 0.0f0, C = 0.0f0, H = 1f-3,
                                  solid = Composition(Float32.(morb.w)), melt = Composition(Float32.(morb.w))),
                            point_constants(3.0f4, 1600.0f0), Settings{Float32}())
        @test t32 isa MeltWaterTerm{Float32} && solubility(t32, -1.0f0).H2O isa Float32
        @test S(t32, 0.3f0) ≈ S(term(morb, 3.0, 1600.0), 0.3) rtol = 1e-4
    end
end
