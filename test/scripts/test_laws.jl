# The laws under the solve, one anchor each: a value from outside EMBLEM, or an identity the law must keep. Local
# (the solve itself: test_solver.jl; tables, bulk, robustness: test_essentials.jl)
using Emblem, Test, ForwardDiff
using Emblem: SVector, SP, R_GAS, LN10, ATOMIC_MASS, SPECIES_MASS, Composition, Point, Settings, point_constants, point_terms,
              lnK_formation, logfO2_FMQ, logfO2_IW, logfO2_CO_gas, zd09, ps94, PS94_H2O, PS94_CO2, pure_shift, SolidFeCurve,
              SolidWaterCurve, oxygen, logfO2, _deng_volume, ZHANG24_FIT, DENG20_TO_J, carbon, carbonate_share, aCcap,
              MELT_C, MELT_T0, lnK_melt, melt_compression, melt_carbon_fit, melt_amounts, hydrogen, solubility, XH2, capacity,
              nam_laws

@testset "Laws" begin

    d(g, v) = ForwardDiff.derivative(g, v)
    Rcc  = 10R_GAS                                                            # cm³ bar mol⁻¹ K⁻¹
    harz = Composition(HARZBURGITE); bas = Composition(BASALT); s = Settings()
    w    = collect(range(-0.004, 0.006; length = 21))
    fe   = SolidFeCurve(w, @.(-10 + 400w + 2e4w^2 * sign(w)), zero(w), -0.0186)
    wc   = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -2.0, -0.5, 0.2])   # ln a_H2O, ln wt%
    function terms(P, T; phi = 0.1)                                           # P [GPa]
        p = Point(P = P, T = T, phi = phi, Oex = 0.0, C = 1e-4, H = 1e-3, solid = harz, melt = bas)
        return point_terms(p, point_constants(1e4P, T), s, fe, wc)
    end

    @testset "Equilibrium constants and buffers" begin
        # Formation from graphite, H2 and O2 at 1 bar, 1000 K: ΔfG° of the NIST-JANAF tables [J/mol]
        k = lnK_formation(1.0, 1000.0)
        @test all(isapprox(k[i], -G / (R_GAS * 1000); atol = 0.05)
                  for (i, G) in ((SP.CO2, -395886), (SP.H2O, -192590), (SP.CO, -200275), (SP.CH4, 19492)))
        # FMQ and IW of the solid database against TOex.jl: (P [GPa], T [K], FMQ, IW)
        @test all(isapprox(logfO2_FMQ(1e4P, T), q; atol = 1e-10) && isapprox(logfO2_IW(1e4P, T), i; atol = 1e-10)
                  for (P, T, q, i) in ((3.0, 1500.0, -6.23594523328904, -10.3288933538809),
                                       (60.0, 2300.0, 12.7926136781792, 7.77345210850592)))
    end

    @testset "Fluid: ZD09 mixing on the PS94 pure species" begin
        x  = SVector(0.15, 0.45, 0.2, 0.1, 0.05, 0.0, 0.05)
        xh = SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        xw = SVector(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        r  = zd09(x, 1.0, 2000.0)
        @test all(abs.(r.lnφ) .< 1e-3) && isapprox(r.V, Rcc * 2000.0; rtol = 1e-3)            # ideal gas at 1 bar
        # Pure H2 against NIST (Leachman et al. 2009) at 1000 K: volume at 0.5 GPa, φ at 1 and 1.5 GPa
        @test isapprox(zd09(xh, 5.0e3, 1000.0).V, 30.39; rtol = 0.01)
        @test all(isapprox(exp(zd09(xh, P, 1000.0).lnφ[SP.H2]), φ; rtol = 0.05) for (P, φ) in ((1.0e4, 5.33), (1.5e4, 10.92)))
        # Pure H2O and CO2 against IAPWS-95 and Span-Wagner: (P [bar], T [K], ln φ)
        @test all(isapprox(ps94(PS94_H2O, P, T).lnφ, l; atol = 0.05)
                  for (P, T, l) in ((1.0, 500.0, -0.0041), (50.0, 500.0, -0.7459), (1e3, 1073.0, -0.1630), (1e4, 1273.0, 0.6095)))
        @test all(isapprox(ps94(PS94_CO2, P, T).lnφ, l; atol = 0.02)
                  for (P, T, l) in ((1.0, 1000.0, 0.0002), (1e3, 1000.0, 0.2604), (5e3, 1100.0, 1.5673)))
        # The mixture with its pure-species shifts: pure water is PS94; Σ xᵢ ∂ln φᵢ/∂P = V/RT − 1/P
        P, T = 3e4, 1573.15; sh = pure_shift(P, T)
        @test zd09(xw, P, T).lnφ[SP.H2O] + sh.dlnφ[SP.H2O] ≈ ps94(PS94_H2O, P, T).lnφ atol = 1e-10
        lnφ(q) = zd09(x, q, T).lnφ .+ pure_shift(q, T).dlnφ
        @test sum(x .* d(lnφ, P)) ≈ (zd09(x, P, T).V + sum(x .* sh.dV)) / (Rcc * T) - 1 / P rtol = 1e-7
    end

    @testset "Iron: fO2 ⇄ excess oxygen, melt and solid" begin
        tm = terms(5.0, 1800.0); m, so = tm.iron_melt, tm.iron_solid
        @test all(isapprox(logfO2(t, oxygen(t, f)), f; atol = 1e-9) for t in (m, so), f in (-11.0, -9.0, -6.0, 0.0))
        @test oxygen(m, 200.0) ≈ m.cap && oxygen(terms(5.0, 1800.0; phi = 0.0).iron_melt, -6.0) == 0
        @test oxygen(so, -50.0) == -so.floor && oxygen(so, 50.0) ≈ so.stoich                    # all metal, all ferric
        # Melt volume change of FeO → FeO1.5 at 1 bar, 1773 K (Zhang et al. 2024, fit 1): 6.70 cm³/mol
        v(q) = _deng_volume(1e-4, 1773.0, q)
        @test isapprox((v(ZHANG24_FIT.ox) - v(ZHANG24_FIT.red)) * DENG20_TO_J / 1e3 / ZHANG24_FIT.nFe, 6.70; atol = 0.01)
    end

    @testset "Solid carbon: saturation and the graphite ⇄ carbonate switch" begin
        t = terms(3.0, 1600.0).C_solid; f = t.fE + 1
        @test aCcap(t, t.fE - 1) == 0 && aCcap(t, f) ≈ -LN10                                  # graphite below EMOG, a_C falls above
        @test carbon(t, aCcap(t, f), f) ≈ t.NC && carbon(t, aCcap(t, f) - t.w, f) ≈ t.NC / ℯ   # all of it at the cap, a ramp below
        @test carbonate_share(t, t.fE) == 0.5 && carbonate_share(t, t.fE - 5t.cw) < 0.01 && carbonate_share(t, t.fE + 5t.cw) > 0.99
    end

    @testset "Melt: carbon, water, H2" begin
        # Incorporation law: slopes of ln K by their thermodynamic meaning, at non-zero ΔCp and α
        l = (ΔH = -5e4, ΔS = -150.0, ΔCp = 30.0, ΔV = 2.0, α = 5e-5, cCa = 0.0)
        P, T = 3.0e4, 2000.0; ΔV = l.ΔV * exp(l.α * (T - MELT_T0))
        @test d(q -> lnK_melt(q, T, l), P) ≈ -ΔV * d(melt_compression, P) / (R_GAS * T)
        @test d(q -> lnK_melt(P, q, l), T) ≈ (l.ΔH + l.ΔCp * (T - MELT_T0) + ΔV * melt_compression(P) * (1 - l.α * T)) / (R_GAS * T^2)
        # Its constants are the fit's (data and fugacities at precompile)
        g = melt_carbon_fit()
        @test all(isapprox(g[k][i], MELT_C[k][i]; rtol = 1e-8, atol = 1e-12) for k in (:CO2, :CO) for i in keys(g.CO2))
        # Graphite + C-O gas in MORB at 1 GPa, 1500 °C: 1672 ppm C (Yoshioka et al. 2019), as CO2 and CO
        C, C2 = melt_amounts(terms(1.0, 1773.15).melt, 0.0, logfO2_CO_gas(1e4, 1773.15), -300.0)
        @test 0.5 < 1e6 * ATOMIC_MASS.C * C / 0.1 / 1672 < 2 && 0 < C2 < C
        # Water: without carbon the joined melt is the water law; wt% and mol H agree; ~3 wt% in basalt at 0.1 GPa,
        # 1200 °C (Dixon et al. 1995); rising with activity and pressure
        S(P, T, la) = sum(solubility(terms(P, T).water_melt, la))
        bad = 0
        for (P, T) in ((0.1, 1473.0), (3.0, 1700.0)), la in (-3.0, -0.2)
            tm = terms(P, T); H = hydrogen(tm.water_melt, la); W = S(P, T, la)
            bad += !(melt_amounts(tm.melt, -300.0, -8.0, la)[3] ≈ H && H ≈ 0.1 * 2 * W / (100 - W) / SPECIES_MASS.H2O)
        end
        @test bad == 0
        @test 2.5 < S(0.1, 1473.0, 0.0) < 4 && S(1.0, 1700.0, -1.0) < S(1.0, 1700.0, 0.0) < S(3.0, 1700.0, 0.0)
        # Molecular H2: Henry's law where dilute, its ceiling at high fH2
        h = terms(3.0, 1600.0).H2_melt
        @test isapprox(XH2(h, -h.lnK - 12), exp(-12.0); rtol = 1e-6) && isapprox(XH2(h, -h.lnK + 12), h.Xmax; rtol = 1e-6)
    end

    @testset "Solid water: the curve and the mineral laws" begin
        t = terms(3.0, 1600.0).water_solid
        @test all(capacity(t, wc.la[k]) ≈ exp(wc.lC[k]) for k in eachindex(wc.la)) && capacity(t, 0.5) == exp(wc.lC[end])
        @test hydrogen(t, -2.0) ≈ 0.9 * 2e-2 * capacity(t, -2.0) / SPECIES_MASS.H2O              # wt% of the solid → mol H / g point
        # Diopside against Gavrilenko (2008), Table 3.1-5: (kbar, °C, ppm H2O)
        e = [log10(1e4 * nam_laws(P / 10, T + 273.15).di / c)
             for (P, T, c) in ((100, 900, 121), (80, 900, 170), (60, 900, 242), (30, 900, 402), (20, 900, 259), (30, 1100, 408),
                               (30, 1000, 568), (30, 700, 248))]
        @test sqrt(sum(abs2, e) / length(e)) < 0.08
        # A fixed mineralogy: Σ mode × law at a_H2O = 1
        @test water_capacity(1.0, 1300.0, NAMModes(ol = 0.6, opx = 0.4)) == 0.6nam_laws(1.0, 1300.0).ol + 0.4nam_laws(1.0, 1300.0).opx
    end

end
