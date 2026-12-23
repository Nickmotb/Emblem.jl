# The laws under the solve, one anchor each: a value from outside EMBLEM, or an identity the law must keep. Local
# (the solve itself: test_solver.jl; tables, bulk, robustness: test_essentials.jl)
using Emblem, Test
using Emblem: ForwardDiff, SVector, SP, LQ, LiqVec, N_LIQ, LIQ_C, R_GAS, LN10, ATOMIC_MASS, SPECIES_MASS, Composition, Point,
              Settings, point_constants, point_terms, lnK_formation, logfO2_FMQ, logfO2_IW, pure_fluid, SolidFeCurve,
              SolidWaterCurve, oxygen, along, position, _deng_volume, ZHANG24_FIT, DENG20_TO_J, carbon, carbonate_share, aCcap, hydrogen,
              hydrogen_la, capacity, nam_laws, ln_as_solid, coexistence_T, MELT_SILICATE, solidus_peridotite, solidus_basalt,
              dry_solidus, LiquidLaw, contacts, shares, unreacted, liquid, settle, offers, rival, water_tie, melt_beside,
              liquid_aH2O, oxide_moles, silicate_oxygens, _seed, _melt_capacity, lnK_carbonate

@testset "Laws" begin

    d(g, v) = ForwardDiff.derivative(g, v)
    harz = Composition(HARZBURGITE); bas = Composition(BASALT); s = Settings()
    w    = collect(range(-0.004, 0.006; length = 21))
    fe   = SolidFeCurve(w, @.(-10 + 400w + 2e4w^2 * sign(w)), zero(w), -0.0186)
    wc   = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -2.0, -0.5, 0.2])   # ln a_H2O, ln wt%
    pt(P, T; phi = 0.1) = Point(P = P, T = T, phi = phi, Oex = 0.0, C = 1e-4, H = 1e-3, solid = harz, melt = bas)    # P [GPa]
    terms(P, T; kw...)  = (p = pt(P, T; kw...); point_terms(p, point_constants(1e4P, T), s, fe, wc))
    # A liquids' law with some or all species, a liquid from its shares
    species(i...) = LiqVec{Bool}(ntuple(k -> isempty(i) || k in i, Val(N_LIQ)))
    law(P, T; melt = bas, on = species()) = LiquidLaw(P, T, melt, lnK_formation(1e4P, T), on)
    mix(q...) = LiqVec(ntuple(k -> Float64(sum(last, filter(e -> first(e) == k, q); init = 0.0)), Val(N_LIQ)))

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

    @testset "Pure fluids" begin
        lnφ(i, P, T) = pure_fluid(i, P, T).lnφ
        # H2O and CO2 against IAPWS-95 and Span-Wagner: (P [bar], T [K], ln φ)
        @test all(isapprox(lnφ(SP.H2O, P, T), l; atol = 0.05)
                  for (P, T, l) in ((1.0, 500.0, -0.0041), (50.0, 500.0, -0.7459), (1e3, 1073.0, -0.1630), (1e4, 1273.0, 0.6095)))
        @test all(isapprox(lnφ(SP.CO2, P, T), l; atol = 0.02)
                  for (P, T, l) in ((1.0, 1000.0, 0.0002), (1e3, 1000.0, 0.2604), (5e3, 1100.0, 1.5673)))
        # H2 against NIST (Leachman et al. 2009) at 1000 K: volume [cm³/mol] at 0.5 GPa, φ at 1 and 1.5 GPa
        @test isapprox(pure_fluid(SP.H2, 5e3, 1000.0).V, 30.39; rtol = 0.01)
        @test all(isapprox(exp(lnφ(SP.H2, P, 1000.0)), φ; rtol = 0.05) for (P, φ) in ((1.0e4, 5.33), (1.5e4, 10.92)))
        # Volume and fugacity belong together: ∂ln φ/∂P = V/RT − 1/P
        P, T = 3e4, 1573.15
        @test all(isapprox(d(q -> lnφ(i, q, T), P), pure_fluid(i, P, T).V / (10R_GAS * T) - 1 / P; rtol = 1e-6) for i in SP)
    end

    @testset "Iron: fO2 ⇄ excess oxygen, melt and solid" begin
        tm = terms(5.0, 1800.0); m, so = tm.iron_melt, tm.iron_solid
        O(f) = first(oxygen(m, f)); Os(f) = along(so, position(so, f))[3]
        @test O(200.0) ≈ m.cap && first(oxygen(terms(5.0, 1800.0; phi = 0.0).iron_melt, -6.0)) == 0
        @test Os(-50.0) == -so.floor && Os(50.0) ≈ so.stoich                                    # all metal, all ferric
        @test all(isapprox(along(so, position(so, f))[1], f; atol = 1e-9) for f in (-13.0, -11.0, -9.0, -6.0, 0.0))
        @test all(isapprox(last(oxygen(m, f)), d(O, f); rtol = 1e-10) for f in (-9.0, 0.0))
        # Along the solid's curve: the slopes of fO2 and of the oxygen, on it and beyond both ends
        @test all(isapprox(along(so, σ)[k+1], d(v -> along(so, v)[k], σ); rtol = 1e-9, atol = 1e-14)
                  for σ in position.(Ref(so), (-13.0, -10.7, -8.3, 0.0)), k in (1, 3))
        # Melt volume change of FeO → FeO1.5 at 1 bar, 1773 K (Zhang et al. 2024, fit 1): 6.70 cm³/mol
        v(q) = _deng_volume(1e-4, 1773.0, q)
        @test isapprox((v(ZHANG24_FIT.ox) - v(ZHANG24_FIT.red)) * DENG20_TO_J / 1e3 / ZHANG24_FIT.nFe, 6.70; atol = 0.01)
    end

    @testset "Solid carbon: saturation and the graphite ⇄ carbonate switch" begin
        t = terms(3.0, 1600.0).C_solid
        share(f) = first(carbonate_share(t, f))
        @test aCcap(t, t.fE - 1) == (0, 0) && first(aCcap(t, t.fE + 1)) ≈ -LN10                 # graphite below EMOG, a_C falls above
        @test first(carbon(t, 0.0)) ≈ t.NC && first(carbon(t, -t.w)) ≈ t.NC / ℯ                # all of it at the cap, a ramp below
        @test share(t.fE) == 0.5 && share(t.fE - 5t.cw) < 0.01 && share(t.fE + 5t.cw) > 0.99
        @test last(carbon(t, -0.1)) ≈ d(X -> first(carbon(t, X)), -0.1) && last(carbonate_share(t, t.fE + 0.1)) ≈ d(share, t.fE + 0.1)
    end

    @testset "One energy: contacts, shares, response" begin
        # DevLog/MixingEnergy.pdf, the example by hand: 0.6 H2O, 0.1 H2, 0.3 CO2 at 3 GPa, 1550 K
        w = law(3.0, 1550.0); c, _, _, E = contacts(w, mix(LQ.H2O => 0.6, LQ.H2 => 0.1, LQ.CO2 => 0.3))
        @test isapprox(c[SVector(LQ.H2O, LQ.H2, LQ.CO2)], SVector(0.2809, 0.6595, 0.3397); atol = 1e-4) && isapprox(E, 0.2798; atol = 1e-4)
        # The contact terms are the derivatives of one energy ½ R φᵀBφ in the amounts
        z = LiqVec(0.05, 0.3, 0.1, 0.02, 0.04, 1e-6, 0.01, 0.13, 0.35)
        energy(n) = (r = w.A .* n; sum(r .* (w.B * r)) / 2sum(r))
        @test ForwardDiff.gradient(energy, z) ≈ contacts(w, z)[1] && w.B == w.B'
        # OH: half of it to the water, half to the silicate oxygen, and back
        l = unreacted(w, z); z2, h, y = shares(w, l)
        @test z2 ≈ z && 2h ≈ w.rK2 * sqrt(y[LQ.H2O] * y[LQ.O]) && y[LQ.H2O] + h ≈ z[LQ.H2O] && y[LQ.O] + h ≈ z[LQ.O]
        # A settled liquid takes what is offered; what it holds follows the offers by Γ, which is symmetric
        at(δ...) = offers(w, -1.0 + δ[1], -0.5 + δ[2], -7.0 + 2δ[3] / LN10, -0.6 + δ[4])
        l, a, ok = settle(w, _seed(w, at(0, 0, 0, 0), Val(:molecules)), at(0, 0, 0, 0))
        @test ok && isapprox(l .+ contacts(w, a.z)[1], at(0, 0, 0, 0); atol = 1e-9) && a.Γ ≈ a.Γ'
        held(k, δ) = settle(w, l, at(ntuple(i -> i == k ? δ : 0.0, 4)...))[2].m
        @test all(isapprox((held(k, 1e-5) - held(k, -1e-5)) / 2e-5, a.Γ[SVector(1, 2, 3, 4), k]; atol = 1e-8) for k in 1:4)
    end

    @testset "Water and silicate" begin
        wet = species(LQ.H2O, LQ.O)
        # Melt and watery liquid: both activities shared, more water in the melt with pressure, one liquid above ~3.5-4 GPa (the
        # second critical endpoint of peridotite, 3.8 GPa: Mibe et al. 2007)
        ties = [water_tie(law(P, 1400.0; melt = harz, on = wet)) for P in (1.0, 2.0, 3.0, 3.5, 4.0)]
        @test issorted([t.n for t in ties]) && isfinite(ties[4].n) && isinf(ties[5].n)
        w = law(2.0, 1400.0; melt = harz, on = wet); t = ties[2]; q = offers(w, 0.0, t.la, 0.0, t.las)
        @test all(m -> isapprox(settle(w, _seed(w, q, Val(m)), q)[2].S, 1; atol = 1e-9), (:molecules, :silicate))
        # Basalt melt: ~3 wt% at 0.1 GPa, 1200 °C (Dixon et al. 1995), rising with activity and pressure
        S(P, T, la) = _melt_capacity(pt(P, T), la)
        @test 2.5 < S(0.1, 1473.0, 0.0) < 4 && S(1.0, 1700.0, -1.0) < S(1.0, 1700.0, 0.0) < S(3.0, 1700.0, 0.0)
        # Beside a peridotite: 1 above the dry solidus, below 1 under it, never above
        @test liquid_aH2O(3.0, 1900.0) == 1 && all(0 < liquid_aH2O(P, T) < 1 for P in (1.0, 3.0, 6.0), T in (1000.0, 1300.0))
    end

    @testset "Carbon and hydrogen in silicate" begin
        per_oxide = silicate_oxygens(oxide_moles(bas)) / sum(oxide_moles(bas))
        # MORB just below graphite + C-O gas (fCO + fCO2 = 1 share) at 1 GPa, 1500 °C: 1672 ppm C (Yoshioka et al. 2019), CO2 and CO
        w = law(1.0, 1773.15); a, b = exp(w.q0[SP.CO]), exp(w.q0[SP.CO2])
        z = shares(w, melt_beside(w, -0.1, -60.0, 2log10(2 / (a + sqrt(a^2 + 4b))))[1])[1]
        ppm = 1e6 * ATOMIC_MASS.C * sum(LIQ_C .* z) / (z[LQ.CO3] + z[LQ.O]) * silicate_oxygens(oxide_moles(bas))
        @test 0.5 < ppm / 1672 < 2 && z[LQ.CO] > 1e-4 && z[LQ.CO3] > 1e-4
        # Dilute H2: Henry's law of Hirschmann et al. (2012) in basalt, ln(X/f) = −11.403 − ΔV (P − 1 bar)/RT, ΔV 10.6 cm³/mol
        w = law(1.0, 1673.0); la, f = -20.0, -20.0
        z = shares(w, melt_beside(w, -60.0, la, f)[1])[1]
        @test isapprox(log(z[LQ.H2] / z[LQ.O] * per_oxide) - (la + w.lnf_H2 - LN10 / 2 * f), -11.403 - 10.6 * 9999 / (10R_GAS * 1673); atol = 1e-3)

        # Solidus of carbonated peridotite: 1147, 1371 and 1613 °C at 5, 10 and 20 GPa (Dasgupta & Hirschmann 2010)
        dry   = species(SP.CO2, SP.CO, LQ.CO3, LQ.O)
        S(P, T) = (w = law(P, T; melt = table_solid(0.2), on = dry); f = point_constants(1e4P, T).logfO2_EMOG;
                   rival(w, offers(w, 0.0, -60.0, f, ln_as_solid(T, dry_solidus(P, false))))[2])
        @test all(S(P, T - 40) < 1 < S(P, T + 40) for (P, T) in ((5.0, 1420.0), (10.0, 1644.0), (20.0, 1886.0)))

        # The pure carbonate liquid does not know the silicate, its cost does
        k(m) = lnK_carbonate(5e4, 1600.0, m)
        @test k(harz)[1] == k(bas)[1] && 0 <= k(harz)[2] < k(bas)[2]

        # Carbonatite with a carbonate share 0.87 on natural peridotite at 6.6 GPa: 1360 °C (Dasgupta & Hirschmann 2007). Broken:
        # carbonate-rich liquids beside peridotite take too much silicate
        T = 1633.15; w = law(6.6, T; melt = table_solid(0.2)); z = mix(LQ.CO3 => 0.873, LQ.O => 0.127)
        @test_broken abs(coexistence_T(log(z[LQ.O]) + contacts(w, z)[1][LQ.O], dry_solidus(6.6, false)) - T) < 40
        # Offers of all kinds: the liquid that forms holds only the species that are on
        w = law(3.0, 1500.0; on = species(LQ.CO2, LQ.CO3, LQ.O)); l, _ = rival(w, offers(w, 0.0, 0.0, -5.0, -0.5))
        @test all(i -> w.on[i] || l[i] < -70, 1:N_LIQ)
        # Deep, water, carbonate and silicate alone: the liquid that forms is the same in Float32 (as on a GPU)
        forms(F, P, T) = (w = LiquidLaw(F(P), F(T), Composition{F}(harz.w), lnK_formation(F(1e4P), F(T)), species(LQ.H2O, LQ.CO3, LQ.O));
                          rival(w, offers(w, F(0), F(-1), F(logfO2_FMQ(1e4P, T)), F(-0.1)))[2])
        @test all(((P, T),) -> isapprox(forms(Float32, P, T), forms(Float64, P, T); rtol = 1e-3) && forms(Float64, P, T) > 0,
                  ((30.0, 1200.0), (60.0, 1600.0), (120.0, 2200.0)))
    end

    @testset "The solid's push on the silicate" begin
        # None at Td; slope ΔH of fusion/(R T²); the coexistence temperature inverts it, also far below Td
        Td = 1750.0; dH(T) = Td * MELT_SILICATE.dS - MELT_SILICATE.dCp * (Td - T)
        @test ln_as_solid(Td, Td) == 0 && ln_as_solid(Td + 50, Td) == 0 && ln_as_solid(1500.0, Td) < 0
        @test d(T -> ln_as_solid(T, Td), 1400.0) ≈ dH(1400.0) / (R_GAS * 1400.0^2)
        @test all(isapprox(coexistence_T(ln_as_solid(T, Td), Td), T; rtol = 1e-8) for T in (600.0, 1100.0, 1700.0))
        @test coexistence_T(0.1, Td) == Td && ln_as_solid(1500f0, 1750f0) isa Float32 && coexistence_T(-1f0, 1750f0) isa Float32
        # Default dry solidus: 1473 °C at 3 GPa (Hirschmann 2000), 1475 °C at 5 GPa in basalt (Yasuda et al. 1994), 4180 K at
        # 135 GPa (Fiquet et al. 2010); no step where the sources join; basalt in the solid: the lower of the two
        @test isapprox(solidus_peridotite(3.0), 1473.4 + 273.15; atol = 0.1) && solidus_basalt(5.0) ≈ 1748.15 && solidus_peridotite(135.0) ≈ 4180
        @test all(abs(f(P + 1e-6) - f(P - 1e-6)) < 0.5 for (f, P) in ((solidus_peridotite, 7.38), (solidus_peridotite, 22.5), (solidus_basalt, 20.0)))
        @test dry_solidus(5.0, true) == solidus_basalt(5.0) < solidus_peridotite(5.0) == dry_solidus(5.0, false) && dry_solidus(3f0, true) isa Float32
    end

    @testset "Solid water: the curve and the mineral laws" begin
        t = terms(3.0, 1600.0).water_solid; cap(la) = first(capacity(t, la))
        @test all(cap(wc.la[k]) ≈ exp(wc.lC[k]) for k in eachindex(wc.la)) && last(capacity(t, -2.0)) ≈ d(cap, -2.0)
        @test first(hydrogen(t, -2.0)) ≈ 0.9 * 1e-2 * cap(-2.0) / SPECIES_MASS.H2O              # wt% of the solid → mol H2O / g point
        @test all(hydrogen_la(t, first(hydrogen(t, la))) ≈ la for la in (-8.0, -4.0, -0.5)) && hydrogen_la(t, 1.0) == 0
        # Diopside against Gavrilenko (2008), Table 3.1-5: (kbar, °C, ppm H2O), at the a_H2O of the liquid beside it
        e = [log10(1e4 * nam_laws(P / 10, T + 273.15).di * sqrt(liquid_aH2O(P / 10, T + 273.15)) / c)
             for (P, T, c) in ((100, 900, 121), (80, 900, 170), (60, 900, 242), (30, 900, 402), (20, 900, 259), (30, 1100, 408),
                               (30, 1000, 568), (30, 700, 248))]
        @test sqrt(sum(abs2, e) / length(e)) < 0.17                      # the law is fitted with the runs beside melt too
        # A fixed mineralogy: Σ mode × law at a_H2O = 1
        @test water_capacity(1.0, 1300.0, NAMModes(ol = 0.6, opx = 0.4)) == 0.6nam_laws(1.0, 1300.0).ol + 0.4nam_laws(1.0, 1300.0).opx
    end

end
