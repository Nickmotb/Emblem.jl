using Emblem: fh2o_ps94, bw93_V, mu_h2o, g_ko, ln_ah2o, msh_min, nam_laws, NAM_FIT, AH2O_MAP, KO16, KO17,
              sb24_bulk, um_bulk, excess_O, metal_floor, rasinh_space, isotonic, basalt_fraction, um_database,
              CurveSettings, NAMRecord, FeScan, SolidRecord, N_NAM, NAM_SLOT, fe_curve, water_curve, water_pt,
              deep_capacity, solid_R, point_terms, point_constants, solve_fO2, Settings, Composition, Point, SVector,
              CPUDevice, GPUDevice, CONVERGED, HARZBURGITE, BASALT, OX, MAGEMIN_MASS, RecordSource, solve_point,
              hyd_weight

# --- Fixed synthetic record as a record source (refresh keeps it: the R dependence is in its deep records)
struct _FixedSource <: RecordSource
    rec::SolidRecord
    cs::CurveSettings
end
Emblem.settings(src::_FixedSource) = src.cs
Emblem.record(::Point, src::_FixedSource) = src.rec
Emblem.refresh(rec::SolidRecord, ::Point, R, ::_FixedSource) = rec

@testset "Solid curves" begin

    harz = Composition(HARZBURGITE); bas = Composition(BASALT)

    @testset "cpx water laws against Gavrilenko (2008)" begin
        ppm(P, T, x = 0.0) = (L = nam_laws(P, T); 1e4 * (L.di + x * L.cpxAl))
        # Table 3.1-5, pure diopside (kbar, °C, ppm H2O, Bell et al. 1995 calibration): the fit's rms 0.075 log
        pure = ((100, 900, 121), (80, 900, 170), (60, 900, 242), (30, 900, 402), (20, 900, 259), (30, 1100, 408),
                (30, 1000, 568), (30, 700, 248))
        lp = [log10(ppm(P / 10, T + 273.15) / c) for (P, T, c) in pure]
        @test sqrt(sum(abs2, lp) / length(lp)) < 0.08 && abs(sum(lp) / length(lp)) < 0.02
        # Table 3.1-6, Al-diopside on Di-CaTs (kbar, °C, X_CaTs = IV-Al p.f.u., ppm H2O): rms 0.087 log
        al = ((25, 1100, 0.02, 573), (25, 1100, 0.05, 636), (25, 1100, 0.06, 869), (25, 1100, 0.14, 1054),
              (25, 1100, 0.20, 2591), (25, 900, 0.06, 1722), (25, 900, 0.08, 1995), (25, 900, 0.02, 825),
              (15, 1000, 0.03, 901), (15, 1000, 0.12, 1181), (15, 1000, 0.12, 1797), (15, 1000, 0.17, 2060),
              (15, 1000, 0.21, 2510))
        la = [log10(ppm(P / 10, T + 273.15, x) / c) for (P, T, x, c) in al]
        @test sqrt(sum(abs2, la) / length(la)) < 0.09 && maximum(abs, la) < 0.16
        # Single-OH exponents; clamped outside the calibration boxes (pure 10 GPa / 1100 °C, Al 2.5 GPa / 900-1100 °C)
        @test Emblem.NAM_N[NAM_SLOT.di] == 0.5 && Emblem.NAM_N[NAM_SLOT.cpxAl] == 0.5
        @test nam_laws(12.0, 1700.0).di == nam_laws(10.0, 1373.15).di
        @test nam_laws(6.0, 1700.0).cpxAl == nam_laws(2.5, 1373.15).cpxAl && nam_laws(2.0, 900.0).cpxAl == nam_laws(2.0, 1173.15).cpxAl
        @test nam_laws(0.5, 1300.0).di < nam_laws(2.0, 1300.0).di            # fH2O → 0 at low P: no clamp below 2 GPa
        @test water_pt(3.0, 1500.0).Lslot[NAM_SLOT.cpxAl] == nam_laws(3.0, 1500.0).cpxAl
    end

    @testset "NAM laws on demand (slot masks)" begin
        # Each evaluated law bitwise equal to the full evaluation whatever the mask; the others 0
        Ps = (0.005, 0.01, 0.5, 2.5, 3.0, 8.0, 10.0, 13.4, 14.0, 14.2, 17.0, 19.0, 21.0, 23.0, 25.0, 40.0, 60.01, 95.0, 128.0, 140.0)
        Ts = (400.0, 800.0, 873.0, 973.15, 1073.0, 1173.15, 1300.0, 1373.15, 1500.0, 1700.0, 2000.0, 2400.0, 3000.0, 4200.0)
        masks = (Emblem.NAM_ALL, (Emblem.nam_bit(k) for k in 1:N_NAM)..., Emblem.nam_bit(NAM_SLOT.opxAl),
                 Emblem.nam_bit(NAM_SLOT.ak), UInt32(0x000a5a5a) & Emblem.NAM_ALL, UInt32(0))
        nbad = 0
        for P in Ps, T in Ts
            full = nam_laws(P, T)
            for m in masks
                L = nam_laws(P, T, m)
                for (k, s) in enumerate(Emblem.NAM_SLOTS)
                    s in (:pv, :ppv) && continue
                    v = getfield(L, s)
                    pair = (s === :ak && Emblem.nam_has(m, NAM_SLOT.ri)) || (s === :ri && Emblem.nam_has(m, NAM_SLOT.ak))   # ak = ri / 21
                    nbad += Emblem.nam_has(m, k) || pair ? !(v === getfield(full, s)) : !(v == 0 || s in (:mw, :cf, :crst, :pl))
                end
                Emblem.nam_has(m, NAM_SLOT.ppv) && (nbad += !(L.rAl === full.rAl && L.rNo === full.rNo))
            end
        end
        @test nbad == 0
        @test nam_laws(3.0, 1500.0) === nam_laws(3.0, 1500.0, Emblem.NAM_ALL)
        @inferred nam_laws(3.0, 1500.0, UInt32(3)); @inferred water_pt(3.0, 1500.0, UInt32(3))
        nam_laws(3.0, 1500.0, UInt32(3)); @test (@allocated nam_laws(3.0, 1500.0, UInt32(3))) == 0
        # DHMS terms (K&O G*, μ_H2O) only with their bit: NaN without, so a stray read would show
        @test all(isnan, water_pt(3.0, 1500.0, UInt32(3)).G) && isnan(water_pt(3.0, 1500.0, UInt32(3)).μ0)
        @test water_pt(3.0, 1500.0, Emblem.NAM_DHMS).G === water_pt(3.0, 1500.0).G && !any(isnan, water_pt(3.0, 1500.0).G)
    end

    # Synthetic record: Fe scan of a plain curve, olivine-opx assemblage, buffered records with some hydrous water
    W(; ol = 0.0, opx = 0.0, wa = 0.0, ri = 0.0) =
        SVector{N_NAM}(ntuple(k -> k == NAM_SLOT.ol ? ol : k == NAM_SLOT.opx ? opx : k == NAM_SLOT.wa ? wa :
                                   k == NAM_SLOT.ri ? ri : 0.0, N_NAM))
    deep(ol, opx) = NAMRecord(W(ol = ol, opx = opx), W(ol = ol, opx = opx), 0.0, 0.0, 0.0, 0.0,
                              2ol / 140.7 + opx / 100.4, ol / 140.7 + opx / 100.4, ol + opx)
    Rs   = [-1.0, 0.0, 0.01, 0.2]
    scan = FeScan(Rs, [excess_O(sb24_bulk(harz, R), R) for R in Rs], [-12.0, -8.0, -7.9, -3.0], zeros(4),
                  metal_floor(harz), NaN)
    cs   = CurveSettings()
    um   = [NAMRecord(W(ol = 0.7, opx = 0.3), W(), 0.0, 0.0, 0.0, 0.05 * exp(l), 0.0, 0.0, 0.0) for l in cs.la]
    rec(P, T) = SolidRecord(P, T, scan, Rs, [deep(0.7, 0.3), deep(0.6, 0.4), deep(0.6, 0.4), deep(0.5, 0.5)], :ume, 0.0,
                            copy(cs.la), um, cs.Rsol)

    @testset "Curve assembly" begin
        fe = fe_curve(scan)
        @test issorted(fe.w) && issorted(fe.f) && fe.w_floor < 0
        @test issorted(fe_curve(FeScan(Rs, scan.w, [-12.0, -7.0, -7.5, -3.0], zeros(4), scan.w_floor, NaN)).f)
        for (P, T) in ((3.0, 1500.0), (5.5, 1500.0), (15.0, 1800.0), (15.0, 1300.0), (30.0, 2000.0))
            wc = water_curve(rec(P, T), cs.Rsol, cs)
            @test issorted(wc.la) && wc.la[end] == 0
            @test issorted(wc.lC) && all(isfinite, wc.lC)                 # capacity never rises as a falls
        end
        # Pure buffered below the hand-over, pure sb24 above it, blend in between
        r = rec(3.0, 1500.0); wp = water_pt(3.0, 1500.0)
        @test exp(water_curve(r, cs.Rsol, cs).lC[end]) ≈ hyd_weight(1500.0, cs) * r.um[end].hyd + 0.7wp.L.ol + 0.3wp.L.opx
        r = rec(7.0, 1500.0); wp = water_pt(7.0, 1500.0)
        @test exp(water_curve(r, cs.Rsol, cs).lC[end]) ≈ deep_capacity(r.deep[3], wp, 1.0, cs)
        # R between scan nodes: the assemblage is mixed linearly
        r  = rec(30.0, 2000.0)
        c1 = water_curve(r, 0.01, cs).lC[end]; c2 = water_curve(r, 0.2, cs).lC[end]; cm = water_curve(r, 0.105, cs).lC[end]
        @test min(c1, c2) <= cm <= max(c1, c2)
        # DHMS: cold, wet transition zone gains water and pair-change nodes
        r  = rec(15.0, 1100.0)
        on = water_curve(r, cs.Rsol, cs); off = water_curve(r, cs.Rsol, CurveSettings(dhms = false))
        @test exp(on.lC[end]) > exp(off.lC[end])
        @test length(on.la) > length(off.la)
        # Laws on demand: the record's slots (and the K&O partners where a DHMS can form) give the same curves and caps
        need = Emblem.laws_needed
        @test need(rec(15.0, 1100.0), cs) & (Emblem.KO_PARTNER_MASK | Emblem.NAM_DHMS) == Emblem.KO_PARTNER_MASK | Emblem.NAM_DHMS   # DHMS range
        @test need(rec(15.0, 2000.0), cs) == Emblem.nam_bit(NAM_SLOT.ol) | Emblem.nam_bit(NAM_SLOT.opx)        # too hot
        @test need(rec(15.0, 1100.0), CurveSettings(dhms = false)) == Emblem.nam_bit(NAM_SLOT.ol) | Emblem.nam_bit(NAM_SLOT.opx)
        wb = Emblem.WaterBuffers(length(cs.la)); nd = 0
        for (P, T) in ((3.0, 1500.0), (5.5, 1500.0), (15.0, 1100.0), (15.0, 1800.0), (30.0, 2000.0)), c in (cs, CurveSettings(dhms = false)),
            R in (-1.0, cs.Rsol, 0.1, 0.2)
            r  = rec(P, T)
            a  = Emblem.water_curve!(wb, r, R, c, water_pt(P, T)); la, lC = copy(a.la), copy(a.lC)
            b  = Emblem.water_curve!(wb, r, R, c, water_pt(P, T, need(r, c)))
            nd += !(la == b.la && all(lC .=== b.lC))
            nd += Emblem.top_capacity(r, r.um[end], R, c, water_pt(P, T)) !== Emblem.top_capacity(r, r.um[end], R, c, water_pt(P, T, need(r, c, r.um[end])))
        end
        @test nd == 0
    end

    @testset "DHMS minimiser: pairs once, envelope gate, pair changes" begin
        # Pair list = msh_min bitwise, any composition and G
        ps = Emblem.MSHPairs(); nbad = 0
        for s in (1.0, 1e-7), ol in range(0, 1, length = 21), _ in 1:20
            NM, NS = s * (2ol / 140.7 + (1 - ol) / 100.4), s * (ol / 140.7 + (1 - ol) / 100.4)
            G = ntuple(_ -> -1e6 * (1 + rand()), Val(17))
            nbad += Emblem.msh_min(Emblem.msh_pairs!(ps, NM, NS, KO17), G) !== msh_min(NM, NS, G, KO17)
        end
        @test nbad == 0
        # Curves (sb24 side only) against the plain path: the old bisection on msh_min, deep_capacity at every node
        function ref_curve(r, wp, c)
            key(l) = Emblem._dhms_key(Emblem._msh_pair(r, wp, exp(l), c))
            la = copy(c.la)
            for k in 1:length(c.la)-1
                lo, hi = c.la[k], c.la[k+1]; klo = key(lo); key(hi) == klo && continue
                for _ in 1:50; mid = (lo + hi) / 2; key(mid) == klo ? (lo = mid) : (hi = mid); end
                b = (lo + hi) / 2
                append!(la, filter(l -> c.la[k] < l < c.la[k+1], [b - c.dhms_ramp, b + c.dhms_ramp]))
            end
            sort!(la)
            C = [deep_capacity(r, wp, exp(l), c) for l in la]
            for k in length(C)-1:-1:1; C[k] = min(C[k], C[k+1]); end
            return la, log.(max.(C, 1e-10))
        end
        wb = Emblem.WaterBuffers(length(cs.la)); nlen = 0; dl = 0.0; dc = 0.0; nbit = 0; nnb = 0; ngate = 0; nskip = 0; nbr = 0
        for s in (1.0, 1e-7), ol in (0.0, 0.3, 0.55, 0.7, 0.9, 1.0), P in (8.0, 13.0, 18.0, 24.0, 32.0, 45.0, 55.0),
            T in (700.0, 900.0, 1100.0, 1300.0, 1500.0, 1800.0)
            d  = deep(s * ol, s * (1 - ol))
            sr = SolidRecord(P, T, scan, Rs, [d, d, d, d], :ume, 0.0, copy(cs.la), um, cs.Rsol)
            wp = water_pt(P, T)
            w  = Emblem.water_curve!(wb, sr, cs.Rsol, cs, wp)
            la, lC = ref_curve(d, wp, cs)
            if length(la) != length(w.la)
                nlen += 1; continue
            end
            dl = max(dl, maximum(abs.(la .- w.la))); dc = max(dc, maximum(abs.(lC .- w.lC)))
            brk = length(la) > length(cs.la); nbr += brk
            brk || (nnb += 1; nbit += la == w.la && lC == w.lC)          # no pair change: bitwise
            # Gate: skipped only where no DHMS is stable anywhere on a fine activity grid
            Emblem._dhms_range(d, wp, cs) || continue
            Emblem._msh_lines!(Emblem.msh_pairs!(ps, d.nM, d.nS, KO17), wp, cs)
            Emblem._dhms_absent(wb, ps, wp, cs.la) || continue
            nskip += 1
            ngate += any(l -> Emblem._has_dhms(Emblem._msh_pair(d, wp, exp(l), cs)...), range(cs.la[1], 0, length = 2001))
        end
        @test nlen == 0 && dl < 1e-10 && dc < 1e-10
        @test nbit == nnb && nbr > 20 && nskip > 50 && ngate == 0
        # One curve with pair changes: no allocations, inferred
        sr = SolidRecord(15.0, 1100.0, scan, Rs, fill(deep(0.55, 0.45), 4), :ume, 0.0, copy(cs.la), um, cs.Rsol)
        wp = water_pt(15.0, 1100.0)
        @test length(Emblem.water_curve!(wb, sr, cs.Rsol, cs, wp).la) > length(cs.la)
        alloc(b, x, R, c, w) = @allocated Emblem.water_curve!(b, x, R, c, w)            # barrier: no boxed test locals
        @test alloc(wb, sr, cs.Rsol, cs, wp) == 0
        @inferred Emblem.water_curve!(wb, sr, cs.Rsol, cs, wp)
    end

    @testset "Hydrous-phase water: temperature limit" begin
        # Smoothstep around Thyd_max: full below, half at it, none above; a zero ramp is a step
        lo, hi = cs.Thyd_max - cs.Thyd_ramp, cs.Thyd_max + cs.Thyd_ramp
        @test hyd_weight(lo - 1, cs) == 1 && hyd_weight(cs.Thyd_max, cs) ≈ 0.5 && hyd_weight(hi + 1, cs) == 0
        @test issorted([hyd_weight(T, cs) for T in lo:10.0:hi]; rev = true)
        step = CurveSettings(Thyd_ramp = 0.0)
        @test hyd_weight(cs.Thyd_max - 1, step) == 1 && hyd_weight(cs.Thyd_max + 1, step) == 0
        # A stoichiometric hydrous phase at every a_H2O (clinohumite in an olivine-rich ume run): flat capacity
        # when cold, a NAM curve falling with a_H2O when hot (no water floor above the limit)
        flat = [NAMRecord(W(ol = 0.6), W(), 0.0, 0.0, 0.0, 1.05, 0.0, 0.0, 0.0) for _ in cs.la]
        hr(T) = SolidRecord(1.5, T, scan, Rs, [deep(0.6, 0.0) for _ in Rs], :ume, 0.0, copy(cs.la), flat, cs.Rsol)
        cold = water_curve(hr(1300.0), cs.Rsol, cs); hot = water_curve(hr(1713.0), cs.Rsol, cs)
        @test exp(cold.lC[1]) > 1.0                                       # 1.05 wt% held at a = 0.001
        @test exp(hot.lC[1]) < 1e-2
        @test exp(hot.lC[end]) ≈ 0.6water_pt(1.5, 1713.0).L.ol rtol = 1e-6
    end

    @testset "Synthetic record → solver on both profiles" begin
        s = Settings()
        for (P, T) in ((3.0, 1500.0), (15.0, 1800.0))
            r  = rec(P, T)
            p  = Point(P = P, T = T, phi = 0.0, Oex = 1e-4, C = 1e-3, H = 2e-2, solid = harz, melt = bas)
            pc = point_constants(1e4P, T)
            tm = point_terms(p, pc, s, fe_curve(r.scan), water_curve(r, cs.Rsol, cs))
            a  = solve_fO2(p, pc, s, tm, CPUDevice())
            b  = solve_fO2(p, pc, s, tm, GPUDevice())
            @test a.result.status == CONVERGED && b.result.status == CONVERGED
            @test isapprox(a.result.logfO2, b.result.logfO2; atol = 1e-10)
            R = solid_R(r.scan, tm.iron_solid, a.result.logfO2)
            @test -2 <= R <= 1
        end
    end

    @testset "R-consistency passes and their skip" begin
        p  = Point(P = 15.0, T = 1800.0, phi = 0.0, Oex = 2e-3, C = 1e-3, H = 2e-2, solid = harz, melt = bas)
        r  = rec(15.0, 1800.0)
        go(skip) = solve_point(p, _FixedSource(r, CurveSettings(R_skip = skip)))
        full, none = go(0.0), go(Inf)
        @test full.result.status == none.result.status == CONVERGED
        @test full.R != cs.Rsol && none.R == cs.Rsol                     # re-solved at R* / pass 1 kept
        pc = point_constants(1e4 * p.P, p.T)
        one = solve_fO2(p, pc, Settings(), point_terms(p, pc, Settings(), fe_curve(r.scan), water_curve(r, cs.Rsol, cs)))
        @test none.result.logfO2 == one.result.logfO2
    end

    # A cell at the next time step: seeded with its previous solution, same root as a cold solve, fewer trials
    @testset "Seeded EMBLEM call" begin
        src  = _FixedSource(rec(15.0, 1800.0), CurveSettings())
        pt(P, T, H) = Point(P = P, T = T, phi = 0.0, Oex = 2e-3, C = 1e-3, H = H, solid = harz, melt = bas)
        prev = solve_point(pt(15.0, 1800.0, 2e-2), src)
        @test prev.result.status == CONVERGED
        for q in (pt(15.0, 1800.0, 2e-2), pt(15.1, 1805.0, 2.02e-2))     # same cell; moved by one step
            cold = solve_point(q, src)
            warm = solve_point(q, src, Settings(), CPUDevice(), prev)
            @test warm.result.status == CONVERGED
            @test isapprox(warm.result.logfO2, cold.result.logfO2; atol = 1e-6)
            @test warm.result.iters <= cold.result.iters
        end
        bad  = merge(prev, (result = Emblem.Result{Float64}(),))        # failed previous step: cold solve
        @test solve_point(pt(15.0, 1800.0, 2e-2), src, Settings(), CPUDevice(), bad).result.logfO2 ≈ prev.result.logfO2
    end

    # C-O-H masses per host close the budgets; ceilings at a = 1; Result.extras == outputs() on the CPU
    @testset "C-O-H hosts, ceilings, outputs and extras" begin
        src = _FixedSource(rec(15.0, 1800.0), CurveSettings())
        pt(; phi = 0.0, Oex = 2e-3, C = 1e-3, H = 2e-2) = Point(P = 15.0, T = 1800.0, phi = phi, Oex = Oex, C = C, H = H,
                                                               solid = harz, melt = bas)
        for p in (pt(), pt(phi = 0.05, Oex = 5e-4), pt(Oex = -1e-3, C = 2e-4, H = 1e-3), pt(phi = 0.02, Oex = 0.0, C = 0.0))
            sol = solve_point(p, src); r = sol.result
            @test r.status == CONVERGED
            @test r.C_graphite + r.C_carbonate + r.C_melt + r.C_fluid ≈ p.C atol = 1e-12 * max(p.C, 1e-3)
            @test r.H_solid + r.H_melt + r.H_meltH2 + r.H_fluid ≈ p.H rtol = 1e-10
            @test r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2 ≈ p.Oex atol = 1e-10
            # Ceilings: solid = top node of a water curve built at the solid's Fe³⁺/ΣFe at the root, melt = the melt
            # water term at a = 1; the content never above its own curve's ceiling
            pc = point_constants(1e4 * p.P, p.T)
            Rs = solid_R(sol.record.scan, point_terms(p, pc, Settings(), sol.curves.fe, sol.curves.water).iron_solid, r.logfO2)
            S1 = Emblem.solubility(Emblem.MeltWaterTerm(p, pc, Settings()), 0.0)
            @test r.Csat_solid ≈ exp(water_curve(sol.record, Rs, CurveSettings()).lC[end]) && r.Csat_melt ≈ S1.H2O + S1.OH
            o = outputs(p, sol)
            @test o.Cw_solid <= exp(sol.curves.water.lC[end]) * (1 + 1e-12)
            @test o.C_solid + o.C_melt + o.C_fluid ≈ (p.C > 0 ? 1 : 0) atol = 1e-10
            @test o.H_solid + o.H_melt + o.H_fluid ≈ 1 atol = 1e-10
            # Melt mole fractions give back the melt's carbon and H2; bulk Fe³⁺/ΣFe between solid and melt
            nox = p.phi * sum(Emblem.oxide_moles(p.melt))
            Xc, Xh = o.XCO2_melt, o.XH2_melt
            @test r.C_melt ≈ Emblem.ATOMIC_MASS.C * nox * Xc / (1 - Xc) atol = 1e-15
            @test r.H_meltH2 ≈ Emblem.SPECIES_MASS.H2O * nox * Xh / (1 - Xh) atol = 1e-15
            p.phi == 0 && @test Xc == Xh == 0 && o.FeR_bulk ≈ o.FeR_solid
            @test min(o.FeR_solid, p.phi > 0 ? o.FeR_melt : o.FeR_solid) - 1e-12 <= o.FeR_bulk <=
                  max(o.FeR_solid, p.phi > 0 ? o.FeR_melt : o.FeR_solid) + 1e-12
            # Carbon regime follows the side of EMOG; no carbon is its own regime
            fE = point_constants(1e4 * p.P, p.T).logfO2_EMOG
            p.C == 0 && @test o.carbon_regime == Emblem.NO_CARBON
            r.logfO2 < fE - 0.2 && @test !o.carbonate
            r.logfO2 > fE + 0.2 && @test !o.graphite
            @test o.redox_regime != Emblem.REDOX_UNSOLVED
            # Every selectable field carried in Result.extras equals outputs(); the root is unchanged
            sel = Emblem.select_outputs(Emblem._SELECTABLE...)
            x = solve_point(p, src, Settings(extras = sel)).result
            @test x.logfO2 == r.logfO2
            ref = map(Emblem._SELECTABLE) do k
                v = startswith(string(k), "X_") ? o.X_fluid[getfield(Emblem.SP, Symbol(string(k)[3:end]))] : getfield(o, k)
                v isa Enum ? Float64(Integer(v)) : Float64(v)
            end
            same = (isequal(a, b) || isapprox(a, b; rtol = 1e-12) for (k, a, b) in zip(Emblem._SELECTABLE, x.extras, ref)
                    if k !== :solve_us)                               # wall time: run-dependent, checked below
            @test all(same)
            us = x.extras[findfirst(==(:solve_us), Emblem._SELECTABLE)]
            @test isfinite(us) && us > 0 && o.solve_us == sol.solve_us > 0
            # Lean (GPU) profile: same values for the kernel-safe fields
            ks = Emblem.select_outputs(:FeR_solid, :FeR_bulk, :aH2O, :C_fluid, :H_solid, :X_H2O, :XCO2_melt,
                                       :XH2_melt, :carbon_regime)
            g  = solve_point(p, src, Settings(extras = ks), GPUDevice()).result
            c  = solve_point(p, src, Settings(extras = ks)).result
            @test all(isapprox(a, b; rtol = 1e-6, atol = 1e-12) for (a, b) in zip(g.extras, c.extras))
        end
        # A failed solve keeps its status, NaN extras
        bad = merge(solve_point(pt(), src), (result = Emblem.Result{Float64}(),))
        o   = outputs(pt(), bad)
        @test o.redox_regime == Emblem.REDOX_UNSOLVED && isnan(o.dIW) && o.result.status == Emblem.NOT_SOLVED
    end
end

@testset "NAM capacity of a fixed mineralogy (water_capacity(P, T, ::NAMModes))" begin
    W  = water_capacity
    pl = NAMModes(pl = 1.0)
    @test nam_laws(0.1, 800.0).pl == 1e-2 && W(0.1, 800.0, pl) == 1e-2 && W(5.0, 250.0, pl) == 1e-2   # constant
    # Names: slots, MAGEMin aliases (case-insensitive), repeated slots add; the slot vector form agrees
    m = NAMModes(PL = 0.5, plg = 0.4, Qtz = 0.05, opx = 0.05)
    @test m.W[NAM_SLOT.pl] == 0.9 && m.W[NAM_SLOT.coe] == 0.05 && Emblem.nam_slot("fper") == NAM_SLOT.mw
    @test NAMModes(collect(m.W)).W == m.W && m.mask == Emblem.nam_mask(m.W)
    @test_throws ArgumentError NAMModes(aug = 0.1)                 # cpx-type phase: give di/jd/cpxAl
    @test_throws ArgumentError NAMModes(pl = 0.9, ol = 0.2)       # mass fractions over 1
    @test_throws ArgumentError NAMModes(pl = -0.1)
    @test NAMModes(opx = 0.9, opxAl = 0.9, cpxAl = 0.5).W[NAM_SLOT.opxAl] == 0.9   # Al terms: not mass fractions
    @test_throws ArgumentError W(-1.0, 800.0, m)
    @test_throws ArgumentError W(0.1, 0.0, m)
    @test_throws ArgumentError W(NaN, 800.0, m)
    # = the solves' Σ W·law at a = 1 (nam_water, Al-free pv/ppv) for weights in every slot, through the P-T range
    w = [0.03 + 0.01k for k in 1:N_NAM]; w[[NAM_SLOT.opxAl, NAM_SLOT.cpxAl]] .= 0.02; w ./= 1.05sum(w)
    mw = NAMModes(w); r = NAMRecord(mw.W, zero(mw.W), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for (P, T) in ((0.0, 300.0), (0.2, 900.0), (3.0, 1500.0), (18.0, 1900.0), (110.0, 2600.0))
        @test W(P, T, mw) ≈ Emblem.nam_water(r, water_pt(P, T), 1.0, false) rtol = 1e-14
    end
    # Only the weighted laws are evaluated, same values; allocation-free, inferred, differentiable
    @test W(1.0, 1300.0, NAMModes(ol = 0.6, opx = 0.4)) ==
          0.6nam_laws(1.0, 1300.0).ol + 0.4nam_laws(1.0, 1300.0).opx
    @inferred W(0.1, 800.0, m)
    f(P, T, m) = @allocated W(P, T, m)
    f(0.1, 800.0, m); @test f(0.1, 800.0, m) == 0
    g = Emblem.ForwardDiff.gradient(x -> W(x[1], x[2], m), [0.1, 1100.0])
    h = 1e-6
    @test g[1] ≈ (W(0.1 + h, 1100.0, m) - W(0.1 - h, 1100.0, m)) / 2h rtol = 1e-5
    @test W.([0.1, 0.2], [800.0, 900.0], m) == [W(0.1, 800.0, m), W(0.2, 900.0, m)]   # broadcasts over P, T
end
