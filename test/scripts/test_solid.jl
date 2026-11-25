using EMBLEM: fh2o_ps94, bw93_V, mu_h2o, g_ko, ln_ah2o, msh_min, nam_laws, NAM_FIT, AH2O_MAP, KO16, KO17,
              sb24_bulk, um_bulk, excess_O, metal_floor, rasinh_space, isotonic, basalt_fraction, um_database,
              CurveSettings, NAMRecord, FeScan, SolidRecord, N_NAM, NAM_SLOT, fe_curve, water_curve, water_pt,
              deep_capacity, solid_R, point_terms, point_constants, solve_fO2, Settings, Composition, Point, SVector,
              CPUDevice, GPUDevice, CONVERGED, HARZBURGITE, BASALT, OX, MAGEMIN_MASS

@testset "Solid curves" begin

    harz = Composition(HARZBURGITE); bas = Composition(BASALT)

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
        @test exp(water_curve(r, cs.Rsol, cs).lC[end]) ≈ r.um[end].hyd + 0.7wp.L.ol + 0.3wp.L.opx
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
end
