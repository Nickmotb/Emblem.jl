using EMBLEM: table_spec, table_arrays, nodes_sb24, nodes_um, grid_P, _write_header, load_tables, pack_deep, pack_um,
              NAMRecord, N_NAM, NAM_SLOT, SVector, TableSource, Workspace, workspace, solid_record, solid_record!,
              fe_curve, fe_curve!, water_curve, water_curve!, um_refresh, um_refresh!, _solve_point, solve_point,
              solve_points, solve_points!, PointState, Settings, Point, Composition, BASALT, table_solid, CPUDevice,
              CONVERGED, NOT_SOLVED, select_outputs

@testset "Bulk solves" begin

    # Synthetic set: non-monotone f (isotonic repair), records varying with R (R passes run), DHMS-capable records
    dir  = mktempdir()
    sp   = table_spec((nP = 4, nT = 4, nX = 3); fe = (nR = 10,), water = (na = 4, nRw = 3, nRu = 3))
    path = joinpath(dir, "bulk"); mkpath(path)
    W(ol, opx) = SVector{N_NAM}(ntuple(k -> k == NAM_SLOT.ol ? ol : k == NAM_SLOT.opx ? opx : k == NAM_SLOT.pv ? 0.1 : 0.0, N_NAM))
    rec(ol, opx, hyd) = NAMRecord(W(ol, opx), W(ol, opx), 4.0, 0.0, 0.0, hyd, 2ol / 140.7 + opx / 100.4,
                                  ol / 140.7 + opx / 100.4, ol + opx)
    f, metal, ok, qfm = table_arrays(path, sp, :fe; write = true)
    deep, um, umok    = table_arrays(path, sp, :water; write = true)
    for s in 1:3, iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X)
        P = grid_P(sp, s)[iP]
        f[:, iX, iT, iP, s] .= -8 .+ 20 .* sp.R .+ 0.1P .- 3 .* (eachindex(sp.R) .== 7)     # dip at node 7
        ok[:, iX, iT, iP, s] .= 1
        qfm[iT, iP, s] = -6 + 0.1P
        for j in eachindex(sp.Rw)
            deep[:, j, iX, iT, iP, s] .= pack_deep(rec(0.6 + 0.1iT / sp.nT - 0.15j / length(sp.Rw), 0.3 + 0.1j / length(sp.Rw), 0.0))
        end
    end
    for iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X), ia in eachindex(sp.la), iR in eachindex(sp.Ru)
        um[:, iR, ia, iX, iT, iP] .= pack_um(rec(0.7, 0.3, 0.01 * iX * (1 + iR) * exp(sp.la[ia])))
        umok[iR, ia, iX, iT, iP] = 1
    end
    _write_header(path, sp, Dict(:fe => nodes_sb24(sp), :water_deep => nodes_sb24(sp), :water_um => nodes_um(sp)))
    ts  = load_tables("bulk"; dir); src = TableSource(ts); cs = sp.cs

    # Reproducible points without a Random dependency (xorshift64, uniform in [0, 1))
    rstate = Ref(0x9e3779b97f4a7c15)
    u()    = (x = rstate[]; x ⊻= x << 13; x ⊻= x >> 7; x ⊻= x << 17; rstate[] = x; (x >> 11) * 2.0^-53)
    pts = map(1:120) do _
        P = (0.5 + 6u(), 7 + 18u(), 25 + 100u())[1 + floor(Int, 3u())]
        Point(P = P, T = 1000 + 2000u(), phi = u() < 0.4 ? 0.0 : 0.1u(),
              Oex = 10.0^(-4 + 2u()) * (u() < 0.5 ? -1 : 1), C = 10.0^(-4 + 1.5u()), H = 10.0^(-3.5 + 2u()),
              solid = table_solid(u()), melt = Composition(BASALT))
    end
    moved = [Point(P = 1.002p.P, T = p.T + 2, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = p.solid, melt = p.melt)
             for p in pts]
    same(a, b) = all(isequal(getfield(a, k), getfield(b, k)) for k in fieldnames(typeof(a)))

    @testset "Workspace builders" begin
        ws = Workspace(sp)
        for p in pts[1:40]
            a = solid_record(p, ts); b = solid_record!(ws, p, ts)
            @test a.scan.f == b.scan.f && a.scan.w == b.scan.w && a.scan.metal == b.scan.metal && a.deep == b.deep &&
                  a.um == b.um && a.la == b.la && a.db === b.db
            @test fe_curve(a.scan).f == fe_curve!(ws, b.scan).f
            # A new water curve never overwrites the one in use; refresh writes into the other record set
            w1 = water_curve!(ws, nothing, b, cs.Rsol, cs); l1 = copy(w1.lC)
            w2 = water_curve!(ws, w1, b, 0.3, cs)
            @test w1.lC == l1 && w2.la !== w1.la && w2.lC == water_curve(a, 0.3, cs).lC
            if !isempty(b.um)
                u0 = copy(b.um); b2 = um_refresh!(ws, b, 0.3, ts)
                @test b.um == u0 && b2.um !== b.um && b2.um == um_refresh(a, p, 0.3, ts).um
            end
        end
        @test count(p -> !issorted(solid_record(p, ts).scan.f), pts) > 0             # isotonic path exercised
        # Public solve_point: each call has its own curves
        o1 = solve_point(pts[1], src); c1 = copy(o1.curves.water.lC); solve_point(pts[2], src)
        @test o1.curves.water.lC == c1
    end

    @testset "Threaded = serial, cold and seeded" begin
        for s in (Settings(), Settings(extras = select_outputs(:dFMQ, :aH2O, :H_solid, :carbon_regime)))
            ref = [solve_point(p, src, s) for p in pts]
            @test count(o -> o.result.status == CONVERGED, ref) >= 110
            @test count(o -> o.R != cs.Rsol, ref) > 0                                 # R passes ran
            for (nt, ch) in ((1, 0), (2, 0), (4, 1), (Threads.nthreads(), 7))
                out = solve_points(pts, src, s; ntasks = nt, chunk = ch)
                @test all(same(a, b.result) for (a, b) in zip(out, ref))
            end
            # Next step seeded from the state of the first: = solve_point(q, src, s, dev, prev)
            st  = [PointState{Float64}(s) for _ in pts]
            out = solve_points(pts, src, s; state = st)
            @test all(same(st[i].result, ref[i].result) && st[i].R == ref[i].R for i in eachindex(pts))
            prev = copy(st)
            out2 = solve_points!(similar(out), moved, src, s; state = st)
            ref2 = [solve_point(q, src, s, CPUDevice(), prev[i]) for (i, q) in enumerate(moved)]
            @test all(same(a, b.result) for (a, b) in zip(out2, ref2))
            @test all(st[i].R == ref2[i].R && same(st[i].inner, ref2[i].inner) for i in eachindex(pts))
        end
    end

    @testset "No allocations per point" begin
        s  = Settings(); ws = workspace(src)
        cold(p) = _solve_point(ws, p, src, s, CPUDevice()).result
        seed(p, q) = PointState(_solve_point(ws, p, src, s, CPUDevice(), q))
        foreach(cold, pts); q = [PointState(_solve_point(ws, p, src, s, CPUDevice())) for p in pts]
        foreach(i -> seed(moved[i], q[i]), eachindex(pts))
        @test maximum(p -> (@allocated cold(p)), pts) == 0
        @test maximum(i -> (@allocated seed(moved[i], q[i])), eachindex(pts)) == 0
        # A bulk call allocates per task, not per point
        o = solve_points(pts, src, s; ntasks = 1); big = repeat(pts, 10); ob = solve_points(big, src, s; ntasks = 1)
        a1 = @allocated solve_points!(o, pts, src, s; ntasks = 1)
        a2 = @allocated solve_points!(ob, big, src, s; ntasks = 1)
        @test a2 - a1 < 1024
        @static if RUN_JET
            JET.@test_opt _solve_point(ws, pts[1], src, s, CPUDevice())
            JET.@test_opt _solve_point(ws, moved[1], src, s, CPUDevice(), q[1])
        end
    end

    @testset "PointState" begin
        for F in (Float64, Float32), s in (Settings{F}(), Settings{F}(extras = select_outputs(:aH2O, :dFMQ)))
            @test isbits(PointState{F}(s))
        end
        @test PointState{Float64}().result.status == NOT_SOLVED
    end
end
