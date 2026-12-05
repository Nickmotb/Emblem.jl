using Emblem: TableSource, Workspace, workspace, solid_record, solid_record!, fe_curve, fe_curve!, water_curve,
              water_curve!, um_refresh, um_refresh!, _solve_point, solve_point, solve_points, solve_points!, PointState,
              Settings, CPUDevice, CONVERGED, NOT_SOLVED, select_outputs, delta_IW, delta_IW!, Result
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Bulk solves" begin

    ts  = synthetic_set(mktempdir()); sp = ts.spec; src = TableSource(ts); cs = sp.cs
    pts, moved = synthetic_points(120)

    @testset "Workspace builders" begin
        ws = Workspace(sp)
        brec, bfe, bwc, bum = (Int[] for _ in 1:4)                            # failing points
        for (k, p) in enumerate(pts[1:40])
            a = solid_record(p, ts); b = solid_record!(ws, p, ts)
            a.scan.f == b.scan.f && a.scan.w == b.scan.w && a.scan.metal == b.scan.metal && a.deep == b.deep &&
                a.um == b.um && a.la == b.la && a.db === b.db || push!(brec, k)
            fe_curve(a.scan).f == fe_curve!(ws, b.scan).f || push!(bfe, k)
            # A new water curve never overwrites the one in use; refresh writes into the other record set
            w1 = water_curve!(ws, nothing, b, cs.Rsol, cs); l1 = copy(w1.lC)
            w2 = water_curve!(ws, w1, b, 0.3, cs)
            w1.lC == l1 && w2.la !== w1.la && w2.lC == water_curve(a, 0.3, cs).lC || push!(bwc, k)
            if !isempty(b.um)
                u0 = copy(b.um); b2 = um_refresh!(ws, b, 0.3, ts)
                b.um == u0 && b2.um !== b.um && b2.um == um_refresh(a, p, 0.3, ts).um || push!(bum, k)
            end
        end
        @test brec == Int[]; @test bfe == Int[]; @test bwc == Int[]; @test bum == Int[]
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

    @testset "ΔIW of a bulk solve: batch, threaded = serial = scalar = the :dIW extra" begin
        s   = Settings(extras = select_outputs(:dIW))
        out = solve_points(pts, src, s)
        q1  = delta_IW(pts, out; ntasks = 1)
        @test isequal(q1, delta_IW(pts, out; ntasks = 4)) && isequal(q1, [delta_IW(p, r) for (p, r) in zip(pts, out)])
        @test isequal(getfield.(q1, :dIW), [r.extras[1] for r in out])
        @test isnan(delta_IW(pts[1:1], [Result{Float64}(s)])[1].dIW)                 # unsolved: NaN ΔIW
        @test_throws DimensionMismatch delta_IW(pts, out[1:end-1])
        delta_IW!(q1, pts, out; ntasks = 1)
        @test (@allocated delta_IW!(q1, pts, out; ntasks = 1)) == 0
    end
end
