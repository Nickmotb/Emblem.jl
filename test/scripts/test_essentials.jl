# CI essentials: the paths StagYY and the C library use, on synthetic tables (no MAGEMin, no gen/ sets). The laws and
# the term-mode solve (test_laws.jl, test_solver.jl) run locally.
using Emblem, Test
using Emblem: TableSource, Settings, CPUDevice, CONVERGED, OVER_BUDGET, UNDER_BUDGET, Status, PointState, workspace,
              _solve_point, solve_points, solve_points!, solve_point, solve_at_fO2, outputs, report, Fix, Point,
              Composition, SVector, BASALT, N_OXIDES, table_solid, solid_record, solid_record!, grid_P, grid_T,
              table_arrays, _read_header, _write_header, nodes_sb24, load_tables, delta_IW, solid_position,
              water_capacity, exotic_names
@isdefined(synthetic_set) || include("synthetic_set.jl")
@isdefined(fake_slice!) || include("exotic_fixture.jl")

# --- The solid's Fe³⁺/ΣFe at a solve's root (for capacities without a solve)
function root_R(sol)
    q  = sol.point
    tm = Emblem.point_terms(q, Emblem.point_constants(q.P * Emblem.GPA_TO_BAR, q.T), Settings(), sol.curves.fe,
                            sol.curves.water, sol.fix)
    return Emblem.solid_R(sol.record.scan, tm.iron_solid, sol.result.logfO2)
end
fields(r) = ntuple(i -> getfield(r, i), fieldcount(typeof(r)) - 1)       # a Result's values (extras last, skipped)
Osum(r) = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2

@testset "Essentials" begin
    dir = mktempdir()
    ts  = synthetic_set(dir); sp = ts.spec; src = TableSource(ts); s = Settings()
    pts, moved = synthetic_points(60)
    ref = [solve_point(p, src, s) for p in pts]

    @testset "Tables: exact at nodes, linear between, capacity = the solve's" begin
        bas = Composition(BASALT)
        q(P, T) = Point(P = P, T = T, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0, solid = table_solid(0.0), melt = bas)
        P1, P2, T = grid_P(sp, 2)[1], grid_P(sp, 2)[2], grid_T(sp, 2)[3]
        fP(P) = -8 .+ 20 .* sp.R .+ 0.1P .- 3 .* (eachindex(sp.R) .== 7)      # synthetic_set's f
        @test solid_record(q(P2, T), ts).scan.f ≈ fP(P2) && solid_record(q((P1 + P2) / 2, T), ts).scan.f ≈ fP((P1 + P2) / 2)
        bad = 0
        for (P, T, xs, xm) in ((3.0, 1500.0, 0.0, 1.0), (3.0, 1500.0, 0.7, 0.4), (15.0, 1800.0, 0.3, 1.0), (5.5, 1700.0, 0.3, 1.0))
            a = solve_point(Point(P = P, T = T, phi = 0.05, Oex = 1e-4, C = 1e-3, H = 2e-2, solid = table_solid(xs),
                                  melt = table_solid(xm)), src)
            w = water_capacity(P, T, xs, xm, root_R(a), src)
            bad += !(a.result.status == CONVERGED && w.solid == a.result.Csat_solid && w.melt == a.result.Csat_melt)
        end
        @test bad == 0
        report(devnull, ref[1])
    end

    @testset "Bulk: threaded = serial, seeded = scalar, no allocations" begin
        @test count(o -> o.result.status == CONVERGED, ref) >= 0.9length(pts)
        out = solve_points(pts, src, s; ntasks = 4, chunk = 1)
        @test all(same(a, b.result) for (a, b) in zip(out, ref))
        st = [PointState{Float64}(s) for _ in pts]
        solve_points(pts, src, s; state = st); prev = copy(st)
        out2 = solve_points!(similar(out), moved, src, s; state = st, ntasks = 4)
        @test all(same(a, solve_point(q, src, s, CPUDevice(), prev[i]).result) for (i, (a, q)) in enumerate(zip(out2, moved)))
        ws = workspace(src)
        cold(p) = _solve_point(ws, p, src, s, CPUDevice()).result
        seed(p, q) = PointState(_solve_point(ws, p, src, s, CPUDevice(), q))
        foreach(cold, pts); foreach(i -> seed(moved[i], prev[i]), eachindex(pts))
        # Forced --check-bounds=yes (Pkg.test's default) leaves allocations in the solve (0 B by default; CI runs auto)
        nb = Base.JLOptions().check_bounds == 1
        @test maximum(p -> (@allocated cold(p)), pts) == 0 skip = nb
        @test maximum(i -> (@allocated seed(moved[i], prev[i])), eachindex(pts)) == 0 skip = nb
        @static if @isdefined(RUN_JET) && RUN_JET
            JET.@test_opt target_modules = (Emblem,) _solve_point(ws, pts[1], src, s, CPUDevice())
        end
        @test isequal(delta_IW(pts, out; ntasks = 1), delta_IW(pts, out; ntasks = 4))
    end

    @testset "Imposed fO2 and Fix(): round trips with the closed solve" begin
        n = 0; bad = 0
        for (p, o) in zip(pts[1:12], ref[1:12])
            o.result.status == CONVERGED || continue
            n += 1
            fx = solve_at_fO2(p, src, s, o.result.logfO2)
            bad += !(fx.result.status == CONVERGED && fx.result.logfO2 == o.result.logfO2 &&
                     abs(fx.Oex - p.Oex) <= 1e-2 * (abs(p.Oex) + p.C + p.H) &&
                     isapprox(Osum(fx.result), fx.Oex; rtol = 1e-10, atol = 1e-15))
        end
        @test bad == 0 && n >= 8
        k = findfirst(o -> o.result.status == CONVERGED, ref)
        @test isequal(solve_point(pts[k], src, s; fix = Fix()).result, ref[k].result)
    end

    @testset "Exotic slices (synthetic)" begin
        dx = mktempdir(); synthetic_set(dx); path = joinpath(dx, "bulk")
        function add_carb!(path)                                                # no buffer (NaN): slices copy it
            sp0, pr = _read_header(path)
            table_arrays(path, sp0, :carb; write = true)[1] .= NaN
            _write_header(path, sp0, merge(pr, Dict(:carb => nodes_sb24(sp0))))
            return nothing
        end
        add_carb!(path)
        fake_slice!(path, "crustx", FAN_T, 2, :ume); fake_slice!(path, "kreepx", KREEP_T, 3, :mbe)
        se, none = TableSource("bulk"; dir = dx, exotic = :all), TableSource("bulk"; dir = dx)
        sc = TableSource(load_tables("crustx"; dir = joinpath(path, "exotic")))   # the slice alone
        te = se.ts; cs = Emblem.settings(se); ws, wl, wc = workspace(se), workspace(none), workspace(sc)
        pt(c, P, T; m = table_solid(1.0)) = Point(P = P, T = T, phi = 0.02, Oex = 1e-4, C = 5e-4, H = 2e-3, solid = c, melt = m)
        PT = ((0.5, 1300.0), (3.0, 1500.0), (9.7, 1800.0), (15.0, 1900.0))
        @test exotic_names(se) == ["crustx", "kreepx"]
        # Position: round trip of the fractions
        err = maximum(Iterators.product((0.0, 0.4, 1.0), (0.0, 0.3), (0.0, 0.5))) do (x, y1, y2)
            _, _, ye = solid_position(table_solid(x, (y1, y2), se), te)
            max(abs(ye[1] - y1), abs(ye[2] - y2))
        end
        @test err < 1e-11
        # No exotic material: bitwise the set without slices; all exotic: bitwise the slice alone
        @test all(fields(solve_point(pt(table_solid(x, cs), P, T), se).result) ===
                  fields(solve_point(pt(table_solid(x, cs), P, T), none).result) for (P, T) in PT, x in (0.0, 0.3, 0.8))
        e1 = Composition(SVector{N_OXIDES,Float64}(te.exotic[1].spec.cs.em0))
        @test all(fields(solve_point(pt(table_solid(0.37, (crustx = 1.0,), se), P, T), se).result) ===
                  fields(solve_point(pt(e1, P, T), sc).result) for (P, T) in PT)
        # In between: records linear in the fractions
        y = (0.3, 0.25); s2 = TableSource(te.exotic[2])
        e2 = Composition(SVector{N_OXIDES,Float64}(te.exotic[2].spec.cs.em0))
        @test all(PT) do (P, T)
            ra = solid_record!(ws, pt(table_solid(0.8, y, se), P, T), te)
            fl = solid_record!(wl, pt(table_solid(0.8, cs), P, T), none.ts).scan.f
            f1 = solid_record!(wc, pt(e1, P, T), sc.ts).scan.f
            f2 = solid_record!(workspace(s2), pt(e2, P, T), s2.ts).scan.f
            isapprox(ra.scan.f, (1 - sum(y)) * fl + y[1] * f1 + y[2] * f2; rtol = 1e-10)
        end
        # Solves along y: converged, Csat = water_capacity at the root
        bad = 0
        for (P, T) in PT[1:3], t in (0.0, 0.5, 1.0)
            sol = solve_point(pt(table_solid(0.2, (0.7t, 0.3t), se), P, T; m = table_solid(0.9, (0.1t, 0.0), se)), se)
            sol.result.status == CONVERGED || (bad += 1; continue)
            c = water_capacity(P, T, 0.2, 0.9, root_R(sol), se; y_solid = (0.7t, 0.3t), y_melt = (0.1t, 0.0))
            bad += !(c.solid == sol.result.Csat_solid && c.melt == sol.result.Csat_melt)
        end
        @test bad == 0
        ps = [pt(table_solid(x, (yy, 0.1), se), P, T) for (P, T) in PT for x in (0.1, 0.7) for yy in (0.0, 0.4, 0.9)]
        a, b = solve_points(ps, se; ntasks = 1), solve_points(ps, se; ntasks = 4)
        @test all(k -> fields(a[k]) === fields(b[k]), eachindex(ps))
    end

    @testset "Robustness: random and extreme inputs" begin
        rstate = Ref(0x2545f4914f6cdd1d)
        u() = (x = rstate[]; x ⊻= x << 13; x ⊻= x >> 7; x ⊻= x << 17; rstate[] = x; (x >> 11) * 2.0^-53)
        lg(lo, hi) = 10.0^(lo + (hi - lo) * u())
        pt(; P = 10.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 1e-2, x = 0.2) =
            Point(P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = table_solid(x), melt = Composition(BASALT))
        ps = [pt(P = 200u(), T = 300 + 4700u(), phi = u() < 0.4 ? 0.0 : 0.5u(),
                 Oex = (u() < 0.1 ? 0.0 : lg(-12, -1.5)) * (u() < 0.5 ? -1 : 1),
                 C = u() < 0.15 ? 0.0 : lg(-12, -1.5), H = u() < 0.15 ? 0.0 : lg(-12, -1), x = u() < 0.1 ? round(u()) : u())
              for _ in 1:120]
        append!(ps, [pt(C = 0.0, H = 0.0), pt(phi = 0.99), pt(Oex = 0.5), pt(Oex = -0.5), pt(P = 0.0), pt(P = 300.0),
                     pt(T = 298.15), pt(T = 6000.0), pt(x = 0.0), pt(x = 1.0)])
        bad = Any[]
        for p in ps
            o = try solve_point(p, src, s) catch err; push!(bad, (p, err)); continue end
            r = o.result
            r.status isa Status || push!(bad, (p, r.status))
            r.status in (OVER_BUDGET, UNDER_BUDGET) && r.logfO2 != (r.status == OVER_BUDGET ? s.logfO2_hi : s.logfO2_lo) &&
                push!(bad, (p, :bound))
            r.status == CONVERGED || continue
            isapprox(r.C_graphite + r.C_carbonate + r.C_melt + r.C_fluid, p.C; rtol = 1e-10, atol = 1e-14) || push!(bad, (p, :C))
            isapprox(r.H_solid + r.H_melt + r.H_meltH2 + r.H_fluid, p.H; rtol = 1e-10, atol = 1e-14) || push!(bad, (p, :H))
            if !isapprox(Osum(r), p.Oex; atol = 1e-8 + 1e-8abs(p.Oex))           # O closes to f_tol × the demand slope
                d = 1e-6; sl = abs(solve_at_fO2(p, src, s, r.logfO2 + d).Oex - solve_at_fO2(p, src, s, r.logfO2 - d).Oex) / 2d
                abs(Osum(r) - p.Oex) <= 1e-8 + 1e-8abs(p.Oex) + 2s.f_tol * sl || push!(bad, (p, :O))
            end
        end
        isempty(bad) || @info "Robustness: $(length(bad)) of $(length(ps))" first = first(bad)
        @test isempty(bad)
        refused(k, v) = try pt(; (k => v,)...); false catch e; e isa ArgumentError end
        @test all(refused(k, v) for (k, v) in ((:P, NaN), (:P, -1.0), (:T, 0.0), (:phi, 1.5), (:Oex, Inf), (:C, -1e-3), (:H, NaN)))
    end
end
