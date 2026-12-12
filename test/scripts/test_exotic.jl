# Exotic compositional slices: a table set's line plus one-node P-T slices (crust, KREEP, ...), mixed linearly by the
# solid's fractions in them. Synthetic slices (one X column of :coarse under an off-line composition) test the mixing
# without MAGEMin: position round trip, bitwise line behaviour, exact slice behaviour at y = 1, linear records in between,
# capacities, the GPU host stage, allocations, the set's header and clearing.
using Emblem, Test
using Emblem: solid_position, NOEXO, MAX_EXOTIC, EXO_TOL, _slice_spec, _with_exotic, table_arrays, _write_header,
              _read_header, nodes_sb24, nodes_um, WATER_FORMAT, workspace, solid_record!, _top_capacity, deep_record,
              _um_top, top_capacity, water_pt, deep_weight, laws_needed, _record, _refresh, GPUBatch, _stage!, _slot_csat,
              PointState, CONVERGED, load_tables, TableSet, N_OXIDES

include("exotic_fixture.jl")                                         # FAN_T, KREEP_T, fake_slice!, fake_edges!

pt(c, P, T; m = table_solid(1.0)) = Point(P = P, T = T, phi = 0.02, Oex = 1e-4, C = 5e-4, H = 2e-3, solid = c, melt = m)
fields(r) = ntuple(i -> getfield(r, i), fieldcount(typeof(r)) - 1)       # a Result's values (extras last, skipped)

@testset "Exotic slices" begin
    dir = mktempdir()
    cp(joinpath(Emblem.GEN_DIR, "coarse"), joinpath(dir, "coarse"))
    path = joinpath(dir, "coarse")
    fake_slice!(path, "crustx", FAN_T, 2, :ume)                       # x = 0.5 column (ume records)
    fake_slice!(path, "kreepx", KREEP_T, 3, :mbe)                     # x = 1 column (mbe records)
    src  = TableSource("coarse"; dir, exotic = :all); line = TableSource(:coarse)
    ts   = src.ts; cs = Emblem.settings(src)
    sc   = TableSource(load_tables("crustx"; dir = joinpath(path, "exotic")))   # the slice alone
    ws, wl, wc = workspace(src), workspace(line), workspace(sc)

    @testset "Set: header, slices, names" begin
        @test exotic_names(src) == ["crustx", "kreepx"] && length(ts.exotic) == 2
        @test all(e -> e.spec.X == [0.0] && e.spec.R == ts.spec.R && e.spec.la == ts.spec.la, ts.exotic)
        @test ts.exotic[1].spec.cs.um_db === :ume && ts.exotic[2].spec.cs.um_db === :mbe
        @test list_tables(; dir)[1].exotic == "crustx,kreepx"
        @test isempty(line.ts.exotic) && exotic_names(line) == String[]
    end

    @testset "Position: round trip, none on the line, sum ≤ 1" begin
        r = 1; rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
        err = 0.0; nbad = 0
        for _ in 1:500
            x = rnd(); y1 = rnd() < 0.2 ? 0.0 : rnd(); y2 = rnd() < 0.3 ? 0.0 : rnd() * (1 - y1)
            db, p, ye = solid_position(table_solid(x, (y1, y2), src), ts)
            pl = Emblem.um_database(table_solid(x, cs), cs)[2]          # the line point's own projection
            err = max(err, abs(ye[1] - y1), abs(ye[2] - y2), (1 - y1 - y2) * abs(p - pl))   # x: through the line share
            nbad += !(ye[3] == ye[4] == 0 && sum(ye) <= 1 + 1e-12)
        end
        @test err < 1e-11 && nbad == 0
        @test all(x -> (c = table_solid(x, cs); solid_position(c, ts) === (Emblem.um_database(c, cs)..., NOEXO)),
                  (0.0, 0.2, 0.5, 0.65, 1.0))                         # on the line: the line's own lookup, bitwise
        @test solid_position(table_solid(0.3, (crustx = 1.0,), src), ts)[3][1] == 1.0
        @test table_solid(0.4, (kreepx = 0.25,), src).w == table_solid(0.4, (0.0, 0.25), src).w
        @test_throws ArgumentError table_solid(0.4, (crustx = 0.7, kreepx = 0.5), src)
        @test_throws ArgumentError table_solid(0.4, (foo = 0.1,), src)
        @test_throws ArgumentError table_solid(0.4, (0.1, 0.1, 0.2), src)   # beyond the set's slices
        c = table_solid(0.4, (0.3, 0.2), src)
        solid_position(c, ts); @test (@allocated solid_position(c, ts)) == 0
        @inferred solid_position(c, ts)
    end

    @testset "Presets" begin
        @test keys(EXOTIC_PRESETS) == (:crust, :fan, :kreep, :ttg) && all(v -> v.db === :mbe && length(v.comp) == N_OXIDES, EXOTIC_PRESETS)
        f = Emblem._exotic_fields((:crust, :fan, :kreep, :ttg))
        @test keys(f) == (:crust, :fan, :kreep, :ttg) && sum(f.fan[1]) ≈ 1 && f.fan[2] === :mbe && isnan(f.fan[3])
        d4 = mktempdir(); cp(joinpath(Emblem.GEN_DIR, "coarse"), joinpath(d4, "coarse"))   # all four in one set:
        for (n, v) in pairs(f)                                                                 # told apart (load
            fake_slice!(joinpath(d4, "coarse"), string(n), collect(v[1]), 2, :mbe)            # checks), mixtures
        end                                                                                    # recovered
        s4 = TableSource("coarse"; dir = d4, exotic = :all); y4 = (0.1, 0.2, 0.15, 0.25)
        @test exotic_names(s4) == ["crust", "fan", "kreep", "ttg"] &&
              all(abs.(solid_position(table_solid(0.4, y4, s4), s4.ts)[3] .- y4) .< 1e-10)
        g = Emblem._exotic_fields((k = (comp = :fan, h2o_excess = 5.0, db = :ume), m = FAN_T))
        @test g.k[1] == f.fan[1] && g.k[2] === :ume && g.k[3] == 5.0 && g.m[2] === :mbe
        @test_throws ArgumentError Emblem._exotic_fields((:nope,))
        @test_throws ArgumentError Emblem._exotic_fields((k = (comp = :nope,),))
    end

    @testset "Load: the slices chosen are the dimensions" begin
        sub, none = TableSource("coarse"; dir, exotic = [:kreepx]), TableSource("coarse"; dir, exotic = ())
        @test exotic_names(sub) == ["kreepx"] && exotic_names(none) == String[] && exotic_names(src) == ["crustx", "kreepx"]
        @test exotic_names(TableSource("coarse"; dir, exotic = ["kreepx", "crustx"])) == ["crustx", "kreepx"]  # set order
        @test_throws ArgumentError TableSource("coarse"; dir, exotic = [:nope])
        @test_throws ArgumentError TableSource("coarse"; dir, exotic = [:crustx, :crustx])
        @test_throws ArgumentError TableSource("coarse"; dir, span_tol = -1.0)
        @test_throws ArgumentError table_solid(0.3, (crustx = 0.1,), sub)    # not loaded: no dimension
        bad = Int[]                                                   # subset = full set at the same y; none = the line
        for (k, (P, T)) in enumerate(((0.5, 1300.0), (5.5, 1600.0), (15.0, 1900.0)))
            a = solid_record!(workspace(sub), pt(table_solid(0.4, (kreepx = 0.3,), sub), P, T), sub.ts)
            b = solid_record!(ws, pt(table_solid(0.4, (kreepx = 0.3,), src), P, T), ts)
            c = fields(solve_point(pt(table_solid(0.4, cs), P, T), none).result)
            (a.scan.f == b.scan.f && a.deep == b.deep && a.um == b.um && a.y[1] == b.y[2] &&
             c === fields(solve_point(pt(table_solid(0.4, cs), P, T), line).result)) || push!(bad, k)
        end
        @test bad == Int[]
        @test Emblem._mapped_bytes(none.ts) < Emblem._mapped_bytes(sub.ts) < Emblem._mapped_bytes(ts)
        txt = sprint(show, MIME"text/plain"(), sub)
        @test occursin("kreepx", txt) && occursin("not loaded  crustx", txt) && occursin("dimensions  x + 1", txt)
        @test sprint(show, src) == "TableSource(\"coarse\": line + crustx, kreepx)"
    end

    @testset "Span: a composition the set does not hold throws" begin
        sub = TableSource("coarse"; dir, exotic = [:kreepx])
        fan = Emblem.SVector{N_OXIDES,Float64}(FAN_T ./ sum(FAN_T))
        c5  = Composition(0.95 * table_solid(0.3, cs).w + 0.05 * fan)  # 5 % FAN: in src, not in sub or the line
        @test solid_position(c5, ts)[3][1] ≈ 0.05 atol = 1e-10
        @test_throws ArgumentError solid_position(c5, sub.ts)
        @test_throws ArgumentError solid_position(c5, line.ts)
        @test_throws ArgumentError solve_point(pt(c5, 3.0, 1500.0), sub)
        sol = @test_logs (:warn, r"composition lies") solve_points([pt(c5, 3.0, 1500.0), pt(table_solid(0.3, cs), 3.0, 1500.0)],
                                                                   sub)   # bulk: that point only, reported
        @test sol[1].status != CONVERGED && sol[2].status == CONVERGED
        @test_throws ArgumentError solid_position(Composition(max.(1.05 * Emblem.SVector(cs.em1) - 0.05 * Emblem.SVector(cs.em0), 0.0)), line.ts)
        loose = TableSource("coarse"; dir, exotic = [:kreepx], span_tol = 0.05)
        @test solid_position(c5, loose.ts)[1] in (:ume, :mbe)       # within a looser tolerance: projected
        msg = try solid_position(c5, sub.ts); "" catch e; sprint(showerror, e) end
        @test occursin("LiveSource", msg) && occursin("kreepx", msg) && occursin("add_slices", msg)
    end

    PT = ((0.5, 1300.0), (3.0, 1500.0), (5.5, 1600.0), (9.7, 1800.0), (15.0, 1900.0), (40.0, 2300.0))

    @testset "No exotic material: bitwise the set without slices" begin
        bad = Tuple{Int,Float64}[]
        for (k, (P, T)) in enumerate(PT), x in (0.0, 0.3, 0.8)
            p = pt(table_solid(x, cs), P, T)
            (fields(solve_point(p, src).result) === fields(solve_point(p, line).result) &&
             water_capacity(P, T, x, 1.0, 0.02, src) === water_capacity(P, T, x, 1.0, 0.02, line)) || push!(bad, (k, x))
        end
        @test bad == Tuple{Int,Float64}[]
    end

    @testset "All exotic: bitwise the slice alone" begin
        bad = Int[]
        for (k, (P, T)) in enumerate(PT)
            p = pt(table_solid(0.37, (crustx = 1.0,), src), P, T)
            q = pt(Composition(Emblem.SVector{N_OXIDES,Float64}(ts.exotic[1].spec.cs.em0)), P, T)
            ra, rb = solid_record!(ws, p, ts), solid_record!(wc, q, sc.ts)
            (fields(solve_point(p, src).result) === fields(solve_point(q, sc).result) && ra.scan.f == rb.scan.f &&
             ra.scan.metal == rb.scan.metal && ra.deep == rb.deep && ra.um == rb.um &&
             deep_weight(ra, cs) == deep_weight(rb, cs)) || push!(bad, k)
        end
        @test bad == Int[]
    end

    @testset "In between: records linear in the fractions" begin
        y = (0.3, 0.25)
        bad = Dict(k => Tuple{Int,Float64}[] for k in (:y, :f, :metal, :deep, :wd, :um, :emog))
        for (i, (P, T)) in enumerate(PT), x in (0.1, 0.8)
            ra = solid_record!(ws, pt(table_solid(x, y, src), P, T), ts)
            l  = solid_record!(wl, pt(table_solid(x, cs), P, T), line.ts)
            e1 = solid_record!(workspace(sc), pt(Composition(Emblem.SVector{N_OXIDES,Float64}(ts.exotic[1].spec.cs.em0)), P, T), sc.ts)
            s2 = TableSource(ts.exotic[2])
            e2 = solid_record!(workspace(s2), pt(Composition(Emblem.SVector{N_OXIDES,Float64}(ts.exotic[2].spec.cs.em0)), P, T), s2.ts)
            mix(f) = (1 - sum(y)) * f(l) + y[1] * f(e1) + y[2] * f(e2)
            chk(k, ok) = ok || push!(bad[k], (i, x))
            chk(:y, isapprox(ra.y[1], y[1]; atol = 1e-12) && isapprox(ra.y[2], y[2]; atol = 1e-12))
            chk(:f, isapprox(ra.scan.f, mix(r -> r.scan.f); rtol = 1e-10))
            chk(:metal, isapprox(ra.scan.metal, mix(r -> r.scan.metal); rtol = 1e-10, atol = 1e-14))
            wds = (deep_weight(l, cs), deep_weight(e1, cs), deep_weight(e2, cs))   # each part's own records filled
            all(>(0), wds) && chk(:deep, all(j -> ra.deep[j].W ≈ mix(r -> r.deep[j].W) && ra.deep[j].nM ≈ mix(r -> r.deep[j].nM),
                                             eachindex(ra.deep)))
            wd = (1 - sum(y)) * deep_weight(l.db, P, cs) + y[1] * deep_weight(:ume, P, cs) + y[2] * deep_weight(:mbe, P, cs)
            chk(:wd, isapprox(deep_weight(ra, cs), wd; atol = 1e-12))
            all(<(1), wds) && chk(:um, all(k -> isapprox(ra.um[k].W, mix(r -> r.um[k].W); rtol = 1e-10, atol = 1e-14),
                                           eachindex(ra.um)))       # buffered records (at Rsol): linear too
            isnan(ra.scan.emog) || chk(:emog, isapprox(ra.scan.emog, mix(r -> r.scan.emog); rtol = 1e-10))
        end
        @test bad[:y] == bad[:f] == bad[:metal] == Tuple{Int,Float64}[]
        @test bad[:deep] == bad[:wd] == bad[:um] == bad[:emog] == Tuple{Int,Float64}[]
    end

    @testset "Solves along y: converged, continuous, Csat = water_capacity at the root" begin
        nconv = 0; jump = 0.0; bad = Tuple{Int,Float64,Float64}[]
        for (k, (P, T)) in enumerate(PT[1:4]), x in (0.2, 0.9)
            prev = nothing
            for t in range(0, 1, length = 11)
                y = (0.7t, 0.3t)
                p = pt(table_solid(x, y, src), P, T; m = table_solid(0.9, (0.1t, 0.0), src))
                sol = solve_point(p, src)
                r = sol.result
                nconv += r.status == CONVERGED
                prev === nothing || (jump = max(jump, abs(r.logfO2 - prev)))
                prev = r.logfO2
                r.status == CONVERGED || continue
                Rs = Emblem.solid_R(sol.record.scan, Emblem.point_terms(sol.point, Emblem.point_constants(P * Emblem.GPA_TO_BAR, T),
                                    Settings(), sol.curves.fe, sol.curves.water, sol.fix).iron_solid, r.logfO2)
                c = water_capacity(P, T, x, 0.9, Rs, src; y_solid = y, y_melt = (0.1t, 0.0))
                c.solid == r.Csat_solid && c.melt == r.Csat_melt || push!(bad, (k, x, t))
            end
        end
        @test nconv == 4 * 2 * 11 && bad == Tuple{Int,Float64,Float64}[]
        @test jump < 1.0                                              # no jumps along y (log10 fO2 per 0.1 step)
    end

    @testset "Capacity at Fe³⁺/ΣFe: _top_capacity = record path, bitwise" begin
        bad = Tuple{Int,Float64}[]
        for (k, (P, T)) in enumerate(PT), R in (-0.5, 0.0, 0.01, 0.05, 0.3)
            p   = pt(table_solid(0.6, (0.2, 0.35), src), P, T)
            rec = solid_record!(ws, p, ts)
            um  = _um_top(ws, rec, p, R, src)
            ref = top_capacity(rec, um, R, cs, water_pt(P, T, laws_needed(rec, cs, um)))
            _top_capacity(workspace(src), p, R, ts) === ref || push!(bad, (k, R))
        end
        @test bad == Tuple{Int,Float64}[]
        p = pt(table_solid(0.6, (0.2, 0.35), src), 3.0, 1500.0)
        _top_capacity(ws, p, 0.02, ts); solid_record!(ws, p, ts)
        @test (@allocated _top_capacity(ws, p, 0.02, ts)) == 0 && (@allocated solid_record!(ws, p, ts)) == 0
    end

    @testset "GPU host stage: Csat at the root = CPU, bitwise" begin
        s  = Settings()
        ps = [pt(table_solid(x, (y1, 0.5 - y1), src), P, T) for (P, T) in PT for x in (0.3,) for y1 in (0.0, 0.2, 0.5)]
        hb = GPUBatch(Float64, Float64, s, ts.spec, length(ps))
        ws2 = workspace(src)
        bad = Int[]
        for (k, p) in enumerate(ps)
            _stage!(hb, k, ws, k, p, src, s, nothing)
            rec = _refresh(ws2, _record(ws2, p, src), p, hb.R[k], src)
            ok = hb.st[k] == Emblem._exo_stencil(ts, rec.p, rec.y) && hb.wde[k] == deep_weight(rec, cs) &&
                 all((-0.4, 0.0, 0.01, 0.07, 0.45)) do R
                hb.Rs[k] = R
                _slot_csat(hb, k, ts) === top_capacity(rec, _um_top(ws2, rec, p, R, src), R, cs, water_pt(rec.P, rec.T))
            end
            ok || push!(bad, k)
        end
        @test bad == Int[]
    end

    @testset "Bulk: threaded = serial with exotic cells" begin
        ps = [pt(table_solid(x, (y, 0.1), src), P, T) for (P, T) in PT for x in (0.1, 0.7) for y in (0.0, 0.4, 0.9)]
        a = solve_points(ps, src; ntasks = 1); b = solve_points(ps, src; ntasks = 4)
        @test all(k -> fields(a[k]) === fields(b[k]), eachindex(ps))
    end

    if isdefined(Main, :RUN_JET) && Main.RUN_JET                       # the suite's JET pass: exotic records stay static
        @testset "JET: solve of an exotic point" begin
            pe = pt(table_solid(0.6, (0.2, 0.35), src), 3.0, 1500.0)
            @eval JET.@test_opt target_modules = (Emblem,) Emblem._solve_point($ws, $pe, $src, Settings(), Emblem.CPUDevice())
        end
    end

    @testset "Edge slices: stencil exact in composition, records its mix, levels managed" begin
        d2 = mktempdir(); p2 = joinpath(d2, "coarse"); cp(path, p2)
        fake_edges!(p2, "crustx", (0.3, 0.7)); fake_edges!(p2, "kreepx", (0.5,); from = "auto")
        se = TableSource("coarse"; dir = d2, exotic = :all); te = se.ts; we = workspace(se)
        sv = TableSource("coarse"; dir = d2, exotic = :all, edges = false); wv = workspace(sv)
        db(i) = te.nodes[i].spec.cs.um_db
        @test te.edges[1].t == [0.3, 0.7] && te.edges[2].t == [0.5] && length(te.nodes) == 8 && isempty(sv.ts.edges[1].t)
        @test db.(te.edges[1].a) == [:ume, :ume] && db.(te.edges[1].b) == [:mbe, :ume] && db.(te.edges[2].b) == [:mbe]
        @test te.nodes[te.edges[1].a[1]].spec.cs.h2o_excess[1] ≈ 0.7cs.h2o_excess[1] + 0.3ts.exotic[1].spec.cs.h2o_excess[1]
        @test list_tables(; dir = d2)[1].exotic == "crustx[2],kreepx[1]"
        @test occursin("edges y = 0.3 (ume/mbe), 0.7 (ume/ume), manual", sprint(show, MIME"text/plain"(), se))
        bad = 0                                                       # weights ≥ 0, sum 1, mix = the solid placed
        for x in (0.0, 0.2, 0.5, 0.9, 1.0), y in ((0.1, 0.0), (0.3, 0.0), (0.5, 0.0), (0.2, 0.3), (0.0, 0.5), (0.6, 0.4), (0.0, 0.9))
            _, p, ye = solid_position(table_solid(x, y, se), te); st = Emblem._exo_stencil(te, p, ye)
            c = (1 - sum(ye)) * table_solid(p, cs).w + ye[1] * Emblem._slice_comp(te.exotic[1]) + ye[2] * Emblem._slice_comp(te.exotic[2])
            v = st.wl * table_solid(p, cs).w
            for m in 1:Emblem.N_STENCIL
                st.w[m] > 0 && (v += st.w[m] * Emblem._slice_comp(te.nodes[st.i[m]]))
            end
            bad += !(st.wl >= 0 && all(>=(0), st.w) && abs(st.wl + sum(st.w) - 1) < 1e-12 && maximum(abs, v - c) < 1e-12)
        end
        @test bad == 0
        bad = Tuple{Int,Float64,Float64}[]                            # at em0 the edges are the linear mix (exact)
        for (k, (P, T)) in enumerate(PT), x in (0.0,), y in (0.2, 0.5, 0.85)
            p = pt(table_solid(x, (y, 0.0), se), P, T)
            f = copy(solid_record!(we, p, te).scan.f)
            isapprox(f, solid_record!(wv, p, sv.ts).scan.f; rtol = 1e-12) || push!(bad, (k, x, y))
        end
        @test bad == Tuple{Int,Float64,Float64}[]
        bad = Tuple{Int,Float64}[]                                    # inside: the stencil's mix of the one-node sets
        for (k, (P, T)) in enumerate(PT[1:3]), (x, y) in ((0.2, (0.4, 0.0)), (0.8, (0.15, 0.5)))
            ra = solid_record!(we, pt(table_solid(x, y, se), P, T), te)
            st = Emblem._exo_stencil(te, ra.p, ra.y)
            f  = st.wl * solid_record!(wl, pt(table_solid(ra.p, cs), P, T), line.ts).scan.f
            for m in 1:Emblem.N_STENCIL
                st.w[m] > 0 || continue
                n = te.nodes[st.i[m]]
                f = f + st.w[m] * solid_record!(Emblem.Workspace(n.spec), pt(Composition(Emblem.SVector{N_OXIDES,Float64}(n.spec.cs.em0)), P, T), n).scan.f
            end
            isapprox(ra.scan.f, f; rtol = 1e-10) || push!(bad, (k, x))
        end
        @test bad == Tuple{Int,Float64}[]
        p = pt(table_solid(0.6, (0.2, 0.35), se), 3.0, 1500.0)
        _top_capacity(we, p, 0.02, te); solid_record!(we, p, te)
        @test (@allocated _top_capacity(we, p, 0.02, te)) == 0 && (@allocated solid_record!(we, p, te)) == 0
        @test fields(solve_point(pt(table_solid(0.4, (0.1, 0.2), src), 3.0, 1500.0), sv).result) ===
              fields(solve_point(pt(table_solid(0.4, (0.1, 0.2), src), 3.0, 1500.0), src).result)   # edges = false: the plain set
        st = [solve_point(pt(table_solid(x, y, se), P, T), se).result.status
              for (P, T) in PT[1:4], x in (0.2, 0.9), y in ((0.3, 0.0), (0.1, 0.4), (0.0, 0.8))]
        @test all(==(CONVERGED), st)
        s = Settings(); ps = [pt(table_solid(0.3, y, se), P, T) for (P, T) in PT[1:3] for y in ((0.4, 0.0), (0.1, 0.5))]
        hb = GPUBatch(Float64, Float64, s, te.spec, length(ps)); w2 = workspace(se); bad = Int[]
        for (k, p) in enumerate(ps)                                   # GPU host stage = CPU with edge stencils
            _stage!(hb, k, we, k, p, se, s, nothing)
            rec = _refresh(w2, _record(w2, p, se), p, hb.R[k], se)
            hb.Rs[k] = 0.03
            _slot_csat(hb, k, te) === top_capacity(rec, _um_top(w2, rec, p, 0.03, se), 0.03, cs, water_pt(rec.P, rec.T)) ||
                push!(bad, k)
        end
        @test bad == Int[]
        # Levels: requests, stored ones kept, refusals, unconfirmed builds, incomplete levels, removal
        er = Emblem._edge_request
        @test er(nothing, nothing, "t") == (n = -1, t = Float64[]) && er(3, :auto, "t") == (n = 3, t = Float64[]) &&
              er(nothing, (0.95, 0.5), "t") == (n = 2, t = [0.5, 0.95]) && er(nothing, (), "t") == (n = 0, t = Float64[])
        @test_throws ArgumentError er(3, (0.5,), "t")
        @test_throws ArgumentError er(5, nothing, "t")
        @test_throws ArgumentError er(nothing, (0.5, 0.5), "t")
        @test_throws ArgumentError er(nothing, :manual, "t")
        @test Emblem._exotic_fields((c = (comp = :crust, edges = (0.5, 0.95)),)).c[4] == (n = 2, t = [0.5, 0.95])
        @test Emblem._edge_target(p2, :crustx, (n = -1, t = Float64[]), "coarse").t == [0.3, 0.7]
        @test Emblem._edge_target(p2, :crustx, (n = 2, t = [0.3, 0.7]), "coarse").nauto == 0
        @test Emblem._edge_target(p2, :nosuch, (n = -1, t = Float64[]), "coarse").nauto == Emblem.EDGE_N
        @test_throws ArgumentError Emblem._edge_target(p2, :crustx, (n = 2, t = Float64[]), "coarse")  # stored: manual
        @test_throws ArgumentError generate_tables(res = :coarse, dir = d2, confirm = false, nedges = 2)  # no slices
        @test_throws ArgumentError add_edges("coarse", :nope, 0.4; dir = d2)
        @test_throws ArgumentError add_edges("coarse", :crustx, (0.2, 0.4, 0.6); dir = d2)  # 5 levels
        @test_throws ArgumentError add_edges("coarse", :crustx, 1.0; dir = d2)
        @test_throws ArgumentError add_edges("coarse", :crustx; nedges = 3, dir = d2)
        @test_throws ArgumentError remove_edges("coarse", :crustx, 0.4; dir = d2)
        @test redirect_stdout(devnull) do; add_edges("coarse", :crustx, 0.9; dir = d2); end === nothing
        @test !isdir(joinpath(Emblem._edge_dir(p2, "crustx"), "e0_0.9")) && Emblem._read_edges(p2, "crustx").t == [0.3, 0.7]
        h = joinpath(Emblem._edge_dir(p2, "kreepx"), "e1_0.5"); sh, ph = _read_header(h)
        _write_header(h, sh, merge(ph, Dict(:fe => 0)))
        err = try TableSource("coarse"; dir = d2, exotic = :all); nothing catch e; e end
        @test err isa ErrorException && occursin("add_edges(\"coarse\", :kreepx, [0.5])", err.msg)
        @test_throws ArgumentError add_edges("coarse", :kreepx; dir = d2)                   # resume the stored level first
        _write_header(h, sh, ph)
        d3 = mktempdir(); p3 = joinpath(d3, "coarse"); cp(p2, p3)      # removals on a copy not loaded (Windows: mapped files)
        levels() = copy(TableSource("coarse"; dir = d3, exotic = :all).ts.edges[1].t) # maps released on return
        b = Emblem._bytes(joinpath(Emblem._edge_dir(p3, "crustx"), "e0_0.3")) + Emblem._bytes(joinpath(Emblem._edge_dir(p3, "crustx"), "e1_0.3"))
        @test b > 0 && occursin("(2 slices): $(Emblem._human(b)) freed", sprint(io -> remove_edges("coarse", :crustx, 0.3; dir = d3, io)))
        @test levels() == [0.7] && !isdir(joinpath(Emblem._edge_dir(p3, "crustx"), "e0_0.3"))
        remove_edges("coarse", :crustx; dir = d3, io = devnull)
        @test !isdir(Emblem._edge_dir(p3, "crustx")) && isempty(levels())
    end

    dm = mktempdir(); cp(path, joinpath(dm, "coarse"))                 # a copy not loaded, as above
    @testset "Slice management: add_slices, remove_slice, refusals" begin
        local dir, path = dm, joinpath(dm, "coarse")
        @test_throws ArgumentError add_slices("nosuch", :fan; dir, confirm = false)
        @test_throws ArgumentError add_slices("coarse"; dir, confirm = false)                       # nothing named
        @test_throws ArgumentError add_slices("coarse", :fan; fan = FAN_T, dir, confirm = false)    # named twice
        @test_throws ArgumentError add_slices("coarse", :crust, :fan; c = FAN_T, dir, confirm = false)  # > MAX_EXOTIC
        @test_throws ArgumentError add_slices("coarse", :nope; dir, confirm = false)               # no such preset
        sz = filesize(joinpath(path, "set.toml"))
        @test redirect_stdout(devnull) do                         # non-interactive, unconfirmed: summary only, nothing run
            add_slices("coarse", :fan; dir, confirm = true)
        end === nothing
        @test !isdir(joinpath(path, "exotic", "fan")) && filesize(joinpath(path, "set.toml")) == sz
        @test occursin(r"removed exotic slice \"kreepx\" from set \"coarse\": .+ freed", sprint(io -> remove_slice("coarse", :kreepx; dir, io)))
        s1 = TableSource("coarse"; dir, exotic = :all)
        @test exotic_names(s1) == ["crustx"] && !isdir(joinpath(path, "exotic", "kreepx"))
        @test_throws ArgumentError table_solid(0.5, (0.0, 0.1), s1)
        sp, pr = _read_header(path)                                   # a listed slice that is missing: load error
        _write_header(path, _with_exotic(sp, ["crustx", "ghost"]), pr)
        @test_throws Exception TableSource("coarse"; dir, exotic = :all)
        _write_header(path, _with_exotic(sp, ["crustx"]), pr)
        @test_throws ArgumentError generate_tables(res = :coarse, dir = dir, confirm = false, exotic = (Bad = FAN_T,))
        @test_throws ArgumentError generate_tables(res = :coarse, dir = dir, confirm = false, exotic = (a = FAN_T, b = FAN_T,
                                                   c = FAN_T, d = FAN_T, e = FAN_T))
    end
end
