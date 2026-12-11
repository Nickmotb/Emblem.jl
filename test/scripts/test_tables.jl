using Emblem: table_spec, table_sizes, table_arrays, nodes_sb24, nodes_um, grid_P, grid_T, um_P, um_T, table_solid,
              pack_deep, unpack_deep, pack_um, unpack_um, _write_header, _read_header, _same_axes, generate_tables,
              load_tables, list_tables, clear_tables, WATER_FORMAT,
              solid_record, TableSource, solve_point, water_curve, fe_curve, NAMRecord, N_NAM, NAM_SLOT, Settings,
              Composition, Point, SVector, CPUDevice, GPUDevice, CONVERGED, HARZBURGITE, BASALT

@testset "Tables" begin

    dir = mktempdir()
    sp  = table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2))

    @testset "Spec and sizes" begin
        @test sp.cs.Rsol in sp.R && sp.cs.Rsol in sp.Rw && sp.cs.Rsol in sp.Ru && all(in(sp.R), sp.Rw)
        @test issorted(sp.la) && sp.la[end] == 0 && sp.cs.la == sp.la
        @test table_sizes(sp).runs.sb24 == nodes_sb24(sp) * length(sp.R)
        @test_throws ArgumentError table_spec(:huge)
        @test_throws ArgumentError table_spec((nP = 1,))
        @test_throws ArgumentError table_spec(:coarse; fe = (na = 4,))
    end

    W(ol, opx) = SVector{N_NAM}(ntuple(k -> k == NAM_SLOT.ol ? ol : k == NAM_SLOT.opx ? opx : k == NAM_SLOT.pv ? 0.1 : 0.0, N_NAM))
    rec(ol, opx, hyd) = NAMRecord(W(ol, opx), W(ol, opx), 4.0, 0.0, 0.0, hyd, 2ol / 140.7 + opx / 100.4,
                                  ol / 140.7 + opx / 100.4, ol + opx)

    @testset "Packing" begin
        r = rec(0.6, 0.3, 0.0)
        u = unpack_deep(Float64.(pack_deep(r)))
        @test isapprox(u.W, r.W; rtol = 1e-6) && isapprox(u.Wmsh, r.Wmsh; rtol = 1e-6)   # Float32 storage
        @test isapprox(u.pv_al, 4.0; rtol = 1e-6) && isapprox(u.nM, r.nM; rtol = 1e-6)
        @test unpack_um(Float64.(pack_um(rec(0.5, 0.5, 0.2)))).hyd ≈ 0.2f0
    end

    # Synthetic set: f linear in R and P, records varying with T
    # Mapped arrays are only held inside functions (released on return): Windows cannot delete mapped files, and
    # top-level test scopes keep their locals alive until the outer testset ends (List and clear deletes the set)
    path = joinpath(dir, "synthetic")
    function write_synthetic()
        f, metal, ok, qfm = table_arrays(path * "", sp, :fe; write = (mkpath(path); true))
        deep, um, umok = table_arrays(path, sp, :water; write = true)
        for s in 1:3, iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X)
            P = grid_P(sp, s)[iP]
            f[:, iX, iT, iP, s] .= -8 .+ 20 .* sp.R .+ 0.1P
            ok[:, iX, iT, iP, s] .= 1
            qfm[iT, iP, s] = -6 + 0.1P
            for j in eachindex(sp.Rw)
                deep[:, j, iX, iT, iP, s] .= pack_deep(rec(0.5 + 0.1iT / sp.nT, 0.4, 0.0))
            end
        end
        for iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X), ia in eachindex(sp.la), iR in eachindex(sp.Ru)
            um[:, iR, ia, iX, iT, iP] .= pack_um(rec(0.7, 0.3, 0.01 * iX * exp(sp.la[ia])))  # X node 1 ume, 2 mbe
            umok[iR, ia, iX, iT, iP] = 1
        end
        return nothing
    end
    write_synthetic()
    _write_header(path, sp, Dict(:fe => nodes_sb24(sp), :water_deep => nodes_sb24(sp), :water_um => nodes_um(sp)))

    @testset "Load and interpolate" begin
        function load_and_interpolate()
            ts = load_tables("synthetic"; dir)
            harz = Composition(HARZBURGITE); bas = Composition(BASALT)
            P, T = grid_P(sp, 2)[2], grid_T(sp, 2)[3]
            r = solid_record(Point(P = P, T = T, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0, solid = harz, melt = bas), ts)
            @test r.scan.f ≈ -8 .+ 20 .* sp.R .+ 0.1P                         # exact at a node
            @test r.scan.qfm ≈ -6 + 0.1P
            @test isapprox(r.deep[1].W[NAM_SLOT.ol], 0.6; atol = 1e-6) && isempty(r.um)   # TZ: no buffered records
            Pm = (grid_P(sp, 2)[1] + grid_P(sp, 2)[2]) / 2                     # midway in P: linear
            rm = solid_record(Point(P = Pm, T = T, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0, solid = harz, melt = bas), ts)
            @test rm.scan.f ≈ -8 .+ 20 .* sp.R .+ 0.1Pm
            ru = solid_record(Point(P = um_P(sp)[2], T = um_T(sp)[2], phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0,
                                    solid = harz, melt = bas), ts)
            @test length(ru.um) == length(sp.la) && isapprox(ru.um[end].hyd, 0.01; atol = 1e-8)
            rx = solid_record(Point(P = um_P(sp)[2], T = um_T(sp)[2], phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0,
                                    solid = table_solid(0.5), melt = bas), ts)
            @test rx.db === :ume && isapprox(rx.um[end].hyd, 0.01; atol = 1e-8)  # ume nodes only: no mix with mbe
            wc = water_curve(ru, sp.cs.Rsol, sp.cs)
            @test issorted(wc.la) && issorted(wc.lC)
            for (Pp, Tp) in ((3.0, 1500.0), (15.0, 1800.0))
                p = Point(P = Pp, T = Tp, phi = 0.0, Oex = 1e-4, C = 1e-3, H = 2e-2, solid = harz, melt = bas)
                a = solve_point(p, TableSource(ts), Settings(), CPUDevice())
                b = solve_point(p, TableSource(ts), Settings(), GPUDevice())
                @test a.result.status == CONVERGED && b.result.status == CONVERGED
                @test isapprox(a.result.logfO2, b.result.logfO2; atol = 1e-8)
            end
            # Below the lowest grid T of its sector: solved at that edge, flagged out of grid
            src = TableSource(ts); Tl = sp.sectors[1][3]
            pl(T) = Point(P = 0.3, T = T, phi = 0.0, Oex = 1e-4, C = 1e-3, H = 5e-2, solid = harz, melt = bas)
            c, e = solve_point(pl(Tl - 130), src, Settings(), CPUDevice()), solve_point(pl(Tl), src, Settings(), CPUDevice())
            @test c.out_of_grid && c.point.T == Tl && c.result.logfO2 == e.result.logfO2
            # Capacities without a solve = a solve's Csat_solid at its own solid Fe³⁺/ΣFe and its Csat_melt (bitwise)
            for (Pp, Tp, xs, xm) in ((3.0, 1500.0, 0.0, 1.0), (3.0, 1500.0, 0.7, 0.4), (15.0, 1800.0, 0.3, 1.0),
                                     (0.3, Tl - 130, 0.2, 0.8), (5.5, 1700.0, 0.3, 1.0), (9.7, 1800.0, 0.8, 1.0))   # hand-overs
                p = Point(P = Pp, T = Tp, phi = 0.05, Oex = 1e-4, C = 1e-3, H = 2e-2, solid = table_solid(xs), melt = table_solid(xm))
                a = solve_point(p, src, Settings(), CPUDevice())
                @test a.result.status == CONVERGED
                q  = a.point
                tm = Emblem.point_terms(q, Emblem.point_constants(q.P * Emblem.GPA_TO_BAR, q.T), Settings(), a.curves.fe,
                                        a.curves.water, a.fix)
                Rs = Emblem.solid_R(a.record.scan, tm.iron_solid, a.result.logfO2)
                w  = water_capacity(Pp, Tp, xs, xm, Rs, src)
                @test w.solid == a.result.Csat_solid && w.melt == a.result.Csat_melt
            end
            # Lean read = full record path away from the solve's R: below, on and above the Rw/Ru nodes, at hand-overs
            full(ws, p, R) = (q = Emblem._T_floor(p, src)[1]; rec = Emblem._record(ws, q, src);
                              Emblem.top_capacity(rec, Emblem._um_top(ws, rec, q, R, src), R, sp.cs, Emblem.water_pt(rec.P, rec.T)))   # all laws
            wsf = Emblem.workspace(src); nd = 0
            for Pp in (0.3, 3.0, 5.5, 9.7, 15.0, 60.0), x in (0.0, 0.4, 0.9), R in (-2.0, -0.5, sp.Rw..., sp.Ru..., 0.7, 1.0)
                p = Point(P = Pp, T = 1700.0, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0, solid = table_solid(x), melt = table_solid(x))
                nd += !isequal(Emblem._water_capacity(wsf, p, R, src).solid, full(wsf, p, R))
            end
            @test nd == 0
            @test_throws DomainError Emblem._water_capacity(wsf, Point(P = 3.0, T = 1500.0, phi = 0.0, Oex = 0.0, C = 0.0,
                                                           H = 0.0, solid = table_solid(0.2), melt = table_solid(0.2)), NaN, src)
            @test_throws ArgumentError water_capacity(3.0, 1500.0, 1.2, 0.5, 0.0, src)
            @test_throws ArgumentError water_capacity(3.0, 1500.0, 0.2, 0.5, 2.0, src)
            @test_throws ArgumentError water_capacity(-1.0, 1500.0, 0.2, 0.5, 0.0, src)
            @inferred water_capacity(3.0, 1500.0, 0.2, 0.5, 0.0, src)
            # Water activity a: a = 1 is the lean read bitwise; a < 1 on the solve's water curve (its top = the lean read),
            # monotone in a; the melt at ln a
            @test_throws ArgumentError water_capacity(3.0, 1500.0, 0.2, 0.5, 0.0, src; a = 0.0)
            @test_throws ArgumentError water_capacity(3.0, 1500.0, 0.2, 0.5, 0.0, src; a = 1.5)
            @inferred water_capacity(3.0, 1500.0, 0.2, 0.5, 0.0, src; a = 0.1)
            na = 0
            for Pp in (0.3, 3.0, 5.5, 9.7, 15.0, 60.0), x in (0.0, 0.4, 1.0), R in (-0.5, sp.cs.Rsol, 0.2)
                w1 = water_capacity(Pp, 1700.0, x, x, R, src)
                na += !(isequal(water_capacity(Pp, 1700.0, x, x, R, src; a = 1).solid, w1.solid) &&
                        isapprox(water_capacity(Pp, 1700.0, x, x, R, src; a = 1 - 1e-12).solid, w1.solid; rtol = 1e-9) &&
                        w1.solid >= water_capacity(Pp, 1700.0, x, x, R, src; a = 0.1).solid >=
                                    water_capacity(Pp, 1700.0, x, x, R, src; a = 0.01).solid)
            end
            @test na == 0
            q = Point(P = 3.0, T = 1700.0, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0, solid = table_solid(0.2), melt = table_solid(0.5))
            S = Emblem.solubility(Emblem.MeltWaterTerm(q), log(0.1))
            @test water_capacity(3.0, 1700.0, 0.2, 0.5, 0.0, src; a = 0.1).melt == S.H2O + S.OH
            ws = Emblem.workspace(src); pw = Point(P = 3.0, T = 1500.0, phi = 0.0, Oex = 0.0, C = 0.0, H = 0.0,
                                                   solid = table_solid(0.2), melt = table_solid(0.5))
            cap(ws, pw, src) = Emblem._water_capacity(ws, pw, 0.0, src).solid
            cap(ws, pw, src); @test (@allocated cap(ws, pw, src)) == 0          # workspace path: no allocation
            return nothing
        end
        load_and_interpolate()
    end

    @testset "Header and resume" begin
        sp2, pr = _read_header(path)
        @test _same_axes(sp2, sp) && sp2.cs.la == sp.cs.la && sp2.cs.Rsol == sp.cs.Rsol && sp2.cs.um_db === sp.cs.um_db
        @test pr == Dict(:fe => nodes_sb24(sp), :water_deep => nodes_sb24(sp), :water_um => nodes_um(sp),
                         :water_format => WATER_FORMAT)
        gen(; kw...) = redirect_stdout(devnull) do
            generate_tables(; res = (nP = 3, nT = 3, nX = 2), fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2),
                            tag = "synthetic", dir, kw...)
        end
        @test gen(tables = (:fe, :water)) == path                         # complete: nothing to run, no MAGEMin
        @test gen() === nothing                                           # the carb table still to run (non-interactive)
        _write_header(path, sp, merge(pr, Dict(:water_um => 1)))          # interrupted water pass
        @test gen(tables = :fe) == path                                   # progress is per table: fe still complete
        @test_throws ErrorException gen(res = (nP = 4, nT = 3, nX = 2))   # same tag, other axes: refused
        _write_header(path, sp, pr)
    end

    @testset "Water tables in an older layout" begin
        pr = _read_header(path)[2]
        _write_header(path, sp, merge(pr, Dict(:water_format => 1)))       # written before the cpxAl slot
        @test _read_header(path)[2][:water_format] == 1
        @test_throws ErrorException load_tables("synthetic"; dir)          # refused, fe complete or not
        @test list_tables(; dir)[1].water == "old layout" && list_tables(; dir)[1].fe == "complete"
        sizes() = [filesize(joinpath(path, f)) for f in ("water_deep.bin", "water_um.bin")]
        s0 = sizes()
        gen(; kw...) = redirect_stdin(devnull) do                         # non-interactive: summary only, no prompt
            generate_tables(; res = (nP = 3, nT = 3, nX = 2), fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2),
                            tag = "synthetic", dir, kw...)
        end
        out = mktemp() do f, io
            r = redirect_stdout(gen, io)
            close(io); (r, read(f, String))
        end
        @test out[1] === nothing && occursin("stored in layout 1", out[2]) && occursin("old water files are replaced", out[2])
        @test sizes() == s0 && _read_header(path)[2][:water_format] == 1   # nothing touched before confirmation
        r = redirect_stdout(() -> gen(tables = :fe), devnull)              # fe only: complete, the stale layout kept
        @test r == path && _read_header(path)[2][:water_format] == 1
        _write_header(path, sp, pr)
        loads() = load_tables("synthetic"; dir) isa Emblem.TableSet       # maps released on return
        @test loads()
    end

    @testset "Scenario line" begin
        # Lunar line (sH2O_moon.jl: Taylor BSM, lunar basalt; TiO2/MnO dropped), wt% in OX order
        moon = (em0 = [43.4, 32.0, 13.0, 4.5, 6.0, 0.09, 0.61], em1 = [50.47, 7.58, 10.43, 11.39, 14.70, 2.79, 0.0])
        lf  = Emblem._line_fields(moon)
        @test sum(lf.em0) ≈ 1 && sum(lf.em1) ≈ 1 && lf.em0[1] ≈ 43.4 / sum(moon.em0)
        @test_throws ArgumentError Emblem._line_fields((em0 = moon.em0,))
        @test_throws ArgumentError Emblem._line_fields((em0 = moon.em0, em1 = moon.em0))
        @test Emblem.set_tag(:default) == "default" && Emblem.set_tag(:default, :moon) == "moon_default"
        # Earth defaults: bit-identical to the constants
        cs0 = Emblem.CurveSettings()
        @test all(isequal(table_solid(x, cs0), table_solid(x)) for x in (0.0, 0.3, 1.0))
        # Placement on the lunar line
        csm = Emblem.CurveSettings(; scenario = :moon, lf...)
        for x in (0.0, 0.2, 0.65, 1.0)
            p, res = Emblem.basalt_fraction(table_solid(x, csm), Emblem.line_endmembers(csm))
            @test isapprox(p, x; atol = 1e-12) && res < 1e-12
            @test Emblem.um_database(table_solid(x, csm), csm)[2] ≈ x atol = 1e-12
        end
        # Arguments: a named scenario needs endmembers, endmembers need a name (refused before anything is written)
        gen(; kw...) = redirect_stdout(devnull) do
            generate_tables(; res = (nP = 3, nT = 3, nX = 2), fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2), dir, kw...)
        end
        @test_throws ArgumentError gen(name = :moon)
        @test_throws ArgumentError gen(endmembers = moon)
        @test_throws ErrorException gen(tag = "synthetic", endmembers = moon, name = :moon)   # same tag, other line
        @test_throws ErrorException gen(tag = "synthetic", hydrous = false)                   # same tag, other phases
        # Phase flags: stored with the set; hydrous is part of the set's identity, dhms (assembly only) is not
        sph = table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2),
                         cs = Emblem.CurveSettings(hydrous = false, dhms = false))
        @test !_same_axes(sph, sp) && Emblem._axes_diff(sph, sp) === :hydrous
        @test _same_axes(table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2),
                                    cs = Emblem.CurveSettings(dhms = false)), sp)
        # dhms on an existing set: an explicit value rewrites the header, an omitted one keeps it (no silent flip)
        gen2(; kw...) = gen(; tag = "synthetic", tables = (:fe, :water), kw...)
        @test gen2(dhms = false) == path && !_read_header(path)[1].cs.dhms
        @test gen2() == path && !_read_header(path)[1].cs.dhms
        @test gen2(dhms = true) == path && _read_header(path)[1].cs.dhms
        # The line: never generated under another name; the same line in other units is the same set
        @test_throws ArgumentError gen(cs = csm, name = :earth)
        @test_throws ArgumentError gen(cs = Emblem.CurveSettings(; lf...))          # a lunar line under :earth
        lf2 = Emblem._line_fields((em0 = moon.em0 ./ sum(moon.em0), em1 = moon.em1 ./ 100))
        sp1 = table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2), cs = csm)
        sp2 = table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2),
                         cs = Emblem.CurveSettings(; scenario = :moon, lf2...))
        @test _same_axes(sp1, sp2)
        # Header: the line round-trips; a header written before the line fields reads as Earth
        spm = table_spec((nP = 3, nT = 3, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2), cs = csm)
        pm  = joinpath(dir, "moon_coarse"); cp(path, pm)
        pr  = _read_header(path)[2]
        _write_header(pm, spm, pr)
        spr = _read_header(pm)[1]
        @test spr.cs.scenario === :moon && spr.cs.em0 == csm.em0 && spr.cs.em1 == csm.em1 && _same_axes(spr, spm)
        _write_header(pm, sph, pr)
        @test (c = _read_header(pm)[1].cs; !c.hydrous && !c.dhms)
        _write_header(pm, spm, pr)
        @test !_same_axes(spr, sp)                                        # same axes, other line
        moonset() = TableSource(:coarse, :moon; dir).ts.spec.cs.scenario          # maps released on return
        @test moonset() === :moon && length(list_tables(; dir)) == 2 && list_tables(; dir)[1].scenario === :moon
        d = Emblem.TOML.parsefile(joinpath(pm, "set.toml"))               # line keys before em0/em1: harz, basalt
        d["settings"]["harz"] = pop!(d["settings"], "em0"); d["settings"]["basalt"] = pop!(d["settings"], "em1")
        open(io -> Emblem.TOML.print(io, d), joinpath(pm, "set.toml"), "w")
        @test (c = _read_header(pm)[1].cs; c.em0 == csm.em0 && c.em1 == csm.em1)
        foreach(k -> delete!(d["settings"], k), ("scenario", "harz", "basalt", "h2o_excess"))
        open(io -> Emblem.TOML.print(io, d), joinpath(pm, "set.toml"), "w")
        spo = _read_header(pm)[1]
        @test spo.cs.scenario === :earth && spo.cs.em0 == Tuple(HARZBURGITE) && spo.cs.em1 == Tuple(BASALT)
        GC.gc()
        rm(pm; recursive = true)
    end

    @testset "List and clear" begin
        io = devnull                                                      # no removal lines in the test log
        l  = list_tables(; dir)
        @test length(l) == 1 && l[1].tag == "synthetic" && l[1].fe == "complete" && l[1].nR == length(sp.R)
        shown = sprint(show, MIME("text/plain"), l)
        @test occursin("synthetic", shown) && occursin("P×T per sector", shown) && count(==('\n'), shown) == 2
        clear_tables("synthetic"; tables = :water, dir, io)
        @test !isfile(joinpath(path, "water_deep.bin")) && isfile(joinpath(path, "fe_f.bin"))
        @test_throws ErrorException load_tables("synthetic"; dir) # water incomplete now
        clear_tables(:all; dir, io)
        @test isempty(list_tables(; dir)) && occursin("No table sets", sprint(show, MIME("text/plain"), list_tables(; dir)))
    end
end
