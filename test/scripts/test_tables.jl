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
