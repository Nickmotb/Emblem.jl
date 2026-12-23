# EmblemC entry points called as Julia functions on the :coarse tables identical to EMBLEM's own point solves,
# warm starts, imposed fO2 in each frame, invalid input, timing counters, per-call allocation.
using EmblemC, Emblem, Test
using Emblem: _solve_point, solve_at_fO2, PointState, CPUDevice, CONVERGED, INVALID_INPUT, table_solid,
              workspace, logfO2_IW, GPA_TO_BAR, water_capacity, delta_IW
using EmblemC: NIN, NOUT, NSTATE, SETTINGS, OK, FRAME_ABS, FRAME_DFMQ, FRAME_DIW, emblem_init, emblem_layout,
               emblem_reset_state, emblem_solve_cells, emblem_solve_cell, emblem_solve_cells_at_fO2, emblem_last_timing,
               emblem_device_info, emblem_finalize, emblem_settings

const GEN = joinpath(pkgdir(Emblem), "gen")
include(joinpath(pkgdir(Emblem), "test", "scripts", "exotic_fixture.jl"))   # synthetic exotic slices
const IUS = findfirst(==(:solve_us), EmblemC.EXTRA_NAMES)

# --- n cells over the upper mantle and transition zone, with melt and volatiles in part of them
function cells(n; seed = 1)
    r = seed
    rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
    x = zeros(NIN, n)
    for k in 1:n
        P = 0.5 + 20rnd(); T = 1200 + 600rnd()
        x[1:8, k] .= (P, T, rnd() < 0.3 ? 0.1rnd() : 0.0, 2e-4rnd() - 5e-5, 1e-3rnd(), 2e-3rnd(), rnd(), 1.0)
    end
    return x
end
point(x, k) = Point(P = x[1, k], T = x[2, k], phi = x[3, k], Oex = x[4, k], C = x[5, k], H = x[6, k],
                    solid = table_solid(x[7, k]), melt = table_solid(x[8, k]))
core(r) = (getfield(r, i) for i in 3:2+length(EmblemC.CORE_NAMES))

@testset "EmblemC" begin
    @test emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
    sz = zeros(Cint, 7); @test emblem_layout(pointer(sz)) == OK
    @test sz[1:3] == [NIN, NOUT, NSTATE] && sz[7] == EmblemC.NSET
    src = EmblemC.CTX[].src; ws = workspace(src)
    n   = 200
    x   = cells(n)
    st  = zeros(NSTATE, n); out = zeros(NOUT, n); status = zeros(Cint, n)
    @test emblem_reset_state(Cint(n), pointer(st)) == OK

    @testset "Cold solve = solve_point" begin
        @test emblem_solve_cells(Cint(n), pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)) == OK
        nconv = 0; bad = Dict(c => Int[] for c in (:status, :core, :extras, :us, :oex))
        for k in 1:n
            ref = _solve_point(ws, point(x, k), src, SETTINGS, CPUDevice()).result
            status[k] == Cint(ref.status) || push!(bad[:status], k)
            isequal(collect(core(ref)), out[1:length(EmblemC.CORE_NAMES), k]) || push!(bad[:core], k)
            ex = [v for (j, v) in enumerate(ref.extras) if j != IUS]   # wall time aside: run-dependent
            isequal(ex, [out[length(EmblemC.CORE_NAMES)+j, k] for j in eachindex(ref.extras) if j != IUS]) ||
                push!(bad[:extras], k)
            isfinite(out[EmblemC.OUT_US, k]) && out[EmblemC.OUT_US, k] > 0 || push!(bad[:us], k)
            out[end, k] == x[4, k] || push!(bad[:oex], k)
            nconv += ref.status == CONVERGED
        end
        @test bad[:status] == bad[:core] == bad[:extras] == Int[]
        @test bad[:us] == bad[:oex] == Int[]
        @test nconv >= 0.9n
        t = zeros(EmblemC.NTIMING); @test emblem_last_timing(pointer(t)) == OK
        @test t[5] == n && t[4] == 0 && t[9] == 0                     # all cold (blank states), none handed back
    end

    @testset "Seeded = seeded solve_point" begin
        x2 = copy(x); x2[2, :] .+= 10.0; x2[6, :] .*= 1.05               # next step: warmer, a little wetter
        prev = [unsafe_load(Ptr{EmblemC.STATE_T}(pointer(st, (k - 1) * NSTATE + 1))) for k in 1:n]
        @test emblem_solve_cells(Cint(n), pointer(x2), pointer(st), Cint(1), pointer(out), pointer(status)) == OK
        bad = Int[]
        for k in 1:n
            prev[k].result.status == CONVERGED || continue
            ref = _solve_point(ws, point(x2, k), src, SETTINGS, CPUDevice(), prev[k]).result
            ref.status == CONVERGED || continue                       # the library retried it cold
            isequal(collect(core(ref)), out[1:length(EmblemC.CORE_NAMES), k]) || push!(bad, k)
        end
        @test bad == Int[]
        t = zeros(EmblemC.NTIMING); emblem_last_timing(pointer(t))
        @test t[4] >= 0.9n && t[4] + t[5] - t[6] == n                 # seeded + cold − retries = cells
    end

    @testset "Single cell (Darcy sweep): seeded steps take fewer iterations than cold" begin
        k = findfirst(==(Cint(CONVERGED)), status)
        xc = x[:, k:k]; sc = st[:, k:k]; oc = zeros(NOUT, 1); s1 = zeros(Cint, 1)
        seeded = cold = 0
        for _ in 1:5
            xc[6, 1] += 1e-5
            @test emblem_solve_cell(pointer(xc), pointer(sc), Cint(1), pointer(oc), pointer(s1)) == OK
            seeded += unsafe_load(Ptr{EmblemC.STATE_T}(pointer(sc))).result.iters
            cold   += _solve_point(ws, point(xc, 1), src, SETTINGS, CPUDevice()).result.iters
        end
        @test s1[1] == Cint(CONVERGED)
        @test seeded <= cold
    end

    @testset "Imposed fO2: frames, implied Oex, capacity independent of H" begin
        m = 40; xs = x[:, 1:m]; fo = zeros(m); sf = zeros(NSTATE, m); of = zeros(NOUT, m); stf = zeros(Cint, m)
        emblem_reset_state(Cint(m), pointer(sf))
        for (frame, shift) in ((FRAME_ABS, k -> 0.0), (FRAME_DIW, k -> logfO2_IW(xs[1, k] * GPA_TO_BAR, xs[2, k])))
            fo .= [frame == FRAME_ABS ? -8.0 : 2.0 for _ in 1:m]
            @test emblem_solve_cells_at_fO2(Cint(m), pointer(xs), pointer(fo), frame, pointer(sf), Cint(0),
                                            pointer(of), pointer(stf)) == OK
            @test filter(1:m) do k
                ref = solve_at_fO2(point(xs, k), src, SETTINGS, fo[k] + shift(k))
                !(isequal(ref.result.logfO2, of[1, k]) && isequal(ref.Oex, of[end, k]))
            end == Int[]
        end
        fo .= 0.0                                                     # ΔFMQ = 0
        @test emblem_solve_cells_at_fO2(Cint(m), pointer(xs), pointer(fo), FRAME_DFMQ, pointer(sf), Cint(1),
                                        pointer(of), pointer(stf)) == OK
        dFMQ = of[length(EmblemC.CORE_NAMES)+4, :]
        @test all(d -> !isfinite(d) || abs(d) < 1e-9, dFMQ)
        # Capacity: the same with H = 0 (initialisation: hydrate to capacity)
        x0 = copy(xs); x0[6, :] .= 0.0; o0 = similar(of)
        emblem_solve_cells_at_fO2(Cint(m), pointer(x0), pointer(fo), FRAME_DFMQ, pointer(sf), Cint(0), pointer(o0),
                                  pointer(stf))
        ic = length(EmblemC.CORE_NAMES) - 1                           # Csat_solid
        @test all(k -> !isfinite(of[ic, k]) || isapprox(of[ic, k], o0[ic, k]; rtol = 1e-6), 1:m)
        # A closed solve at the implied Oex gives the imposed fO2 back
        xb = copy(xs); xb[4, :] .= of[end, :]; ob = similar(of); sb = zeros(NSTATE, m); emblem_reset_state(Cint(m), pointer(sb))
        emblem_solve_cells(Cint(m), pointer(xb), pointer(sb), Cint(0), pointer(ob), pointer(stf))
        ok = [k for k in 1:m if stf[k] == Cint(CONVERGED) && isfinite(of[1, k])]
        @test length(ok) >= 0.8m
        @test all(k -> abs(ob[1, k] - of[1, k]) < 5e-3, ok)
    end

    @testset "Invalid input: status, no throw" begin
        xb = cells(3); xb[1, 1] = -1.0; xb[3, 2] = 2.0; xb[7, 3] = NaN
        sb = zeros(NSTATE, 3); ob = zeros(NOUT, 3); sb3 = zeros(Cint, 3); emblem_reset_state(Cint(3), pointer(sb))
        @test emblem_solve_cells(Cint(3), pointer(xb), pointer(sb), Cint(1), pointer(ob), pointer(sb3)) == OK
        @test all(==(Cint(INVALID_INPUT)), sb3) && all(isnan, ob)
        @test emblem_solve_cells(Cint(-1), pointer(xb), pointer(sb), Cint(1), pointer(ob), pointer(sb3)) == EmblemC.ERR_ARGUMENT
    end

    @testset "Capacities without a solve" begin
        sc = zeros(Cint, 2); @test EmblemC.emblem_cap_layout(pointer(sc)) == OK && sc == [EmblemC.NCIN, EmblemC.NCOUT]
        m  = n; R = [-0.3 + 0.6(k - 1) / (m - 1) for k in 1:m]
        xi = vcat(x[1:2, :], x[7:8, :], R')                           # P, T, x_solid, x_melt, FeR
        oc = zeros(EmblemC.NCOUT, m); sc2 = zeros(Cint, m)
        @test EmblemC.emblem_capacity_cells(Cint(m), pointer(xi), pointer(oc), pointer(sc2)) == OK
        @test all(==(Cint(CONVERGED)), sc2)
        ok = true
        for k in 1:m
            w = water_capacity(xi[1, k], xi[2, k], xi[3, k], xi[4, k], xi[5, k], src)
            ok &= isequal(oc[1, k], w.solid) && isequal(oc[2, k], w.melt)
        end
        @test ok
        # A converged solve: its Csat_melt, and Csat_solid at its own solid Fe³⁺/ΣFe (one item per cell)
        k  = findfirst(==(Cint(CONVERGED)), status)
        sol = _solve_point(ws, point(x, k), src, SETTINGS, CPUDevice())
        q  = sol.point
        tm = Emblem.point_terms(q, Emblem.point_constants(q.P * GPA_TO_BAR, q.T), SETTINGS, sol.curves.fe, sol.curves.water, sol.fix)
        x1 = [x[1, k], x[2, k], x[7, k], x[8, k], Emblem.solid_R(sol.record.scan, tm.iron_solid, sol.result.O_solid)]
        o1 = zeros(2); s1 = zeros(Cint, 1)
        @test EmblemC.emblem_capacity_cells(Cint(1), pointer(x1), pointer(o1), pointer(s1)) == OK
        @test o1[1] == sol.result.Csat_solid && o1[2] == sol.result.Csat_melt
        # Invalid items, arguments; the solve timing untouched
        t0 = zeros(EmblemC.NTIMING); emblem_last_timing(pointer(t0))
        xb = repeat(xi[:, 1:1], 1, 6); xb[1, 1] = -1.0; xb[3, 2] = 1.5; xb[5, 3] = 2.0; xb[5, 4] = NaN
        xb[4, 5] = -0.1; xb[2, 6] = 0.0                               # melt basalt fraction, T
        ob = zeros(EmblemC.NCOUT, 6); sb = zeros(Cint, 6)
        @test EmblemC.emblem_capacity_cells(Cint(6), pointer(xb), pointer(ob), pointer(sb)) == OK
        @test all(==(Cint(INVALID_INPUT)), sb) && all(isnan, ob)
        @test EmblemC.emblem_capacity_cells(Cint(-1), pointer(xb), pointer(ob), pointer(sb)) == EmblemC.ERR_ARGUMENT
        @test EmblemC.emblem_capacity_cells(Cint(0), pointer(xb), pointer(ob), pointer(sb)) == OK
        t1 = zeros(EmblemC.NTIMING); emblem_last_timing(pointer(t1)); @test t1 == t0
        # Serial path (≤ CHUNK items, one workspace): no allocation
        a() = @allocated EmblemC.emblem_capacity_cells(Cint(10), pointer(xi), pointer(oc), pointer(sc2))
        a(); @test a() == 0
    end

    @testset "IW of solved cells: a separate call, not a solve row" begin
        @test :dIW ∉ EmblemC.EXTRA_NAMES                               # no per-solve SLB IW
        si = zeros(Cint, 2); @test EmblemC.emblem_iw_layout(pointer(si)) == OK && si == [EmblemC.NIWIN, EmblemC.NIWOUT]
        xs = cells(40); ss = zeros(NSTATE, 40); os = zeros(NOUT, 40); sts = zeros(Cint, 40)
        emblem_reset_state(Cint(40), pointer(ss))
        @test emblem_solve_cells(Cint(40), pointer(xs), pointer(ss), Cint(0), pointer(os), pointer(sts)) == OK
        conv = findall(==(Cint(CONVERGED)), sts)
        xw = vcat(xs[1:2, conv], os[1:1, conv]); m = length(conv)        # P, T, the solves' logfO2
        ow = zeros(EmblemC.NIWOUT, m); sw = zeros(Cint, m)
        @test EmblemC.emblem_iw_cells(Cint(m), pointer(xw), pointer(ow), pointer(sw)) == OK
        @test all(==(Cint(CONVERGED)), sw)
        @test all(k -> ow[1, k] == logfO2_IW(xw[1, k] * GPA_TO_BAR, xw[2, k]) && ow[2, k] == xw[3, k] - ow[1, k], 1:m)
        @test all(k -> (d = delta_IW(xw[1, k], xw[2, k], xw[3, k]); d.IW == ow[1, k] && d.dIW == ow[2, k]), 1:m)
        # = the :dIW extra of a native solve at the (P, T) the cell was solved at
        k  = conv[1]; sol = _solve_point(ws, point(xs, k), src, Emblem.Settings(extras = Emblem.select_outputs(:dIW)), CPUDevice())
        @test delta_IW(sol.point.P, sol.point.T, sol.result.logfO2).dIW == sol.result.extras[1]
        # Invalid items, arguments, serial path without allocation
        xb = repeat(xw[:, 1:1], 1, 4); xb[1, 1] = -1.0; xb[2, 2] = 0.0; xb[3, 3] = NaN; xb[2, 4] = Inf
        ob = zeros(EmblemC.NIWOUT, 4); sb = zeros(Cint, 4)
        @test EmblemC.emblem_iw_cells(Cint(4), pointer(xb), pointer(ob), pointer(sb)) == OK
        @test all(==(Cint(INVALID_INPUT)), sb) && all(isnan, ob)
        @test EmblemC.emblem_iw_cells(Cint(-1), pointer(xb), pointer(ob), pointer(sb)) == EmblemC.ERR_ARGUMENT
        @test EmblemC.emblem_iw_cells(Cint(0), pointer(xb), pointer(ob), pointer(sb)) == OK
        a() = @allocated EmblemC.emblem_iw_cells(Cint(min(m, 10)), pointer(xw), pointer(ow), pointer(sw))
        a(); @test a() == 0
    end

    # With more threads n = 200 is threaded (tasks allocate) and 10 is not: the comparison holds on 1 thread only
    @testset "Per-call allocation does not grow with n (1 thread)" begin
        a(n) = @allocated emblem_solve_cells(Cint(n), pointer(x), pointer(st), Cint(1), pointer(out), pointer(status))
        for _ in 1:3; a(10); a(n); end                                # compile the branches these states reach
        Threads.nthreads() == 1 ? (@test a(n) - a(10) < 1024) : (@test_skip a(n) - a(10) < 1024)
    end

    @testset "Device info and finalize" begin
        d = zeros(EmblemC.NDEVICE); @test emblem_device_info(pointer(d)) == OK
        @test d[1] == EmblemC.DEVICE_CPU && d[3] == Threads.nthreads() && d[8] == 64
        @test emblem_finalize() == OK
        @test emblem_solve_cells(Cint(n), pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)) == EmblemC.ERR_NOT_READY
    end

    @testset "Settings: before init, NaN = default, solves follow them" begin
        v(a...) = (w = fill(NaN, EmblemC.NSET); w[1:length(a)] .= a; w)       # the rest NaN: defaults
        @test emblem_settings(pointer(v(-1.0))) == EmblemC.ERR_ARGUMENT          # Pmax > 0
        @test emblem_settings(pointer(v(NaN, 0.5, NaN))) == EmblemC.ERR_ARGUMENT # silicate, slopes: 0 or 1
        @test emblem_settings(pointer(v(NaN, 0.0, 1.0))) == OK && !EmblemC.NEXT[].silicate && EmblemC.NEXT[].slopes
        @test emblem_settings(pointer(v(10.0))) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        s = EmblemC.CTX[].settings
        @test s.fluid_Pmax == 10.0 && s.extras == SETTINGS.extras && s.silicate && !s.slopes
        @test emblem_settings(pointer(v(NaN, NaN))) == EmblemC.ERR_ARGUMENT      # after init: refused
        m = 60; xm = x[:, 1:m]; sm = zeros(NSTATE, m); om = zeros(NOUT, m); stm = zeros(Cint, m)
        emblem_reset_state(Cint(m), pointer(sm))
        @test emblem_solve_cells(Cint(m), pointer(xm), pointer(sm), Cint(1), pointer(om), pointer(stm)) == OK
        nd = 0; bad = Int[]
        for k in 1:m
            ref = _solve_point(ws, point(xm, k), src, s, CPUDevice()).result
            isequal(collect(core(ref)), om[1:length(EmblemC.CORE_NAMES), k]) || push!(bad, k)
            nd += !isequal(ref.logfO2, _solve_point(ws, point(xm, k), src, SETTINGS, CPUDevice()).result.logfO2)
        end
        @test bad == Int[]
        @test nd > 0                                                  # cells above 10 GPa see the lower fluid_Pmax
        @test emblem_finalize() == OK
        @test emblem_settings(pointer(v(NaN, NaN))) == OK && EmblemC.NEXT[] == SETTINGS
    end

    @testset "Slope of dT in the melt fraction = the difference of two solves, without melt from the first melt on" begin
        s = Settings(; extras = SETTINGS.extras, slopes = true)
        idT, idF = findfirst(==(:dT), EmblemC.EXTRA_NAMES), findfirst(==(:ddT_dphi), EmblemC.EXTRA_NAMES)
        ex(phi, H; T = 1300.0) = _solve_point(ws, Point(P = 2.0, T = T, phi = phi, Oex = 1e-4, C = 1e-4, H = H, solid = table_solid(0.2),
                                                        melt = table_solid(1.0)), src, s, CPUDevice()).result.extras

        # Without melt below the carbonated solidus, and with melt
        for (phi, F1, H, T) in ((0.0, 1e-7, 1e-6, 1100.0), (0.02, 0.02, 2e-3, 1300.0))
            h = max(1e-6, 1e-3F1)
            d = (ex(F1 + h, H; T)[idT] - ex(F1, H; T)[idT]) / h
            @test d < -100 && isapprox(ex(phi, H; T)[idF], d; rtol = 1e-2)
        end

        wet = ex(0.0, 5e-2)                                           # a liquid with silicate: no slope, S_eq to start from
        @test isnan(wet[idF]) && wet[findfirst(==(:S_eq), EmblemC.EXTRA_NAMES)] > 0
    end

    @testset "Exotic slices by name: setup, strides, solves and capacities = Julia" begin
        nmbuf(v...) = join(rpad.(v, EmblemC.EXO_NLEN))
        sz = zeros(Cint, 7); sc2 = zeros(Cint, 2)
        # Setup: before init only, at most NEXO names, no blanks or repeats; the layout follows it
        @test emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        b = nmbuf("crustx"); @test EmblemC.emblem_exotic_setup(Cint(1), pointer(b)) == EmblemC.ERR_ARGUMENT   # after init
        @test emblem_layout(pointer(sz)) == OK && sz[1] == NIN                                               # K = 0
        emblem_finalize()
        for (k, v) in ((5, nmbuf("a", "b", "c", "d", "e")), (2, nmbuf("a", "a")), (1, nmbuf("")), (-1, nmbuf("a")))
            @test EmblemC.emblem_exotic_setup(Cint(k), pointer(v)) == EmblemC.ERR_ARGUMENT
        end
        @test EmblemC.emblem_exotic_setup(Cint(1), Ptr{UInt8}(C_NULL)) == EmblemC.ERR_ARGUMENT
        nul = vcat(Vector{UInt8}("crustx"), zeros(UInt8, EmblemC.EXO_NLEN - 6))                         # NUL-padded
        @test EmblemC.emblem_exotic_setup(Cint(1), pointer(nul)) == OK && EmblemC.NEXT_EXO[] == ["crustx"]
        @test emblem_layout(pointer(sz)) == OK && sz[1] == NIN + 2
        @test emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) ==
              EmblemC.ERR_EXOTIC                                                     # the plain set has no slices
        # The synthetic set (slices crustx, kreepx), named in the reverse order: rows follow the names
        dir = mktempdir(); cp(joinpath(GEN, "coarse"), joinpath(dir, "coarse"))
        fake_slice!(joinpath(dir, "coarse"), "crustx", FAN_T, 2, :ume)
        fake_slice!(joinpath(dir, "coarse"), "kreepx", KREEP_T, 3, :mbe)
        b = nmbuf("kreepx", "crustx")
        @test EmblemC.emblem_exotic_setup(Cint(2), pointer(b)) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, dir), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        ex = EmblemC.CTX[].ex
        @test ex.K == 2 && ex.slot == (2, 1, 0, 0) && ex.nin == NIN + 4 && ex.ncin == EmblemC.NCIN + 4
        ow = zeros(EmblemC.NOX, 2)                                    # compositions in the caller's order
        @test EmblemC.emblem_exotic_oxides(Cint(2), pointer(ow)) == OK &&
              ow[:, 1] == Emblem._slice_comp(EmblemC.CTX[].src.ts.exotic[2]) / sum(Emblem._slice_comp(EmblemC.CTX[].src.ts.exotic[2])) &&
              ow[:, 2] == Emblem._slice_comp(EmblemC.CTX[].src.ts.exotic[1]) / sum(Emblem._slice_comp(EmblemC.CTX[].src.ts.exotic[1]))
        @test EmblemC.emblem_exotic_oxides(Cint(1), pointer(ow)) == EmblemC.ERR_ARGUMENT
        @test emblem_layout(pointer(sz)) == OK && sz[1] == NIN + 4
        @test EmblemC.emblem_cap_layout(pointer(sc2)) == OK && sc2[1] == EmblemC.NCIN + 4
        esrc = EmblemC.CTX[].src; ews = workspace(esrc); lsrc = TableSource("coarse"; dir = GEN)
        m  = 120; K = 2; xe = zeros(NIN + 2K, m); xe[1:NIN, :] .= cells(m; seed = 7)
        ys = [(0.0, 0.0), (0.3, 0.0), (0.2, 0.25), (0.0, 1.0), (1.0, 0.0), (0.05, 0.05)]   # (kreepx, crustx)
        for k in 1:m
            y = ys[mod1(k, length(ys))]
            xe[NIN+1:NIN+2, k] .= y; xe[NIN+3, k] = y[2] / 2                  # melt: some crustx
        end
        se = zeros(NSTATE, m); oe = zeros(NOUT, m); ste = zeros(Cint, m)
        emblem_reset_state(Cint(m), pointer(se))
        @test emblem_solve_cells(Cint(m), pointer(xe), pointer(se), Cint(1), pointer(oe), pointer(ste)) == OK
        same = 0; conv = 0; badl = Int[]
        for k in 1:m
            ysol = (crustx = xe[NIN+2, k], kreepx = xe[NIN+1, k]); ymel = (crustx = xe[NIN+4, k], kreepx = xe[NIN+3, k])
            pe = Point(P = xe[1, k], T = xe[2, k], phi = xe[3, k], Oex = xe[4, k], C = xe[5, k], H = xe[6, k],
                       solid = table_solid(xe[7, k], ysol, esrc), melt = table_solid(xe[8, k], ymel, esrc))
            r  = _solve_point(ews, pe, esrc, SETTINGS, CPUDevice()).result
            conv += r.status == CONVERGED
            same += Cint(r.status) == ste[k] && isequal(collect(core(r)), oe[1:EmblemC.NCORE, k])
            if all(iszero, xe[NIN+1:end, k])                                   # no exotic material: the plain set
                rl = _solve_point(workspace(lsrc), point(xe, k), lsrc, SETTINGS, CPUDevice()).result
                isequal(collect(core(rl)), oe[1:EmblemC.NCORE, k]) || push!(badl, k)
            end
        end
        @test same == m && conv > 0.9m && badl == Int[]
        # Single-cell call, same stride
        s1 = zeros(NSTATE); o1 = zeros(NOUT); t1 = zeros(Cint, 1); emblem_reset_state(Cint(1), pointer(s1))
        @test emblem_solve_cell(pointer(xe, (3 - 1) * (NIN + 2K) + 1), pointer(s1), Cint(0), pointer(o1), pointer(t1)) == OK
        @test t1[1] == ste[3] && isequal(o1[1:EmblemC.NCORE], oe[1:EmblemC.NCORE, 3])
        # Capacities: stride NCIN + 2K, rows by name order = water_capacity(...; y_solid, y_melt), bitwise
        xc = zeros(EmblemC.NCIN + 2K, m)
        for k in 1:m
            xc[1:5, k] .= (xe[1, k], xe[2, k], xe[7, k], xe[8, k], 0.02)
            xc[6:9, k] .= xe[NIN+1:NIN+4, k]
        end
        oc = zeros(EmblemC.NCOUT, m); scc = zeros(Cint, m)
        @test EmblemC.emblem_capacity_cells(Cint(m), pointer(xc), pointer(oc), pointer(scc)) == OK
        @test all(1:m) do k
            w = water_capacity(xc[1, k], xc[2, k], xc[3, k], xc[4, k], 0.02, esrc;
                               y_solid = (crustx = xc[7, k], kreepx = xc[6, k]), y_melt = (crustx = xc[9, k], kreepx = xc[8, k]))
            scc[k] == Cint(CONVERGED) && oc[1, k] === w.solid && oc[2, k] === w.melt
        end
        # Invalid exotic fractions: a sum over 1, negative, NaN (solid or melt)
        xb = repeat(xe[:, 1:1], 1, 4)
        xb[NIN+1:NIN+2, 1] .= (0.7, 0.5); xb[NIN+3, 2] = -0.1; xb[NIN+2, 3] = NaN; xb[NIN+3:NIN+4, 4] .= (0.6, 0.6)
        sb = zeros(NSTATE, 4); ob = zeros(NOUT, 4); stb = zeros(Cint, 4); emblem_reset_state(Cint(4), pointer(sb))
        @test emblem_solve_cells(Cint(4), pointer(xb), pointer(sb), Cint(0), pointer(ob), pointer(stb)) == OK
        @test all(==(Cint(INVALID_INPUT)), stb) && all(isnan, ob)
        emblem_finalize()
        # Only the slices named are loaded: one of two, none (the line alone, bitwise the plain set), an unknown name
        b1 = nmbuf("kreepx")
        @test EmblemC.emblem_exotic_setup(Cint(1), pointer(b1)) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, dir), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        @test exotic_names(EmblemC.CTX[].src) == ["kreepx"] && EmblemC.CTX[].ex.slot == (1, 0, 0, 0)
        emblem_finalize()
        @test EmblemC.emblem_exotic_setup(Cint(0), Ptr{UInt8}(C_NULL)) == OK && EmblemC.NEXT_EXO[] == String[]
        @test emblem_init(Base.unsafe_convert(Cstring, dir), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        @test exotic_names(EmblemC.CTX[].src) == String[]
        m0 = 40; x0 = cells(m0; seed = 11); s0 = zeros(NSTATE, m0); o0 = zeros(NOUT, m0); t0 = zeros(Cint, m0)
        emblem_reset_state(Cint(m0), pointer(s0))
        @test emblem_solve_cells(Cint(m0), pointer(x0), pointer(s0), Cint(1), pointer(o0), pointer(t0)) == OK
        @test filter(k -> !isequal(collect(core(_solve_point(workspace(lsrc), point(x0, k), lsrc, SETTINGS, CPUDevice()).result)),
                                   o0[1:EmblemC.NCORE, k]), 1:m0) == Int[]
        emblem_finalize()
        bn = nmbuf("nope")
        @test EmblemC.emblem_exotic_setup(Cint(1), pointer(bn)) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, dir), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) ==
              EmblemC.ERR_EXOTIC
        @test EmblemC.emblem_exotic_setup(Cint(0), Ptr{UInt8}(C_NULL)) == OK && EmblemC.NEXT_EXO[] == String[]
        # Edge slices: init reads them with the named slices; rows = the Julia solves with edges, not the vertex-only ones
        fake_edges!(joinpath(dir, "coarse"), "crustx", (0.3, 0.7)); fake_edges!(joinpath(dir, "coarse"), "kreepx", (0.5,))
        @test EmblemC.emblem_exotic_setup(Cint(2), pointer(b)) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, dir), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        @test length(EmblemC.CTX[].src.ts.nodes) == 2 + 6
        gsrc = TableSource("coarse"; dir, exotic = :all); vsrc = TableSource("coarse"; dir, exotic = :all, edges = false)
        emblem_reset_state(Cint(m), pointer(se))
        @test emblem_solve_cells(Cint(m), pointer(xe), pointer(se), Cint(1), pointer(oe), pointer(ste)) == OK
        same = 0; diff = 0
        for k in 1:m
            ysol = (crustx = xe[NIN+2, k], kreepx = xe[NIN+1, k]); ymel = (crustx = xe[NIN+4, k], kreepx = xe[NIN+3, k])
            pe = Point(P = xe[1, k], T = xe[2, k], phi = xe[3, k], Oex = xe[4, k], C = xe[5, k], H = xe[6, k],
                       solid = table_solid(xe[7, k], ysol, gsrc), melt = table_solid(xe[8, k], ymel, gsrc))
            r = _solve_point(workspace(gsrc), pe, gsrc, SETTINGS, CPUDevice()).result
            same += Cint(r.status) == ste[k] && isequal(collect(core(r)), oe[1:EmblemC.NCORE, k])
            rv = _solve_point(workspace(vsrc), pe, vsrc, SETTINGS, CPUDevice()).result
            diff += !isequal(collect(core(rv)), oe[1:EmblemC.NCORE, k])
        end
        @test same == m && diff > 0
        emblem_finalize()
        @test EmblemC.emblem_exotic_setup(Cint(0), Ptr{UInt8}(C_NULL)) == OK
    end
end

# --- GPU branch: on the first functional backend the environment provides (e.g. the flavour project:
#     julia --project=EmblemC/build/flavour/cuda EmblemC/test/runtests.jl); skipped otherwise or with ARGS "nogpu"
function _detect_gpu()
    "nogpu" in ARGS && return nothing
    for (pkg, host) in ((:Metal, Sys.isapple()), (:CUDA, !Sys.isapple()), (:AMDGPU, Sys.islinux()))
        host && Base.find_package(string(pkg)) !== nothing || continue
        try
            @eval using $pkg
            Base.invokelatest(() -> getfield(Main, pkg).functional()) && return pkg
        catch
        end
    end
    return nothing
end
if _detect_gpu() === nothing
    @info "No functional GPU backend in this environment: GPU branch tests skipped"
else
    include("gpu.jl")
end
