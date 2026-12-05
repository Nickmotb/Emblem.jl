# EmblemC entry points called as Julia functions on the :coarse tables identical to EMBLEM's own point solves,
# warm starts, imposed fO2 in each frame, invalid input, timing counters, per-call allocation.
using EmblemC, Emblem, Test
using Emblem: _solve_point, _solve_at_fO2, _with_fO2, Fix, PointState, CPUDevice, CONVERGED, INVALID_INPUT, table_solid,
              workspace, logfO2_IW, GPA_TO_BAR, water_capacity, delta_IW
using EmblemC: NIN, NOUT, NSTATE, SETTINGS, OK, FRAME_ABS, FRAME_DFMQ, FRAME_DIW, emblem_init, emblem_layout,
               emblem_reset_state, emblem_solve_cells, emblem_solve_cell, emblem_solve_cells_at_fO2, emblem_last_timing,
               emblem_device_info, emblem_finalize, emblem_settings

const GEN = joinpath(pkgdir(Emblem), "gen")
const IUS = findfirst(==(:solve_us), EmblemC.EXTRA_NAMES)

# --- n cells over the upper mantle and transition zone, with melt and volatiles in part of them
function cells(n; seed = 1)
    r = seed
    rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
    x = zeros(NIN, n)
    for k in 1:n
        P = 0.5 + 20rnd(); T = 1200 + 600rnd()
        x[:, k] .= (P, T, rnd() < 0.3 ? 0.1rnd() : 0.0, 2e-4rnd() - 5e-5, 1e-3rnd(), 2e-3rnd(), rnd(), 1.0)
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
        nconv = 0
        for k in 1:n
            ref = _solve_point(ws, point(x, k), src, SETTINGS, CPUDevice()).result
            @test status[k] == Cint(ref.status)
            @test isequal(collect(core(ref)), out[1:length(EmblemC.CORE_NAMES), k])
            ex = [v for (j, v) in enumerate(ref.extras) if j != IUS]   # wall time aside: run-dependent
            @test isequal(ex, [out[length(EmblemC.CORE_NAMES)+j, k] for j in eachindex(ref.extras) if j != IUS])
            @test isfinite(out[EmblemC.OUT_US, k]) && out[EmblemC.OUT_US, k] > 0
            @test out[end, k] == x[4, k]
            nconv += ref.status == CONVERGED
        end
        @test nconv >= 0.9n
        t = zeros(EmblemC.NTIMING); @test emblem_last_timing(pointer(t)) == OK
        @test t[5] == n && t[4] == 0 && t[9] == 0                     # all cold (blank states), none handed back
    end

    @testset "Seeded = seeded solve_point" begin
        x2 = copy(x); x2[2, :] .+= 10.0; x2[6, :] .*= 1.05               # next step: warmer, a little wetter
        prev = [unsafe_load(Ptr{EmblemC.STATE_T}(pointer(st, (k - 1) * NSTATE + 1))) for k in 1:n]
        @test emblem_solve_cells(Cint(n), pointer(x2), pointer(st), Cint(1), pointer(out), pointer(status)) == OK
        for k in 1:n
            prev[k].result.status == CONVERGED || continue
            ref = _solve_point(ws, point(x2, k), src, SETTINGS, CPUDevice(), prev[k]).result
            ref.status == CONVERGED || continue                       # the library retried it cold
            @test isequal(collect(core(ref)), out[1:length(EmblemC.CORE_NAMES), k])
        end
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
            for k in 1:m
                ref = _solve_at_fO2(ws, point(xs, k), src, SETTINGS, _with_fO2(Fix(), fo[k] + shift(k)), CPUDevice())
                @test isequal(ref.result.logfO2, of[1, k]) && isequal(Float64(ref.Oex), of[end, k])
            end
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
        x1 = [x[1, k], x[2, k], x[7, k], x[8, k], Emblem.solid_R(sol.record.scan, tm.iron_solid, sol.result.logfO2)]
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
        v(a...) = collect(Float64, a)
        @test emblem_settings(pointer(v(-1.0, NaN, NaN))) == EmblemC.ERR_ARGUMENT     # Pmax > 0
        @test emblem_settings(pointer(v(NaN, 1.0, NaN))) == EmblemC.ERR_ARGUMENT      # X ceilings in (0, 1)
        @test emblem_settings(pointer(v(10.0, NaN, 0.2))) == OK
        @test emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, "coarse"), Cint(1), Cint(64)) == OK
        s = EmblemC.CTX[].settings
        @test s.fluid_Pmax == 10.0 && s.XCO2_max == SETTINGS.XCO2_max && s.XH2_max == 0.2 && s.extras == SETTINGS.extras
        @test emblem_settings(pointer(v(NaN, NaN, NaN))) == EmblemC.ERR_ARGUMENT      # after init: refused
        m = 60; xm = x[:, 1:m]; sm = zeros(NSTATE, m); om = zeros(NOUT, m); stm = zeros(Cint, m)
        emblem_reset_state(Cint(m), pointer(sm))
        @test emblem_solve_cells(Cint(m), pointer(xm), pointer(sm), Cint(1), pointer(om), pointer(stm)) == OK
        nd = 0
        for k in 1:m
            ref = _solve_point(ws, point(xm, k), src, s, CPUDevice()).result
            @test isequal(collect(core(ref)), om[1:length(EmblemC.CORE_NAMES), k])
            nd += !isequal(ref.logfO2, _solve_point(ws, point(xm, k), src, SETTINGS, CPUDevice()).result.logfO2)
        end
        @test nd > 0                                                  # cells above 10 GPa see the lower fluid_Pmax
        @test emblem_finalize() == OK
        @test emblem_settings(pointer(v(NaN, NaN, NaN))) == OK && EmblemC.NEXT[] == SETTINGS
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
