# GPU bulk solves, host side (no KernelAbstractions: runs in CI). The kernel's code is run on the host
# (host_bulk: curves from the host stage, one pass; device_bulk: curves and consistency passes in the kernels' code,
# what a backend with Float64 runs); the launches themselves are checked in test_gpu.jl on a real backend.
using Emblem: GPUDevice, CPUDevice, GPUBatch, _precision, _full, _to, _stage!, _R_guess, _record,
              _fe_curve, _refresh, _curves, workspace, point_constants, point_terms, solve_fO2, _csat_at_root,
              top_capacity, _um_top, water_pt, _slot_csat, _slot_solve, _cpu_redo, solve_point, solve_points, PointState,
              Result, InnerResult, Settings, LiveSource, TableSource, Point, CONVERGED, DEFERRED, CLOSURE_FAILED,
              OVER_BUDGET, NOT_SOLVED, GPA_TO_BAR, select_outputs, Fix, fO2_fixed, _fix_at, _fix_type, device_stage,
              device_tables, CurveNumbers, _slot_in!, _slot_prepare!, _slot_place, _capacity_at, GROUP_NONE,
              GROUP_READY, SLOT_OK, SLOT_EDGE, SLOT_CPU
@isdefined(synthetic_set) || include("synthetic_set.jl")
@isdefined(fake_slice!) || include("exotic_fixture.jl")

struct _FakeBackend end  # stands in for a KA backend (host checks)

# --- Function barriers for @allocated
_alloc_stage(hb, ws, p, src, s, prev) = @allocated _stage!(hb, 1, ws, 1, p, src, s, prev)
_alloc_stage_fix(hb, ws, p, src, s, prev, fx) = @allocated _stage!(hb, 1, ws, 1, p, src, s, prev, fx)
_alloc_slot(args) = @allocated _slot_solve(args...)
_alloc_csat(hb, k, ts) = @allocated _slot_csat(hb, k, ts)

@testset "GPU bulk: host side" begin

    ts = synthetic_set(mktempdir()); sp = ts.spec; src = TableSource(ts); cs = sp.cs
    pts, moved = synthetic_points(80)
    s     = Settings()
    ref   = [solve_point(p, src, s) for p in pts]

    @testset "Device type" begin
        d0 = GPUDevice()
        @test isbits(d0) && d0.backend === nothing && _precision(d0) === Float32 && !_full(d0)
        d = GPUDevice(_FakeBackend(); devices = (1, 2), precision = Float64)
        @test isbits(d) && _precision(d) === Float64 && d.devices == (1, 2) && !_full(d)
    end

    @testset "Host checks" begin
        fake = GPUDevice(_FakeBackend())
        @test_throws ArgumentError solve_points(pts, src, s, GPUDevice())                    # no backend
        @test_throws ArgumentError solve_points(pts, LiveSource(), s, fake)                  # tables only
        @test_throws ArgumentError solve_points(pts, src, s, fake; batch = 0)
        @test_throws ArgumentError solve_points(pts, src, Settings(extras = select_outputs(:dIW)), fake)   # CPU-only output
        Base.get_extension(Emblem, :EmblemKernelAbstractionsExt) === nothing &&
            @test_throws ErrorException solve_points(pts, src, s, fake)                      # no backend package loaded
    end

    @testset "Conversions" begin
        o   = ref[1]
        p32 = _to(Float32, pts[1])
        @test p32 isa Point{Float32} && p32.P ≈ pts[1].P && p32.solid.w ≈ pts[1].solid.w
        r32, i32 = _to(Float32, o.result), _to(Float32, o.inner)
        @test r32 isa Result{Float32} && r32.status == o.result.status && r32.logfO2 ≈ o.result.logfO2
        @test i32 isa InnerResult{Float32} && i32.converged == o.inner.converged
        sx  = Settings(extras = select_outputs(:aH2O, :dFMQ)); s32 = _to(Float32, sx)
        @test s32 isa Settings{Float32} && s32.extras === sx.extras && s32.maxiter == sx.maxiter && s32.tol == Float32(sx.tol)
        @test _to(Float64, o.result) === o.result
    end

    @testset "Helpers" begin
        @test _cpu_redo(DEFERRED) && _cpu_redo(CLOSURE_FAILED) && !_cpu_redo(CONVERGED) && !_cpu_redo(OVER_BUDGET)
    end

    # Each slot = the CPU pieces: curves at the R guess (cold) or the previous step's R (seeded), seed; the solubility
    # from the slot's stored pieces = top_capacity on the CPU record at any Fe³⁺/ΣFe, bitwise
    @testset "Host stage = CPU pieces" begin
        ws, ws2 = workspace(src), workspace(src)
        hb = GPUBatch(Float64, Float64, s, sp, length(pts))
        bR, bfe, bwc, brec, bcs, bsd = (Int[] for _ in 1:6)                  # failing points, one list per check
        for (k, p) in enumerate(pts)
            prev = isodd(k) ? nothing : PointState(ref[k])
            _stage!(hb, k, ws, k, p, src, s, prev)
            seeded = prev !== nothing && prev.result.status == CONVERGED
            pc  = point_constants(p.P * GPA_TO_BAR, p.T)
            rec = _record(ws2, p, src); fe = _fe_curve(ws2, rec.scan)
            R   = seeded ? prev.R : _R_guess(p, pc, s, rec, fe)
            hb.ok[k] && hb.idx[k] == k && hb.R[k] == R || push!(bR, k)
            hb.W[k, :] == fe.w && hb.Fv[k, :] == fe.f && hb.M[k, :] == fe.metal && hb.wfl[k] == fe.w_floor ||
                push!(bfe, k)
            rec, _, wc = _curves(ws2, p, src, R)
            m = hb.nw[k]
            m == length(wc.la) && hb.LA[k, 1:m] == wc.la && hb.LC[k, 1:m] == wc.lC || push!(bwc, k)
            wp = water_pt(rec.P, rec.T)
            hb.cP[k] == rec.P && hb.cT[k] == rec.T && hb.db[k] === rec.db && hb.DR[k, :] == rec.deep || push!(brec, k)
            Rk = vcat(sp.Rw, sp.Ru, -1.5, -0.3, 0.07, 0.45, 0.93, 1.0)
            all(Rk) do R
                hb.Rs[k] = R
                _slot_csat(hb, k, src.ts) === top_capacity(rec, _um_top(ws2, rec, p, R, src), R, cs, wp)
            end || push!(bcs, k)
            (seeded ? hb.seedr[k] === prev.result : hb.seedr[k].status == NOT_SOLVED) || push!(bsd, k)
        end
        @test bR == Int[]                                                     # staged, R guess or previous R
        @test bfe == Int[]                                                    # Fe curve
        @test bwc == Int[]                                                    # water curve
        @test brec == Int[]                                                   # record P, T, db, deep
        @test bcs == Int[]                                                    # solubility = top_capacity, bitwise
        @test bsd == Int[]                                                    # seed
    end

    # The curve stage as a device builds it (gpu_prepare.jl: its kernel's code, here on the host's arrays) = the host
    # stage at the same Fe³⁺/ΣFe: every row bitwise, the seed too, in a Float64 and in a Float32 batch, cold, seeded
    # and at an imposed fO2, on the line and with exotic slices (the stencil bitwise the host's). A cold slot's water
    # curve starts at Rsol on the device (the CPU solve's first pass) and at an estimate on the host: the host's is
    # given to the device here. The water curve bitwise too, its DHMS ramp nodes included: the device walks the pair
    # lines' envelope the host takes the pair changes from. Its solubility at any Fe³⁺/ΣFe = _slot_csat, bitwise
    @testset "Device stage = host stage" begin
        es = exotic_source(mktempdir()); ep = exotic_points(120, es)
        for (S, P, rf) in ((src, pts, ref), (es, ep, [solve_point(p, es, s) for p in ep]))
            t, q = S.ts, S.ts.spec
            @test device_stage(t)
            tb, cn = device_tables(t), CurveNumbers(t)
            n      = length(P)
            for T in (Float64, Float32), fx in (Fix(), Fix(fO2 = -8.0))
                sT, FX = _to(T, s), _fix_type(T, fx)
                hb, hd = GPUBatch(T, Float64, sT, q, n, FX), GPUBatch(T, Float64, sT, q, n, FX)
                ws     = workspace(S)
                o, wk  = device_rows(hd, q)
                bR0, brow, bst, bwc, bcs = (Int[] for _ in 1:5)               # failing points, one list per check
                for (k, p) in enumerate(P)
                    prev = isodd(k) ? nothing : PointState(rf[k])
                    _stage!(hb, k, ws, k, p, S, s, prev, fx)
                    _slot_in!(hd, k, k, p, s, prev, fx)
                    if isnan(hd.R[k]) && !fO2_fixed(fx)                       # cold: Rsol, then at the host's estimate
                        _slot_prepare!(k, o, wk, hd.raw, hd.fix, tb, cn, s)
                        hd.R[k] == cn.Rsol || push!(bR0, k)
                        hd.R[k] = hb.R[k]; hd.flag[k] = SLOT_OK; o.grp[k] = GROUP_NONE
                    end
                    _slot_prepare!(k, o, wk, hd.raw, hd.fix, tb, cn, s)
                    o.grp[k] == GROUP_READY && (hd.flag[k] == SLOT_EDGE) == hb.oog[k] && hd.R[k] == hb.R[k] &&
                        same(hd.pts[k], hb.pts[k]) && same(hd.pcs[k], hb.pcs[k]) && hd.W[k, :] == hb.W[k, :] &&
                        hd.Fv[k, :] == hb.Fv[k, :] && hd.M[k, :] == hb.M[k, :] && hd.wfl[k] == hb.wfl[k] &&
                        hd.qfm[k] == hb.qfm[k] && isequal(hd.emog[k], hb.emog[k]) && hd.seedr[k] === hb.seedr[k] ||
                        push!(brow, k)
                    pl = _slot_place(hd.raw[k], cn, tb)
                    pl.st === hb.st[k] || push!(bst, k)
                    m = hb.nw[k]
                    hd.nw[k] == m && hd.LA[k, 1:m] == hb.LA[k, 1:m] && hd.LC[k, 1:m] == hb.LC[k, 1:m] || push!(bwc, k)
                    all((hb.R[k], -1.5, -0.3, 0.07, 0.45, 0.93, 1.0)) do R
                        hb.Rs[k] = R
                        _capacity_at(pl, Float64(hb.Rs[k]), tb, cn) === _slot_csat(hb, k, t)
                    end || push!(bcs, k)
                end
                @test bR0 == Int[]                                            # cold: the first curve at Rsol
                @test brow == Int[]                                           # point, constants, Fe curve, R, flag, seed
                @test bst == Int[]                                            # exotic stencil
                @test bwc == Int[]                                            # water curve
                @test bcs == Int[]                                            # solubility at any Fe³⁺/ΣFe
            end
        end
    end

    # The device scheme (device_bulk: the curves and the CPU's consistency passes in the kernels' code) = the CPU
    # solve: same statuses, roots, solubilities and state to roundoff in Float64, to Float32 resolution in Float32;
    # cold, seeded, with exotic slices (line points bitwise the line's set alone). What the joint solve leaves =
    # CPU full solve
    @testset "Device scheme = CPU solve" begin
        cpu = [r.result for r in ref]; n = length(pts)
        ok  = [k for k in eachindex(pts) if cpu[k].status == CONVERGED]
        out, hb, nsv = device_bulk(pts, src, s, Float64)
        @test filter(k -> out[k].status != cpu[k].status, eachindex(pts)) == Int[]
        @test length(ok) >= 70 && count(>(1), nsv) >= 3                       # some slots take a second pass
        @test maximum(k -> abs(out[k].logfO2 - cpu[k].logfO2), ok) < 1e-9
        @test maximum(k -> abs(out[k].Csat_solid / cpu[k].Csat_solid - 1), ok) < 1e-9
        @test maximum(k -> abs(out[k].H_solid - cpu[k].H_solid), ok) < 1e-12
        # Seeded step: the state carries the CPU's Fe³⁺/ΣFe and results
        st, sc = fill(PointState{Float64}(s), n), [PointState(o) for o in ref]
        device_bulk(pts, src, s, Float64; state = st)
        @test all(k -> abs(st[k].R - ref[k].R) <= 1e-12, ok)
        o2, _, n2 = device_bulk(moved, src, s, Float64; state = st); c2 = solve_points(moved, src, s; state = sc)
        @test all(k -> o2[k].status == c2[k].status, eachindex(pts))
        ok2 = [k for k in eachindex(pts) if c2[k].status == CONVERGED]
        @test maximum(k -> abs(o2[k].logfO2 - c2[k].logfO2), ok2) < 1e-9
        @test all(k -> abs(st[k].R - sc[k].R) <= 1e-12, ok2)
        # Forced hand-back (the joint solve cannot converge in 4 iterations a run): those re-solved on the CPU
        hard = Settings(inner_maxiter = 2)
        oh, hh, _ = device_bulk(pts[1:20], src, hard, Float64)
        redo = filter(k -> _cpu_redo(hh.res[k].status), 1:20)
        @test length(redo) >= 5
        @test all(same(oh[k], solve_point(pts[k], src, hard).result) for k in redo)
        # A solid the set does not hold: left to the CPU solve, which reports it (as the CPU bulk)
        fan = Composition(Emblem.SVector{Emblem.N_OXIDES,Float64}(FAN_T))
        off = [Point(P = p.P, T = p.T, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = fan, melt = p.melt)
               for p in pts[1:3]]
        oo, ho, _ = device_bulk(off, src, s, Float64)
        @test all(==(SLOT_CPU), ho.flag[1:3]) && all(r -> r.status == NOT_SOLVED, oo)
        # Float32 kernel: same statuses (non-converged ones go to the CPU), roots to Float32 resolution
        o32, _, _ = device_bulk(pts, src, s, Float32)
        @test all(k -> o32[k].status == cpu[k].status, eachindex(pts))
        @test maximum(k -> abs(o32[k].logfO2 - cpu[k].logfO2), ok) < 1e-2
        # Exotic slices
        dx = mktempdir(); es = exotic_source(dx); none = TableSource("bulk"; dir = dx, exotic = ())
        ep = exotic_points(120, es); ce = solve_points(ep, es, s)
        oke = [k for k in eachindex(ep) if ce[k].status == CONVERGED]
        for T in (Float64, Float32)
            oe, _, _ = device_bulk(ep, es, s, T)
            @test filter(k -> oe[k].status != ce[k].status, eachindex(ep)) == Int[]
            ftol, ctol = T === Float64 ? (1e-9, 1e-9) : (1e-2, 1e-3)
            @test length(oke) >= 100 && maximum(k -> abs(oe[k].logfO2 - ce[k].logfO2), oke) < ftol
            @test maximum(k -> abs(oe[k].Csat_solid / ce[k].Csat_solid - 1), oke) < ctol
            ln = 1:6:120; ol, _, _ = device_bulk(ep[ln], none, s, T)
            @test all(same(oe[k], ol[j]) for (j, k) in enumerate(ln))
        end
        # Imposed intensives: every set of modes = the CPU solve (a point the Fix cannot take: unsolved on both)
        low = [k for k in eachindex(pts) if pts[k].P < s.fluid_Pmax]
        fO2 = [Fix(fO2 = cpu[k].status == CONVERGED ? cpu[k].logfO2 + 0.3 : -8.0) for k in eachindex(pts)]
        for (fx0, ix) in ((Fix(aC = :saturated, fH2 = 100.0), low),
                          (Fix(aC = :saturated, fH2 = 100.0, n = 1e-4, open = :O), low), (fO2, eachindex(pts)),
                          (Fix(fO2 = -8.0, fH2 = 10.0), low), (Fix(aC = 0.1), eachindex(pts)))
            P  = pts[ix]
            fx = fx0 isa Fix ? fx0 : fx0[ix]
            cf = solve_points(P, src, s; fix = fx); od, _, _ = device_bulk(P, src, s, Float64; fix = fx)
            @test all(k -> od[k].status == cf[k].status, eachindex(P))
            okf = [k for k in eachindex(P) if cf[k].status == CONVERGED]
            @test !isempty(okf) && maximum(k -> abs(od[k].logfO2 - cf[k].logfO2), okf) < 1e-9
        end
    end

    # The kernels' code (Float64, on the host; closed system: the joint solve in stages) = an independent single pass
    # of the full profile at the slot's R: same root and hosts, the solubility looked up on the table = its exact value
    # at the root's Fe³⁺/ΣFe; re-solves (what the joint solve leaves) = CPU full solve
    @testset "Kernel code = single corrected pass" begin
        out, hb = host_bulk(pts, src, s, Float64)
        ws = workspace(src); nk = 0; nsame = 0; nbit = 0
        bredo, bres, bcs = Int[], Int[], Int[]                                 # failing points
        for (k, p) in enumerate(pts)
            hb.ok[k] || continue
            if _cpu_redo(hb.res[k].status)
                same(out[k], ref[k].result) || push!(bredo, k)
                continue
            end
            pc = point_constants(p.P * GPA_TO_BAR, p.T)
            rec, fe, wc = _curves(ws, p, src, hb.R[k]); tm = point_terms(p, pc, s, fe, wc)
            r  = _csat_at_root(ws, p, src, cs, rec, tm, solve_fO2(p, pc, s, tm, CPUDevice()).result)
            out[k].status == r.status && isapprox(out[k].logfO2, r.logfO2; atol = 1e-12) &&
                isapprox(out[k].H_solid, r.H_solid; rtol = 1e-10) || push!(bres, k)  # views vs vectors: round-off
            isapprox(out[k].Csat_solid, r.Csat_solid; rtol = 1e-9) || push!(bcs, k)    # exact at the root
            out[k].logfO2 === r.logfO2 && (nsame += 1; nbit += out[k].Csat_solid === r.Csat_solid)
            nk += out[k].status == CONVERGED
        end
        @test bredo == Int[]                                                  # re-solves = CPU full solve
        @test bres == Int[]
        @test bcs == Int[]
        @test nk >= 70 && nsame >= 50 && nbit == nsame                                    # same root: same solubility
        # Forced hand-back (the joint solve cannot converge in 4 iterations a run): those re-solved on the CPU
        hard = Settings(inner_maxiter = 2)
        oh, hh = host_bulk(pts[1:20], src, hard, Float64)
        redo = filter(k -> _cpu_redo(hh.res[k].status), 1:20)
        @test length(redo) >= 5
        @test all(same(oh[k], solve_point(pts[k], src, hard).result) for k in redo)
        # Seeded step: state carries the slot's R and results
        st = [PointState(o) for o in ref]
        o2, h2 = host_bulk(moved, src, s, Float64; state = st)
        @test all(k -> same(st[k].result, o2[k]), eachindex(pts))
        @test all(k -> _cpu_redo(h2.res[k].status) || st[k].R == h2.R[k], eachindex(pts))
        # Float32 kernel: same statuses (non-converged ones go to the CPU), roots to Float32 resolution
        o32, _ = host_bulk(pts, src, s, Float32)
        @test all(k -> o32[k].status == out[k].status, eachindex(pts))
        @test maximum(abs(o32[k].logfO2 - out[k].logfO2) for k in eachindex(pts) if out[k].status == CONVERGED) < 1e-2
    end

    # Exotic slices through the stage and the kernel's code: statuses as the CPU, line points bitwise the line alone
    @testset "Exotic slices" begin
        dx = mktempdir(); es = exotic_source(dx); none = TableSource("bulk"; dir = dx, exotic = ())
        ep = exotic_points(120, es); cpu = solve_points(ep, es, s)
        out, hb = host_bulk(ep, es, s, Float64)
        @test filter(k -> out[k].status != cpu[k].status, eachindex(ep)) == Int[]
        ok = [k for k in eachindex(ep) if cpu[k].status == CONVERGED]
        @test length(ok) >= 100 && maximum(k -> abs(out[k].logfO2 - cpu[k].logfO2), ok) < 0.1   # single R pass
        ln = 1:6:120; ol, _ = host_bulk(ep[ln], none, s, Float64)
        @test all(same(out[k], ol[j]) for (j, k) in enumerate(ln))
        ws = workspace(es); _alloc_stage(hb, ws, ep[3], es, s, nothing); _alloc_csat(hb, 3, es.ts)
        @test _alloc_stage(hb, ws, ep[3], es, s, nothing) == 0 && _alloc_csat(hb, 3, es.ts) == 0
    end

    @testset "Allocations and inference" begin
        ws = workspace(src); s32 = _to(Float32, s)
        hb = GPUBatch(Float32, Float64, s32, sp, 2)
        prev = PointState(ref[2])
        _alloc_stage(hb, ws, pts[1], src, s, nothing); _alloc_stage(hb, ws, moved[2], src, s, prev)
        @test _alloc_stage(hb, ws, pts[1], src, s, nothing) == 0
        @test _alloc_stage(hb, ws, moved[2], src, s, prev) == 0
        hb.Rs[1] = 0.05f0; _alloc_csat(hb, 1, src.ts)
        @test _alloc_csat(hb, 1, src.ts) == 0 && (@inferred _slot_csat(hb, 1, src.ts)) isa Float64
        @static if RUN_JET
            # EMBLEM code only: the Point constructor's error message (throw path) dispatches inside Base's show
            JET.@test_opt target_modules = (Emblem,) _stage!(hb, 1, ws, 1, pts[1], src, s, nothing)
            JET.@test_opt target_modules = (Emblem,) _stage!(hb, 2, ws, 2, moved[2], src, s, prev)
            hf = GPUBatch(Float32, Float64, s32, sp, 2, _fix_type(Float32, Fix(fO2 = -8.0)))   # _slot_solve: Fix modes only
            JET.@test_opt _slot_solve(1, hf.pts, hf.pcs, s32, hf.seedr, hf.seedi, hf.W, hf.Fv, hf.M, hf.wfl, hf.qfm, hf.emog,
                                      hf.LA, hf.LC, hf.nw, Float32.(sp.R), hf.fix, Emblem.MeltMemory(Float32, length(hf.pts)))
            JET.@test_opt _slot_csat(hb, 1, src.ts)
        end
    end

    # Imposed intensives (Fix) on the GPU path: one kernel per set of modes, the slot's Fix in the kernel precision
    @testset "Fix: kernel code = CPU solve, contract" begin
        low = [k for k in eachindex(pts) if pts[k].P < s.fluid_Pmax]          # fH2 can be imposed
        fO2 = [Fix(fO2 = ref[k].result.status == CONVERGED ? ref[k].result.logfO2 + 0.3 : -8.0) for k in eachindex(pts)]
        cases = ((Fix(aC = :saturated, fH2 = 100.0), low), (Fix(aC = :saturated, fH2 = 100.0, n = 1e-4, open = :O), low),
                 (fO2, eachindex(pts)), (Fix(fO2 = -8.0, fH2 = 10.0), low), (Fix(aC = 0.1), eachindex(pts)))
        bst, bok, bR, bf, bn32, bf32 = (Int[] for _ in 1:6)                  # failing modes (index in cases)
        ba0, ba1, bas = (Tuple{Int,DataType}[] for _ in 1:3)                  # failing (mode, precision): 0 B
        for (m, (fx0, ix)) in enumerate(cases)
            P  = pts[ix]
            fx = fx0 isa Fix ? fx0 : fx0[ix]
            cpu = solve_points(P, src, s; fix = fx)
            out, hb = host_bulk(P, src, s, Float64; fix = fx)
            all(k -> out[k].status == cpu[k].status, eachindex(P)) || push!(bst, m)
            ok = [k for k in eachindex(P) if cpu[k].status == CONVERGED]
            !isempty(ok) || push!(bok, m)
            # Fixed fO2: the slot's water curve is built at that fO2, as solve_at_fO2 does (one exact R step)
            fO2_fixed(_fix_at(fx, 1)) && (all(k -> isequal(hb.R[k], solve_point(P[k], src, s; fix = _fix_at(fx, k)).R),
                                              eachindex(P)) || push!(bR, m))
            maximum(k -> abs(out[k].logfO2 - cpu[k].logfO2), ok) < 5e-2 || push!(bf, m)
            o32, _ = host_bulk(P, src, s, Float32; fix = fx)
            ok32 = [k for k in ok if o32[k].status == CONVERGED]
            length(ok32) >= length(ok) - 2 || push!(bn32, m)
            maximum(k -> abs(o32[k].logfO2 - out[k].logfO2), ok32) < 1e-2 || push!(bf32, m)
            # Contract per mode and precision: staging 0 B, the kernel's code inferred, 0 B, dispatch-free
            for T in (Float64, Float32)
                ws = workspace(src); sT = _to(T, s); Rax = T.(sp.R)
                hb1 = GPUBatch(T, Float64, sT, sp, 1, _fix_type(T, fx)); f1 = _fix_at(fx, 1)
                prev = PointState(solve_point(P[1], src, s; fix = f1))
                _alloc_stage_fix(hb1, ws, P[1], src, s, prev, f1)
                _alloc_stage_fix(hb1, ws, P[1], src, s, nothing, f1) == 0 || push!(ba0, (m, T))
                _alloc_stage_fix(hb1, ws, P[1], src, s, prev, f1) == 0 || push!(ba1, (m, T))
                args = (1, hb1.pts, hb1.pcs, sT, hb1.seedr, hb1.seedi, hb1.W, hb1.Fv, hb1.M, hb1.wfl, hb1.qfm, hb1.emog,
                        hb1.LA, hb1.LC, hb1.nw, Rax, hb1.fix, Emblem.MeltMemory(T, 1))
                _alloc_slot(args)
                _alloc_slot(args) == 0 || push!(bas, (m, T))
                @test (@inferred _slot_solve(args...)) isa Tuple{Result{T},InnerResult{T},T}
                @static if RUN_JET
                    JET.@test_opt target_modules = (Emblem,) _stage!(hb1, 1, ws, 1, P[1], src, s, nothing, f1)
                    JET.@test_opt _slot_solve(args...)
                end
            end
        end
        @test bst == Int[]                                                    # statuses = CPU
        @test bok == Int[]                                                    # some converged
        @test bR == Int[]                                                     # fixed fO2: R as solve_point
        @test bf == Int[]                                                     # single R pass vs the CPU's R passes
        @test bn32 == Int[]                                                   # Float32: converged
        @test bf32 == Int[]                                                   # Float32: roots
        @test ba0 == Tuple{Int,DataType}[]                                    # staging, cold: 0 B
        @test ba1 == Tuple{Int,DataType}[]                                    # staging, seeded: 0 B
        @test bas == Tuple{Int,DataType}[]                                    # kernel code: 0 B
        # A Fix the point cannot take is refused on the host (the point unsolved, as on the CPU), never in the kernel
        deep = [p for p in pts if p.P > s.fluid_Pmax][1:3]
        o, h = host_bulk(deep, src, s, Float32; fix = Fix(fH2 = 10.0))
        @test all(r -> r.status == NOT_SOLVED, o) && !any(h.ok[1:3])
    end
end
