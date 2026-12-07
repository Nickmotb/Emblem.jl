# GPU branch of the entry points (included by runtests.jl when a GPU backend is loaded and functional): the rows are
# Emblem's GPU bulk path plus the host-filled ones; statuses as the CPU path; invalid cells, seeding, states
# interchangeable with the CPU path (handoff 6b), device failure, the A/B, per-call allocations.
using Emblem: GPUDevice, _T_floor
using EmblemC: NCORE, RES_T, DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU, ERR_ARGUMENT, CELL_ERROR, GPU_HOOK, PROBE_MIN

ginit(mode, prec; dir = GEN) = GC.@preserve dir emblem_init(Base.unsafe_convert(Cstring, dir),
                                                            Base.unsafe_convert(Cstring, "coarse"), Cint(mode), Cint(prec))
ginfo() = (d = zeros(EmblemC.NDEVICE); emblem_device_info(pointer(d)); d)
gtiming() = (t = zeros(EmblemC.NTIMING); emblem_last_timing(pointer(t)); t)
gsolve!(x, st, sd, out, status) = GC.@preserve x st out status emblem_solve_cells(Cint(size(x, 2)), pointer(x),
                                                                                 pointer(st), Cint(sd), pointer(out), pointer(status))
blank(n) = (st = zeros(NSTATE, n); GC.@preserve st emblem_reset_state(Cint(n), pointer(st)); st)
rows_equal(a, b) = all(j -> j == EmblemC.OUT_US || isequal(a[j], b[j]), 1:NOUT)          # solve_us: wall time

# --- Cells whose rows or status are not the CPU path's from the same states (leaves the library on the CPU)
function cpu_mismatches(x, st, out, status)
    n = size(x, 2); oc = zeros(NOUT, n); sc = zeros(Cint, n)
    ginit(DEVICE_CPU, 64) == OK && gsolve!(x, st, 1, oc, sc) == OK || return collect(1:n)
    return filter(k -> !(sc[k] == status[k] && rows_equal(out[:, k], oc[:, k])), 1:n)
end

@testset "GPU branch ($(typeof(GPU_HOOK[])))" begin
    n  = 3000
    x  = cells(n); for k in 97:97:n; x[2, k] = 450.0; end                                 # some below the T floor
    x2 = copy(x); x2[2, :] .+= 10.0                                                      # next step: 10 K warmer
    xi = copy(x); xi[1, 5] = -1.0; xi[7, 9] = 2.0; xi[3, 11] = NaN                       # three invalid cells

    @testset "Setup: precision, device info" begin
        @test ginit(DEVICE_GPU, 48) == ERR_ARGUMENT
        @test ginit(DEVICE_GPU, 64) == OK
        d = ginfo()
        @test d[1] == DEVICE_GPU && d[2] == EmblemC.REASON_REQUESTED && d[5] == 0 && d[4] > 0
        @test d[8] == (EmblemC.gpu_float64(GPU_HOOK[].adapter) ? 64 : 32)
        @test GPU_HOOK[] isa EmblemC.GPUSolver
    end

    @testset "Rows = Emblem's GPU bulk path, solve_us filled; statuses as the CPU path" begin
        st = blank(n); out = zeros(NOUT, n); status = zeros(Cint, n)
        @test gsolve!(x, st, 1, out, status) == OK
        src = EmblemC.CTX[].src
        pts = [last(EmblemC._point(pointer(x), k, src, EmblemC.CTX[].ex)) for k in 1:n]
        ref = Vector{RES_T}(undef, n); rs = [PointState{Float64}(SETTINGS) for _ in 1:n]
        Emblem._gpu_points!(ref, pts, src, SETTINGS, GPU_HOOK[].dev, rs, Threads.nthreads(), 2^16, Fix())
        same = 0
        for k in 1:n
            r = ref[k]
            exp = [collect(getfield(r, i) for i in 3:2+NCORE); collect(r.extras); x[4, k]]
            same += status[k] == Cint(r.status) && rows_equal(out[:, k], exp) && out[EmblemC.OUT_US, k] > 0
        end
        @test same == n
        t = gtiming()
        @test t[8] == DEVICE_GPU && t[5] == n && t[4] == 0
        # The CPU path: statuses
        @test ginit(DEVICE_CPU, 64) == OK
        sc = blank(n); oc = zeros(NOUT, n); stc = zeros(Cint, n)
        @test gsolve!(x, sc, 1, oc, stc) == OK
        @test count(stc .== status) >= n - 3
    end

    @testset "Invalid cells (gather / scatter), seeded and cold calls" begin
        @test ginit(DEVICE_GPU, 64) == OK
        st = blank(n); out = zeros(NOUT, n); status = zeros(Cint, n)
        @test gsolve!(xi, st, 1, out, status) == OK
        @test all(k -> status[k] == Cint(INVALID_INPUT) && all(isnan, out[:, k]), (5, 9, 11))
        @test count(status .== Cint(CONVERGED)) >= 0.9n
        s1 = copy(st)
        xi2 = copy(x2); xi2[:, [5, 9, 11]] .= xi[:, [5, 9, 11]]
        @test gsolve!(xi2, st, 1, out, status) == OK                                    # seeded from the GPU states
        t = gtiming()
        @test t[4] >= 0.9n && t[4] + t[5] - t[6] == n - 3
        @test all(k -> status[k] == Cint(INVALID_INPUT), (5, 9, 11))
        @test gsolve!(x2, copy(s1), 0, out, status) == OK                               # seeded = 0: all cold
        @test gtiming()[4] == 0
    end

    @testset "State interchange CPU <-> GPU" begin
        m = 400; xs, xs2 = x[:, 1:m], x2[:, 1:m]
        function sequence(seq)
            st = blank(m); out = zeros(NOUT, m); status = zeros(Cint, m)
            for (dev, xx, single) in seq
                @test ginit(dev, 64) == OK
                if single                                                               # Darcy-style single cells
                    GC.@preserve xx st out status for k in 1:m
                        emblem_solve_cell(pointer(xx, (k - 1) * NIN + 1), pointer(st, (k - 1) * NSTATE + 1), Cint(1),
                                          pointer(out, (k - 1) * NOUT + 1), pointer(status, k))
                    end
                else
                    gsolve!(xx, st, 1, out, status)
                end
            end
            return out, status
        end
        cpu = sequence(((DEVICE_CPU, xs, false), (DEVICE_CPU, xs2, true), (DEVICE_CPU, xs, false)))
        for seq in (((DEVICE_GPU, xs, false), (DEVICE_CPU, xs2, true), (DEVICE_GPU, xs, false)),
                    ((DEVICE_CPU, xs, false), (DEVICE_GPU, xs2, false), (DEVICE_CPU, xs, true)))
            o, s = sequence(seq)
            ok = findall((s .== Cint(CONVERGED)) .& (cpu[2] .== Cint(CONVERGED)))
            @test count(s .== cpu[2]) >= m - 2
            @test maximum(k -> abs(o[1, k] - cpu[1][1, k]), ok) < 0.1                  # one water-curve pass on the GPU
        end
        @test ginit(DEVICE_GPU, 64) == OK
        st = blank(m); out = zeros(NOUT, m); status = zeros(Cint, m)
        @test gsolve!(xs, st, 1, out, status) == OK && gtiming()[4] == 0                # reset states: cold on the GPU
    end

    @testset "Device failure: the call on the CPU, OK, CPU from then on" begin
        @test ginit(DEVICE_GPU, 64) == OK
        s = GPU_HOOK[]
        GPU_HOOK[] = EmblemC.GPUSolver(s.adapter, GPUDevice(EmblemC.gpu_backend(s.adapter); devices = (99,),
                                                            precision = EmblemC._precision(s.dev)), s.mode, s.batch)
        st = blank(n); out = zeros(NOUT, n); status = zeros(Cint, n)
        @test gsolve!(x, st, 1, out, status) == OK
        d = ginfo()
        @test d[1] == DEVICE_CPU && d[2] == EmblemC.REASON_GPU_FAILED && gtiming()[8] == DEVICE_CPU
        @test count(status .== Cint(CONVERGED)) >= 0.9n
        GPU_HOOK[] = s
        @test cpu_mismatches(x, blank(n), out, status) == Int[]                          # the CPU path's rows
    end

    # A cold step (not compared), then seeded steps: the first on the CPU, the next on the GPU, then decided
    @testset "A/B: AUTO decides at the call size, GPU mode stays on the GPU" begin
        for (mode, prec) in ((DEVICE_AUTO, 64), (DEVICE_AUTO, 32), (DEVICE_GPU, 64))
            @test ginit(mode, prec) == OK
            d = ginfo(); @test d[1] == DEVICE_GPU && d[5] == (mode == DEVICE_GPU ? 0 : PROBE_MIN)
            st = blank(n); s0 = Matrix{Float64}[]; outs = Matrix{Float64}[]; stats = Vector{Cint}[]
            devs = map((x, x2, x)) do xx
                push!(s0, copy(st)); push!(outs, zeros(NOUT, n)); push!(stats, zeros(Cint, n))
                gsolve!(xx, st, 1, outs[end], stats[end]); gtiming()[8]
            end
            d = ginfo()
            @test devs == (DEVICE_GPU, DEVICE_CPU, DEVICE_GPU)                           # cold, CPU probe, GPU probe
            @test all(s -> count(s .== Cint(CONVERGED)) >= 0.9n, stats)
            @test GPU_HOOK[].ab.phase == 2 && GPU_HOOK[].ab.n == n && d[6] > 0 && d[7] > 0
            if mode == DEVICE_AUTO
                @test d[1] == (d[7] > d[6] ? DEVICE_GPU : DEVICE_CPU) && d[5] == (d[7] > d[6] ? n : Inf)
            else
                @test d[1] == DEVICE_GPU && d[5] == 0
            end
            @test cpu_mismatches(x2, s0[2], outs[2], stats[2]) == Int[]                  # the CPU probe: the CPU path's rows
        end
    end

    # Exotic slices (the stencil is read on the host): rows = Emblem's GPU bulk path, statuses as the CPU path
    @testset "Exotic slices by name" begin
        dir = mktempdir(); cp(joinpath(GEN, "coarse"), joinpath(dir, "coarse")); path = joinpath(dir, "coarse")
        fake_slice!(path, "crustx", FAN_T, 2, :ume); fake_slice!(path, "kreepx", KREEP_T, 3, :mbe)
        fake_edges!(path, "crustx", (0.3, 0.7))
        emblem_finalize()
        b = join(rpad.(("kreepx", "crustx"), EmblemC.EXO_NLEN))
        @test GC.@preserve(b, EmblemC.emblem_exotic_setup(Cint(2), pointer(b))) == OK
        m = 1200; xe = zeros(NIN + 4, m); xe[1:NIN, :] .= cells(m; seed = 7)
        ys = ((0.0, 0.0), (0.3, 0.0), (0.2, 0.25), (0.0, 1.0), (1.0, 0.0), (0.05, 0.05))   # (kreepx, crustx)
        for k in 1:m
            y = ys[mod1(k, length(ys))]; xe[NIN+1:NIN+2, k] .= y; xe[NIN+4, k] = y[2] / 2   # melt: some crustx
        end
        for prec in (64, 32)
            @test ginit(DEVICE_GPU, prec; dir) == OK
            st = blank(m); out = zeros(NOUT, m); status = zeros(Cint, m)
            @test gsolve!(xe, st, 1, out, status) == OK && gtiming()[8] == DEVICE_GPU
            src = EmblemC.CTX[].src; ex = EmblemC.CTX[].ex
            pts = GC.@preserve xe [last(EmblemC._point(pointer(xe), k, src, ex)) for k in 1:m]
            ref = Vector{RES_T}(undef, m); rs = [PointState{Float64}(SETTINGS) for _ in 1:m]
            Emblem._gpu_points!(ref, pts, src, SETTINGS, GPU_HOOK[].dev, rs, Threads.nthreads(), 2^16, Fix())
            @test filter(k -> !(status[k] == Cint(ref[k].status) && isequal(collect(core(ref[k])), out[1:NCORE, k])), 1:m) == Int[]
            @test ginit(DEVICE_CPU, 64; dir) == OK
            oc = zeros(NOUT, m); sc = zeros(Cint, m); @test gsolve!(xe, blank(m), 1, oc, sc) == OK
            ok = findall((sc .== Cint(CONVERGED)) .& (status .== Cint(CONVERGED)))
            @test count(sc .== status) >= m - 3 && length(ok) >= 0.9m
            @test maximum(k -> abs(out[1, k] - oc[1, k]), ok) < 0.1                      # one water-curve pass on the GPU
        end
        emblem_finalize()
        @test EmblemC.emblem_exotic_setup(Cint(0), Ptr{UInt8}(C_NULL)) == OK
    end

    @testset "Per-call allocations do not grow with n" begin
        @test ginit(DEVICE_GPU, 64) == OK
        st = blank(n); out = zeros(NOUT, n); status = zeros(Cint, n)
        a(xx, s) = @allocated emblem_solve_cells(Cint(size(xx, 2)), pointer(xx), pointer(s), Cint(1), pointer(out),
                                                 pointer(status))
        xs = x[:, 1:1000]; s1 = blank(1000)
        for _ in 1:3; a(xs, s1); a(x, st); end
        @test a(x, st) - a(xs, s1) < 64 * 1024
    end
    @test ginit(DEVICE_CPU, 64) == OK
end
