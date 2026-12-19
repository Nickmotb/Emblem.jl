# Real-GPU check of the lean profile on the backend found by runtests.jl (GPU_BACKEND: :Metal, :CUDA or :AMDGPU)
using KernelAbstractions
using Emblem: solve_fO2, resolve_deferred, solve_inner, oxygen_demand, point_terms, point_constants, InnerTrial,
              Settings, SolidFeCurve, SolidWaterCurve, Composition, Point, SVector, GPUDevice, CONVERGED, DEFERRED,
              GPA_TO_BAR, TableSource, PointState, solve_points, select_outputs
@isdefined(synthetic_set) || include("synthetic_set.jl")
@isdefined(fake_slice!) || include("exotic_fixture.jl")

# KernelAbstractions backend and device array of the detected package (loaded by runtests.jl)
const GPU_KA, GPU_ARRAY = GPU_BACKEND === :Metal ? (Metal.MetalBackend(), Metal.MtlArray) :
                          GPU_BACKEND === :CUDA  ? (CUDA.CUDABackend(), CUDA.CuArray) :
                                                   (AMDGPU.ROCBackend(), AMDGPU.ROCArray)

# --- The launcher's scheme run on the host (synthetic_set.jl): the curves and the CPU's consistency passes in the
#     kernels' code where the backend has Float64 (device_bulk), else the host stage and one pass (host_bulk)
gpu_emu(backend) = KernelAbstractions.supports_float64(backend) ? device_bulk : host_bulk

# --- The terms without a melt memory (nothing: every melt call cold; a host memory cannot be built in a kernel)
@kernel function _gpu_fO2!(f_out, st_out, pts, s, fe, wc)
    i  = @index(Global)
    p  = pts[i]
    pc = point_constants(p.P * oftype(p.P, GPA_TO_BAR), p.T)
    o  = solve_fO2(p, pc, s, point_terms(p, pc, s, fe, wc, Emblem.Fix(), nothing), GPUDevice())
    f_out[i]  = o.result.logfO2
    st_out[i] = o.result.status
end

@kernel function _gpu_res!(out, pts, s, fe, wc)
    i  = @index(Global)
    p  = pts[i]
    pc = point_constants(p.P * oftype(p.P, GPA_TO_BAR), p.T)
    out[i] = solve_fO2(p, pc, s, point_terms(p, pc, s, fe, wc, Emblem.Fix(), nothing), GPUDevice()).result
end

@testset "GPU: $GPU_BACKEND (lean profile, Float32)" begin
    N   = 64
    s64 = Settings()
    fe  = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc  = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])
    bas  = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))

    # Planted on the host in Float64: Oex = D_O(f*), f* = EMOG + df
    p64 = Point{Float64}[]; fs = Float64[]
    for i in 1:N
        P, T, phi, df = 1 + 7 * ((i - 1) % 8) / 7, 1300 + 400 * (((i - 1) ÷ 8) % 2), 0.05 * (((i - 1) ÷ 16) % 2), -3.0 + 2 * ((i - 1) ÷ 32)
        p0 = Point(P = P, T = T, phi = phi, Oex = 0.0, C = 1e-3, H = 2e-2, solid = harz, melt = bas)
        pc = point_constants(1e4P, T); tm = point_terms(p0, pc, s64, fe, wc)
        tr = InnerTrial(p0, pc, s64, tm, pc.logfO2_EMOG + df)
        push!(fs, tr.f)
        push!(p64, Point(P = P, T = T, phi = phi, Oex = oxygen_demand(tr, tm, solve_inner(tr, tm, s64)), C = 1e-3,
                         H = 2e-2, solid = harz, melt = bas))
    end

    # Float32 on the GPU
    F    = Float32
    c32(c) = Composition(SVector{7,F}(c.w))
    p32  = [Point(P = F(p.P), T = F(p.T), phi = F(p.phi), Oex = F(p.Oex), C = F(p.C), H = F(p.H),
                  solid = c32(p.solid), melt = c32(p.melt)) for p in p64]
    A    = GPU_ARRAY
    V    = typeof(A(F[0]))
    fe32 = SolidFeCurve(A(F.(fe.w)), A(F.(fe.f)), A(F.(fe.metal)), F(fe.w_floor))
    wc32 = SolidWaterCurve{F,V}(A(F.(wc.la)), A(F.(wc.lC)))
    backend = GPU_KA
    f   = KernelAbstractions.zeros(backend, F, N)
    st  = KernelAbstractions.allocate(backend, typeof(CONVERGED), N)
    _gpu_fO2!(backend)(f, st, A(p32), Settings{F}(), fe32, wc32; ndrange = N)
    KernelAbstractions.synchronize(backend)
    f, st = Array(f), Array(st)

    @test all(x -> x == CONVERGED || x == DEFERRED, st)
    @test count(==(CONVERGED), st) >= N - 4                    # deferral is the exception
    ok = st .== CONVERGED
    @test maximum(abs.(f[ok] .- fs[ok])) < 1e-2                # Float32 resolution of the planted root
    # Deferred points: CPU re-solve in Float64
    for i in findall(==(DEFERRED), st)
        p  = p64[i]; pc = point_constants(1e4p.P, p.T); tm = point_terms(p, pc, s64, fe, wc)
        o  = resolve_deferred((result = (status = DEFERRED,),), p, pc, s64, tm)
        @test o.result.status == CONVERGED && isapprox(o.result.logfO2, fs[i]; atol = 1e-6)
    end

    # Whole Result out of the kernel: C-O-H hosts, ceilings and consumer-selected extras (kernel-safe fields)
    sx  = Settings{F}(extras = Emblem.select_outputs(:FeR_solid, :aH2O, :H_solid, :C_fluid, :X_H2O, :carbon_regime))
    res = KernelAbstractions.allocate(backend, typeof(Emblem.Result{F}(sx)), N)
    _gpu_res!(backend)(res, A(p32), sx, fe32, wc32; ndrange = N)
    KernelAbstractions.synchronize(backend)
    res = Array(res)
    s64x = Settings(extras = sx.extras)
    bfin, bH, bx = Int[], Int[], Int[]                                        # failing points
    for i in findall(==(CONVERGED), st)
        r = res[i]
        isfinite(r.Csat_solid) && isfinite(r.Csat_melt) && all(isfinite, r.extras) || push!(bfin, i)
        isapprox(r.H_solid + r.H_melt + r.H_meltH2 + r.H_fluid, p32[i].H; rtol = 1e-3) || push!(bH, i)
        p  = p64[i]; pc = point_constants(1e4p.P, p.T)
        c  = solve_fO2(p, pc, s64x, point_terms(p, pc, s64x, fe, wc), GPUDevice()).result
        all(isapprox(a, b; rtol = 5e-2, atol = 1e-4) for (a, b) in zip(r.extras, c.extras)) || push!(bx, i)
    end
    @test bfin == Int[]
    @test bH == Int[]                                                         # H budget closed
    @test bx == Int[]                                                         # extras = Float64 lean profile
end

# Bulk launches (solve_points with GPUDevice(backend)) against the kernel's code run on the host (gpu_emu)
@testset "GPU bulk: $GPU_BACKEND launches" begin
    ts  = synthetic_set(mktempdir()); src = TableSource(ts); s = Settings()
    pts, moved = synthetic_points(100)
    dev = GPUDevice(GPU_KA)
    emu = gpu_emu(GPU_KA)

    # KernelAbstractions CPU backend in Float64: the same code compiled for a device = its host run
    h64, _ = device_bulk(pts, src, s, Float64)
    g64 = solve_points(pts, src, s, GPUDevice(KernelAbstractions.CPU(); precision = Float64); batch = 32)
    @test all(k -> g64[k].status == h64[k].status, eachindex(pts))
    # same code, compiled as a kernel: equal to roundoff (amplified where the outer stops on its step, f_tol 1e-8)
    @test all(k -> isequal(g64[k], h64[k]) || isapprox(g64[k].logfO2, h64[k].logfO2; atol = 1e-10), eachindex(pts))

    # The GPU in Float32: several batches (double buffering), = the host run in Float32 to Float32 resolution
    h32, _ = emu(pts, src, s, Float32)
    g = solve_points(pts, src, s, dev; batch = 32)
    @test all(k -> g[k].status == h32[k].status, eachindex(pts))
    ok = [k for k in eachindex(pts) if g[k].status == CONVERGED]
    @test length(ok) >= 90
    @test maximum(k -> abs(g[k].logfO2 - h32[k].logfO2), ok) < 1e-2
    @test maximum(k -> abs(g[k].Csat_solid / h32[k].Csat_solid - 1), ok) < 1e-3
    # Two drivers on one device, other batch size: the same results
    g2 = solve_points(pts, src, s, GPUDevice(GPU_KA; devices = (1, 1)); batch = 16)
    @test all(k -> isequal(g2[k], g[k]), eachindex(pts))

    # Seeded step: state written by the first call seeds the second (as on the host). The device and host Float32
    # round differently, so a point may be handed back to the CPU on one side only -> a few such points are allowed.
    # R: the Fe³⁺/ΣFe of the last water curve where the device has Float64 (from a Float32 root: to its resolution),
    # else the host stage's (the host's)
    st, sh = fill(PointState{Float64}(s), length(pts)), fill(PointState{Float64}(s), length(pts))
    solve_points(pts, src, s, dev; state = st); emu(pts, src, s, Float32; state = sh)
    @test count(k -> !(abs(st[k].R - sh[k].R) <= 1e-4), eachindex(pts)) <= 3
    o2 = solve_points(moved, src, s, dev; state = st); oh, _ = emu(moved, src, s, Float32; state = sh)
    @test all(k -> o2[k].status == oh[k].status, eachindex(pts))
    @test maximum(k -> o2[k].status == CONVERGED ? abs(o2[k].logfO2 - oh[k].logfO2) : 0.0, eachindex(pts)) < 1e-2

    # Float64 on the device: the curves and the consistency passes are the CPU's, so are the results
    if KernelAbstractions.supports_float64(GPU_KA)
        cpu = solve_points(pts, src, s); sc = fill(PointState{Float64}(s), length(pts))
        solve_points(pts, src, s; state = sc)
        s64 = fill(PointState{Float64}(s), length(pts))
        d64 = solve_points(pts, src, s, GPUDevice(GPU_KA; precision = Float64); state = s64, batch = 32)
        @test all(k -> d64[k].status == cpu[k].status, eachindex(pts))
        okc = [k for k in eachindex(pts) if cpu[k].status == CONVERGED]
        @test maximum(k -> abs(d64[k].logfO2 - cpu[k].logfO2), okc) < 1e-8
        @test maximum(k -> abs(d64[k].Csat_solid / cpu[k].Csat_solid - 1), okc) < 1e-8
        @test maximum(k -> abs(s64[k].R - sc[k].R), okc) < 1e-8
    end

    # Float64 only where the backend has it
    KernelAbstractions.supports_float64(GPU_KA) ||
        @test_throws ArgumentError solve_points(pts, src, s, GPUDevice(GPU_KA; precision = Float64))
end

# Exotic slices: position, stencil and one-node sets read on the device where it has Float64 (else on the host, the
# kernel sees only curves): = the kernel's code run on the host; in Float64 on the device, = the CPU solve
@testset "GPU bulk: $GPU_BACKEND, exotic slices" begin
    src = exotic_source(mktempdir()); s = Settings(); pts = exotic_points(120, src)
    cpu = solve_points(pts, src, s)
    for T in (Float64, Float32)
        T === Float64 && !KernelAbstractions.supports_float64(GPU_KA) && continue
        h, _ = gpu_emu(GPU_KA)(pts, src, s, T)
        g = solve_points(pts, src, s, GPUDevice(GPU_KA; precision = T); batch = 50)
        @test filter(k -> g[k].status != h[k].status, eachindex(pts)) == Int[]
        ok = [k for k in eachindex(pts) if g[k].status == CONVERGED]
        @test length(ok) >= 100
        @test maximum(k -> abs(g[k].logfO2 - h[k].logfO2), ok) < (T === Float64 ? 1e-8 : 1e-2)
        @test maximum(k -> abs(g[k].Csat_solid / h[k].Csat_solid - 1), ok) < (T === Float64 ? 1e-8 : 1e-3)
        if T === Float64
            @test filter(k -> g[k].status != cpu[k].status, eachindex(pts)) == Int[]
            @test maximum(k -> abs(g[k].logfO2 - cpu[k].logfO2), ok) < 1e-8
        end
    end
    # Dual points or Fix values are refused (AD is CPU only)
    f(T) = solve_points([Point(P = p.P + zero(T), T = p.T + T, phi = p.phi + zero(T), Oex = p.Oex + zero(T), C = p.C + zero(T),
                               H = p.H + zero(T), solid = p.solid, melt = p.melt) for p in pts[1:2]], src, s, GPUDevice(GPU_KA))[1].logfO2
    @test_throws ArgumentError Emblem.ForwardDiff.derivative(f, 0.0)
end

# Imposed intensives (Fix): one kernel per set of modes, = the kernel's code run on the host (host_bulk)
@testset "GPU bulk: $GPU_BACKEND, Fix" begin
    ts  = synthetic_set(mktempdir()); src = TableSource(ts); s = Settings()
    pts, moved = synthetic_points(100)
    dev = GPUDevice(GPU_KA)
    low = [k for k in eachindex(pts) if pts[k].P < s.fluid_Pmax]
    ref = solve_points(pts, src, s)
    fO2 = [Emblem.Fix(fO2 = r.status == CONVERGED ? r.logfO2 + 0.3 : -8.0) for r in ref]
    for (fx0, ix) in ((Emblem.Fix(aC = :saturated, fH2 = 100.0), low),
                      (Emblem.Fix(aC = :saturated, fH2 = 100.0, n = 1e-4, open = :O), low), (fO2, eachindex(pts)))
        P  = pts[ix]
        fx = fx0 isa Emblem.Fix ? fx0 : fx0[ix]
        h32, _ = gpu_emu(GPU_KA)(P, src, s, Float32; fix = fx)
        g = solve_points(P, src, s, dev; fix = fx, batch = 32)
        @test all(k -> g[k].status == h32[k].status, eachindex(P))
        ok = [k for k in eachindex(P) if g[k].status == CONVERGED]
        @test !isempty(ok) && maximum(k -> abs(g[k].logfO2 - h32[k].logfO2), ok) < 1e-2
        if KernelAbstractions.supports_float64(GPU_KA)
            h64, _ = device_bulk(P, src, s, Float64; fix = fx)
            g64 = solve_points(P, src, s, GPUDevice(GPU_KA; precision = Float64); fix = fx, batch = 32)
            @test all(k -> g64[k].status == h64[k].status, eachindex(P))
            ok64 = [k for k in eachindex(P) if h64[k].status == CONVERGED]
            @test maximum(k -> abs(g64[k].logfO2 - h64[k].logfO2), ok64; init = 0.0) < 1e-8
        end
        # Seeded step: the state of the first call seeds the second, statuses as on the CPU
        st = fill(PointState{Float64}(s), length(P))
        solve_points(P, src, s, dev; fix = fx, state = st)
        o2 = solve_points(moved[ix], src, s, dev; fix = fx, state = st)
        c2 = solve_points(moved[ix], src, s; fix = fx)
        @test all(k -> o2[k].status == c2[k].status, eachindex(P))
    end
end
