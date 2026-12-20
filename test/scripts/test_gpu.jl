# Real-GPU check of the bulk path on the backend found by runtests.jl (GPU_BACKEND: :Metal, :CUDA or :AMDGPU)
using KernelAbstractions
using Emblem: Settings, Point, GPUDevice, CONVERGED, TableSource, PointState, solve_points
@isdefined(synthetic_set) || include("synthetic_set.jl")
@isdefined(fake_slice!) || include("exotic_fixture.jl")

# KernelAbstractions backend of the detected package (loaded by runtests.jl)
const GPU_KA = GPU_BACKEND === :Metal ? Metal.MetalBackend() :
               GPU_BACKEND === :CUDA  ? CUDA.CUDABackend() : AMDGPU.ROCBackend()

# --- The launcher's scheme run on the host (synthetic_set.jl): the curves and the CPU's consistency passes in the
#     kernels' code where the backend has Float64 (device_bulk), else the host stage and one pass (host_bulk)
gpu_emu(backend) = KernelAbstractions.supports_float64(backend) ? device_bulk : host_bulk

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
