using Emblem: solve_fO2, resolve_deferred, solve_inner, oxygen_demand, point_terms, point_constants, InnerTrial,
              InnerResult, Settings, SolidFeCurve, SolidWaterCurve, Composition, Point, SVector, N_SPECIES,
              CPUDevice, GPUDevice, CONVERGED, DEFERRED, _solve

@testset "Device profiles" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    fe     = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc     = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])   # synthetic [wt%]
    s      = Settings()
    pt(; P = 3.0, T = 1600.0, phi = 0.05, Oex = 0.0, C = 1e-3, H = 2e-2) =
        Point(P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = harz, melt = basalt)

    # Planted root: the demand of the inner solution at f* becomes the budget
    function plant(; f_rel, kw...)
        p0 = pt(; kw...)
        pc = point_constants(1e4 * p0.P, p0.T)
        tm = point_terms(p0, pc, s, fe, wc)
        f  = pc.logfO2_EMOG + f_rel
        tr = InnerTrial(p0, pc, s, tm, f)
        return pt(; Oex = oxygen_demand(tr, tm, solve_inner(tr, tm, s)), kw...), pc, tm, f
    end

    @testset "Same answer on both profiles" begin
        bst, bab, bf = (NTuple{5,Float64}[] for _ in 1:3)                    # failing (P, phi, C, H, df)
        for P in (1.0, 8.0), phi in (0.0, 0.05), (C, H) in ((1e-3, 2e-2), (5e-3, 1e-3)), df in (-4.0, 0.0, 2.0)
            p, pc, tm, f = plant(; P = P, phi = phi, C = C, H = H, f_rel = df)
            a = solve_fO2(p, pc, s, tm, CPUDevice())
            b = solve_fO2(p, pc, s, tm, GPUDevice())
            a.result.status == b.result.status == CONVERGED || push!(bst, (P, phi, C, H, df))
            isapprox(a.result.logfO2, b.result.logfO2; atol = 1e-8) || push!(bab, (P, phi, C, H, df))
            isapprox(b.result.logfO2, f; atol = 1e-6) || push!(bf, (P, phi, C, H, df))
        end
        @test bst == NTuple{5,Float64}[]
        @test bab == NTuple{5,Float64}[]                                      # φ closed to phi_tol by different paths
        @test bf == NTuple{5,Float64}[]
        p, pc, tm, _ = plant(; f_rel = -1.0)
        @test solve_fO2(p, pc, s, tm) === solve_fO2(p, pc, s, tm, CPUDevice())    # default device: CPU
    end

    @testset "Deferral and CPU re-solve" begin
        hard = Settings(inner_maxiter = 2)                         # main path cannot converge
        p, pc, tm, f = plant(; f_rel = -1.0)
        a = solve_fO2(p, pc, hard, tm, CPUDevice())
        b = solve_fO2(p, pc, hard, tm, GPUDevice())
        @test a.result.status == CONVERGED
        @test b.result.status == DEFERRED && b.inner.deferred && !b.inner.converged
        c = resolve_deferred(b, p, pc, hard, tm)
        @test c.result.status == CONVERGED && c.result.logfO2 == a.result.logfO2
        @test resolve_deferred(a, p, pc, hard, tm) === a                     # not deferred: unchanged
        # Inner level: fallback on the CPU, deferral on the GPU
        tr = InnerTrial(p, pc, hard, tm, f)
        @test solve_inner(tr, tm, hard, CPUDevice()).fallback
        @test solve_inner(tr, tm, hard, GPUDevice()).deferred
    end

    @testset "GPU profile: allocations and inference" begin
        p, pc, tm, f = plant(; f_rel = -1.0)
        alloc(p, pc, tm) = @allocated solve_fO2(p, pc, s, tm, GPUDevice())
        alloc(p, pc, tm)
        @test alloc(p, pc, tm) == 0
        @static if RUN_JET
            JET.@test_opt solve_fO2(p, pc, s, tm, GPUDevice())
        end
    end

end
