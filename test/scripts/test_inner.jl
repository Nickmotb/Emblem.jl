using ForwardDiff
using EMBLEM: point_terms, InnerTrial, InnerResult, solve_inner, oxygen_partition, species, carbon, hydrogen,
              ln_aw, aCcap, _balances, _refresh, _fallback, _coupled, tol_for, point_constants, Settings,
              SolidFeCurve, SolidWaterCurve, SP, N_SPECIES, ATOMIC_MASS, SPECIES_MASS, LN10,
              Composition, Point, SVector

@testset "Inner solver" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    fe     = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc     = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5]) # synthetic [wt%]
    s      = Settings()
    pt(; P = 3.0, T = 1600.0, phi = 0.0, C = 1e-3, H = 2e-2) =
        Point(P = P, T = T, phi = phi, Oex = 0.0, C = C, H = H, solid = harz, melt = basalt)

    function solve(p, df; s = s, curve = wc)
        pc = point_constants(1e4 * p.P, p.T)
        tm = point_terms(p, pc, s, fe, curve)
        tr = InnerTrial(p, pc, s, tm, pc.logfO2_EMOG + df)
        return solve_inner(tr, tm, s), tr, tm
    end

    # Planted root: pick (x*, n*), find y* with S = 1 (or take y* for no fluid) at self-consistent φ,
    # Ideally returns the point and the plant.
    function plant(P, T, phi, df, dx, n; y_nofluid = nothing)
        p0 = pt(P = P, T = T, phi = phi, C = 1e-3, H = 1e-2)  # budgets only switch the species on
        pc = point_constants(1e4P, T)
        tm = point_terms(p0, pc, s, fe, wc)
        tr = InnerTrial(p0, pc, s, tm, pc.logfO2_EMOG + df)
        f  = tr.f
        x  = aCcap(tm.C_solid, f) - dx
        lnφ = zero(SVector{N_SPECIES,Float64})
        y  = y_nofluid === nothing ? 0.0 : y_nofluid
        for _ in 1:200
            if y_nofluid === nothing  # S(y) = 1 by bisection (S rises with y)
                a, b = tr.yref - 60, tr.yref + 20
                for _ in 1:200
                    y = (a + b) / 2
                    sum(species(tr, x, y, lnφ)) > 1 ? (b = y) : (a = y)
                end
            end
            new = _refresh(tr, SVector(x, y), lnφ)
            maximum(abs, new .- lnφ) < 1e-14 && break
            lnφ = new
        end
        X  = species(tr, x, y, lnφ)
        r  = carbon(tm.C_solid, x, f) / tr.NC  # solid fraction of the budget held
        cm = carbon(tm.C_melt, x, f) + n * (X[SP.CH4] + X[SP.CO2] + X[SP.CO] + 2X[SP.C2H6])
        NC = cm / (1 - r)  # N_C = melt + fluid + r N_C
        la = ln_aw(tm.water, y, f)
        NH = hydrogen(tm.H2_melt, y) + hydrogen(tm.water_melt, la) + hydrogen(tm.water_solid, la) +
             n * (4X[SP.CH4] + 2X[SP.H2O] + 2X[SP.H2] + 6X[SP.C2H6])
        p  = pt(P = P, T = T, phi = phi, C = NC * ATOMIC_MASS.C, H = NH * SPECIES_MASS.H2O / 2)
        return p, (x = x, y = y, n = n, S = sum(X))
    end

    @testset "Planted roots, fluid present" begin
        planted = 0
        for P in (1.0, 3.0, 8.0), T in (1300.0, 1700.0), phi in (0.0, 0.05), df in (-3.0, 0.0, 2.0),
            (dx, n) in ((0.1, 1e-4), (1.0, 1e-3))
            p, z = plant(P, T, phi, df, dx, n)
            abs(z.S - 1) < 1e-10 || continue         # CO2 alone over 1 at this x: no fluid root to plant
            planted += 1
            r, _ = solve(p, df)
            @test !r.fallback
            @test r.converged
            @test isapprox(r.x, z.x; atol = 1e-7) && isapprox(r.y, z.y; atol = 1e-7)
            @test isapprox(r.n, z.n; rtol = 1e-7)
            @test sum(r.X) ≈ 1
        end
        @test planted >= 50
    end

    @testset "Planted roots, no fluid" begin
        planted = 0
        for P in (1.0, 3.0, 8.0), phi in (0.05, 0.1), df in (-2.0, 1.0)   # without melt the root sits on the cap
            pc = point_constants(1e4P, 1600.0)
            p0 = pt(P = P, phi = phi)
            tr = InnerTrial(p0, pc, s, point_terms(p0, pc, s, fe, wc), pc.logfO2_EMOG + df)
            p, z = plant(P, 1600.0, phi, df, 0.5, 0.0; y_nofluid = tr.yref - 8)
            z.S < 1 || continue                     # incipient fluid over 1: not a no-fluid state
            planted += 1
            r, _ = solve(p, df)
            @test r.converged && r.n == 0 && !r.fallback
            # melt CO2 at its ceiling leaves D_C nearly flat in x: a 1e-12 residual pins x to ~1e-5
            @test isapprox(r.x, z.x; atol = 1e-4) && isapprox(r.y, z.y; atol = 1e-7)
        end
        @test planted >= 6
    end

    @testset "Limit cases" begin
        r, tr = solve(pt(C = 0.0), -1.0)                               # carbon-free
        @test r.converged && r.x == -Inf && r.n > 0 && r.X[SP.CO2] == 0
        r, _ = solve(pt(H = 0.0, C = 2e-2), -1.0)                      # water-free
        @test r.converged && r.y == -Inf && r.X[SP.H2O] == 0
        r, _ = solve(pt(P = 60.0, T = 3000.0, C = 1e-4, H = 3e-2), 0.0)   # above fluid_Pmax: pure water
        @test r.converged && r.n > 0 && r.X[SP.H2O] ≈ 1 && abs(r.y) < 1e-10
        flat = SolidWaterCurve([-6.0, 0.0], [0.0, 0.0])                # 1 wt% at every activity
        r, _ = solve(pt(C = 0.0, H = 1e-3), -1.0; curve = flat)        # solid takes more than the budget
        @test r.hfloor
        nomethane = Settings(species = (false, true, true, true, true, true, false))
        r, _ = solve(pt(), -3.0; s = nomethane)
        @test r.converged && r.X[SP.CH4] == 0 && r.X[SP.C2H6] == 0 && sum(r.X) ≈ 1
    end

    @testset "Paths agree" begin
        p, _ = plant(8.0, 1700.0, 0.0, -3.0, 0.5, 1e-3)
        r, tr, tm = solve(p, -3.0)
        tol, ptol = tol_for(s.inner_tol, Float64), tol_for(s.phi_tol, Float64)
        fb = _fallback(tr, tm, s, tol, ptol)
        @test isapprox(fb.z[1], r.x; atol = 1e-7) && isapprox(fb.z[2], r.y; atol = 1e-7)
        @test isapprox(exp(fb.z[3]), r.n; rtol = 1e-6)
        z0 = SVector(r.x - 0.1, r.y + 0.1, log(r.n) - 0.1)
        c  = _coupled(tr, tm, z0, r.lnφ, tr.lo, tr.hi, s, tol, ptol)
        @test isapprox(c.z[1], r.x; atol = 1e-8) && isapprox(exp(c.z[3]), r.n; rtol = 1e-8)
        O  = oxygen_partition(tr, tm, r)
        @test O.O_fluid ≈ ATOMIC_MASS.O * r.n * (2r.X[SP.CO2] + r.X[SP.CO] - r.X[SP.H2] - 2r.X[SP.CH4] +
                                                  2r.X[SP.O2] - 3r.X[SP.C2H6])
    end

    @testset "Derivatives through the solve" begin
        g(h, df) = solve(pt(H = h), df)[1]
        for (q, h0, df) in ((r -> r.n, 2e-2, -1.0), (r -> r.y, 2e-2, -3.0), (r -> r.x, 2e-2, 0.0))
            ad = ForwardDiff.derivative(h -> q(g(h, df)), h0)
            δ  = 1e-6 * h0
            fd = (q(g(h0 + δ, df)) - q(g(h0 - δ, df))) / 2δ
            @test isapprox(ad, fd; rtol = 1e-5)
        end
        ad = ForwardDiff.derivative(d -> g(2e-2, d).n, -1.0)
        fd = (g(2e-2, -1.0 + 1e-6).n - g(2e-2, -1.0 - 1e-6).n) / 2e-6
        @test isapprox(ad, fd; rtol = 1e-5)
    end

    @testset "Precision and allocations" begin
        F = Float32
        p32 = Point(P = F(3), T = F(1600), phi = F(0), Oex = F(0), C = F(1e-3), H = F(2e-2),
                    solid = Composition(SVector{7,F}(harz.w)), melt = Composition(SVector{7,F}(basalt.w)))
        s32 = Settings{F}()
        pc  = point_constants(F(3e4), F(1600))
        tm  = point_terms(p32, pc, s32, SolidFeCurve{F,Vector{F}}(F.(fe.w), F.(fe.f), F.(fe.metal), F(fe.w_floor)),
                          SolidWaterCurve{F,Vector{F}}(F.(wc.la), F.(wc.lC)))
        tr  = InnerTrial(p32, pc, s32, tm, pc.logfO2_EMOG - 1)
        r32 = solve_inner(tr, tm, s32)
        r64, _ = solve(pt(), -1.0)
        @test r32 isa InnerResult{Float32} && r32.converged
        @test isapprox(r32.n, r64.n; rtol = 1e-3) && isapprox(r32.y, r64.y; atol = 1e-3)
        _, tr, tm = solve(pt(), -1.0)
        alloc(tr, tm) = @allocated solve_inner(tr, tm, s)
        alloc(tr, tm)
        @test alloc(tr, tm) == 0
        @static if RUN_JET
            JET.@test_opt solve_inner(tr, tm, s)
        end
    end

end
