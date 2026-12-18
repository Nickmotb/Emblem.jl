# The point solve: planted roots and limit cases on synthetic curves, allocations, outputs and report. Default types
# only: another Settings, Fix or precision recompiles the whole solver (minutes); Float32 is in the GPU scripts. Local
# (hard cases: test_regressions.jl; tables, bulk, imposed fO2, robustness: test_essentials.jl)
using Emblem, Test
using Emblem: solve_fO2, solve_inner, oxygen_demand, oxygen, InnerTrial, point_terms, point_constants, SolidFeCurve,
              SolidWaterCurve, SVector, SP, _ResJ, _valjac
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Solver" begin

    harz, basalt = Composition(HARZBURGITE), Composition(BASALT)
    fe = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])     # synthetic [wt%]
    s  = Settings()
    pt(; P = 3.0, T = 1600.0, phi = 0.05, Oex = 0.0, C = 1e-3, H = 2e-2) =
        Point(P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = harz, melt = basalt)
    setup(p) = (pc = point_constants(1e4 * p.P, p.T); (pc, point_terms(p, pc, s, fe, wc)))
    inner(p, df) = ((pc, tm) = setup(p); solve_inner(InnerTrial(p, pc, s, tm, pc.logfO2_EMOG + df), tm, s))
    Osum(r) = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2

    # Planted root: the oxygen demand of the inner solution at f* = EMOG + df becomes the budget
    function plant(; df, kw...)
        p0 = pt(; kw...); pc, tm = setup(p0); f = pc.logfO2_EMOG + df
        tr = InnerTrial(p0, pc, s, tm, f); r = solve_inner(tr, tm, s)
        return pt(; Oex = oxygen_demand(tr, tm, r), kw...), pc, tm, f, r
    end

    @testset "Planted roots, with and without fluid" begin
        bad = Any[]; nfluid = nnone = 0
        for (P, T) in ((1.0, 1300.0), (8.0, 1700.0)), phi in (0.0, 0.05), (C, H) in ((1e-3, 2e-2), (5e-3, 1e-3)), df in (-4.0, 0.0, 2.0)
            p, pc, tm, f, r0 = plant(; P, T, phi, C, H, df)
            o = solve_fO2(p, pc, s, tm); r = o.result
            r0.n > 0 ? (nfluid += 1) : (nnone += 1)
            r.status == CONVERGED && isapprox(r.logfO2, f; atol = 1e-6) && isapprox(o.inner.n, r0.n; rtol = 1e-5, atol = 1e-12) &&
                isapprox(Osum(r), p.Oex; rtol = 1e-7) || push!(bad, (P, phi, C, df))
        end
        @test isempty(bad)
        @test nfluid >= 6 && nnone >= 6
    end

    @testset "Limit cases" begin
        # Iron only: the root on a node of the solid's curve
        pc, tm = setup(pt(C = 0.0, H = 0.0))
        o = solve_fO2(pt(C = 0.0, H = 0.0, Oex = oxygen(tm.iron_solid, -8.0) + oxygen(tm.iron_melt, -8.0)), pc, s, tm)
        @test o.result.status == CONVERGED && isapprox(o.result.logfO2, -8.0; atol = 1e-6) && o.inner.n == 0
        # No carbon; no hydrogen; pure water above fluid_Pmax
        r = inner(pt(phi = 0.0, C = 0.0), -1.0)
        @test r.converged && r.x == -Inf && r.n > 0 && r.X[SP.CO2] == 0
        r = inner(pt(phi = 0.0, H = 0.0, C = 2e-2), -1.0)
        @test r.converged && r.y == -Inf && r.X[SP.H2O] == 0
        r = inner(pt(P = 60.0, T = 3000.0, phi = 0.0, C = 1e-4, H = 3e-2), 0.0)
        @test r.converged && r.n > 0 && r.X[SP.H2O] ≈ 1
    end

    @testset "Fluid system: Jacobian by structure = one dual pass" begin
        p, pc, tm, f, r = plant(; df = -4.0)                       # a root with fluid
        tr = InnerTrial(p, pc, s, tm, f)
        R  = _ResJ(p, pc, s, tm, p.Oex, 1e-4, 1e-3, true, r.lnφ, nothing)
        w  = SVector(r.x - tr.hi[1] - 0.3, r.y - tr.ycap + 0.2, r.u - 0.5, f + 0.4, (r.lnφ .+ 0.1)...)      # off the root
        F, J   = _valjac(R, w)
        F0, J0 = invoke(_valjac, Tuple{Any,SVector}, R, w)
        @test r.n > 0 && F ≈ F0 && isapprox(J, J0; rtol = 1e-10)
    end

    @testset "No allocations" begin
        p, pc, tm, = plant(; df = -1.0)
        alloc(p, pc, tm) = @allocated solve_fO2(p, pc, s, tm)
        alloc(p, pc, tm)
        @test alloc(p, pc, tm) == 0 skip = Base.JLOptions().check_bounds == 1     # forced bounds checks allocate
    end

    @testset "Inputs, outputs, report" begin
        @test Composition(["MgO", "SiO2"], [1, 1]).w ≈ SVector(0.5, 0.5, 0, 0, 0, 0, 0)       # by name, reordered, normalised
        @test_throws ArgumentError Composition(["SiO2", "K2O"], [0.5, 0.5])
        p   = Point(P = 3.0, T = 1500.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 1e-2, solid = table_solid(0.2), melt = basalt)
        sol = solve_point(p, TableSource(synthetic_set(mktempdir()))); o = outputs(sol)
        @test sol.result.status == CONVERGED
        @test o.C_solid + o.C_melt + o.C_fluid ≈ 1 && o.H_solid + o.H_melt + o.H_fluid ≈ 1    # host shares of the budgets
        txt = sprint(report, sol)
        @test all(h -> occursin("\n" * h, txt), ("Point", "Budgets", "Redox", "Carbon", "Hydrogen (as H2O)", "Excess oxygen", "Water"))
    end

end
