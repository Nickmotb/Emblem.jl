# The point solve: planted roots and limit cases on synthetic curves, slopes, allocations, outputs and report. Local
# (hard cases: test_regressions.jl; tables, bulk, imposed fO2, robustness: test_essentials.jl)
using Emblem, Test
using Emblem: point_terms, point_constants, solve_balances, equilibrate, balances, settle, _offers, _surroundings, _unknowns,
              Unknowns, SolidFeCurve, SolidWaterCurve, SVector, SP, LQ, Fix, shares, along, oxygen, position, water_tie, setindex,
              dry_solidus
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Solver" begin

    harz, basalt = Composition(HARZBURGITE), Composition(BASALT)
    fe = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])     # synthetic [wt%]
    s0 = Settings()
    pt(; P = 3.0, T = 1600.0, phi = 0.05, Oex = 0.0, C = 1e-3, H = 2e-2, kw...) =
        Point(; P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = harz, melt = basalt, kw...)
    function solve(p; s = s0, fix = Fix())
        pc = point_constants(1e4 * p.P, p.T); tm = point_terms(p, pc, s, fe, wc, fix)
        return merge(solve_balances(p, pc, s, tm), (tm = tm, pc = pc))
    end
    emog(p) = solve(p).tm.C_solid.fE
    ok(o)   = o.result.status == CONVERGED
    fluid(o) = o.eq.melt ? o.eq.n[2] : sum(o.eq.n)                               # free liquids [mol / g point]
    Osum(r) = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2
    Csum(r) = r.C_graphite + r.C_carbonate + r.C_melt + r.C_fluid
    Hsum(r) = r.H_solid + r.H_melt + r.H_meltH2 + r.H_fluid

    @testset "Planted roots, with and without fluid" begin
        # The oxygen a point holds at an imposed fO2 as its budget: the closed solve comes back to that fO2 and state (not where all
        # iron is metal and no gas is there: one budget at any fO2)
        bad = Any[]; nfluid = nnone = 0
        for (P, T) in ((1.0, 1300.0), (8.0, 1700.0)), phi in (0.0, 0.05), (C, H) in ((1e-3, 2e-2), (5e-3, 1e-3), (1e-4, 1e-4)), df in (-4.0, 0.0, 2.0)
            p = pt(; P, T, phi, C, H); f = emog(p) + df
            a = solve(p; fix = Fix(fO2 = f)); o = solve(a.point); r = o.result
            phi == 0 && fluid(a) == 0 && a.result.O_solid == -a.tm.iron_solid.floor && continue
            fluid(a) > 0 ? (nfluid += 1) : (nnone += 1)
            ok(a) && ok(o) && isapprox(r.logfO2, f; atol = 1e-6) && isapprox(fluid(o), fluid(a); rtol = 1e-5, atol = 1e-12) &&
                isapprox(Osum(r), a.point.Oex; rtol = 1e-7, atol = 1e-12) && isapprox(Csum(r), C; rtol = 1e-9) &&
                isapprox(Hsum(r), H; rtol = 1e-9) || push!(bad, (P, phi, C, df))
        end
        @test isempty(bad)
        @test nfluid >= 6 && nnone >= 6
    end

    @testset "Limit cases" begin
        # Iron only: the root on a node of the solid's curve
        a = solve(pt(C = 0.0, H = 0.0)); t = a.tm
        Oex = along(t.iron_solid, position(t.iron_solid, -8.0))[3] + first(oxygen(t.iron_melt, -8.0))
        o = solve(pt(; C = 0.0, H = 0.0, Oex))
        @test ok(o) && isapprox(o.result.logfO2, -8.0; atol = 1e-6) && fluid(o) == 0
        # No carbon; no hydrogen; above fluid_Pmax no molecule but water
        at(o, i) = shares(o.tm.liquid, o.eq.l[1])[1][i]
        o = solve(pt(phi = 0.0, C = 0.0)); @test ok(o) && o.eq.x == -Inf && fluid(o) > 0 && o.result.C_fluid == 0
        o = solve(pt(phi = 0.0, H = 0.0, C = 2e-2)); @test ok(o) && o.eq.la == -Inf && o.result.H_fluid == 0 && Csum(o.result) ≈ 2e-2
        o = solve(pt(P = 60.0, T = 3000.0, phi = 0.0, C = 1e-4, H = 3e-2))
        @test ok(o) && fluid(o) > 0 && all(i -> at(o, i) < 1e-30, (SP.CO2, SP.CH4, SP.H2, SP.CO, SP.O2))
        # Without silicate in the free fluid its molecules are all it holds (OH: the product with an absent share, e⁻⁸⁰, under the root)
        o = solve(pt(phi = 0.0); s = Settings(silicate = false))
        @test ok(o) && fluid(o) > 0 && at(o, LQ.O) < 1e-15 && at(o, LQ.CO3) < 1e-30
    end

    @testset "No melt, and a trace of it" begin
        # Without melt the melt's composition changes nothing. A trace of melt, all carbonate or dissolved in the gas, still closes
        conditions = [(P, T, C, H) for (P, T) in ((1.7, 1340.0), (3.0, 1500.0), (10.0, 1700.0), (100.0, 3200.0)),
                                       (C, H) in ((1e-3, 1e-4), (2e-5, 1e-4), (5e-3, 3e-5))]

        for (P, T, C, H) in conditions
            a, b = (solve(Point(P = P, T = T, phi = 0.0, Oex = 2e-3, C = C, H = H, solid = harz, melt = m)).result for m in (harz, basalt))
            @test a.status == CONVERGED && a.logfO2 == b.logfO2 && a.C_fluid == b.C_fluid && a.H_fluid == b.H_fluid
        end

        @test all(ok(solve(pt(; P, T, C, H, phi, Oex = 2e-3))) for (P, T, C, H) in conditions, phi in (1e-8, 1e-7, 1e-6, 1e-5))

        # Just below the dry solidus little carbon melts a small part of an oxidised rock
        # (P, K below it, Oex, C, H, basalt fraction)
        for (P, d, Oex, C, H, x) in ((2.6, 34, 2.6e-3, 5.1e-6, 1.4e-6, 0.2), (2.8, 24, 1.1e-3, 1.4e-6, 7.2e-6, 0.14),
                                     (3.7, 56, 4e-3, 1e-5, 2.6e-5, 0.39), (5.7, 31, 4.8e-3, 4.9e-6, 2.3e-5, 0.6),
                                     (7.6, 32, 2.6e-3, 1.4e-6, 3e-6, 0.82), (11.0, 41, 5.7e-3, 1.9e-6, 4.4e-6, 0.94))
            p = Point(; P, T = dry_solidus(P, true) - d, phi = 0.0, Oex, C, H, solid = table_solid(x), melt = basalt)
            @test ok(solve(p))
        end
    end

    @testset "The matrix of the balances = differences" begin
        # Off the root, the liquids settled each time beside their new surroundings; one liquid, melt and fluid, whole rock
        for p in (pt(phi = 0.0), pt(H = 1e-3), pt(P = 1.0, T = 1500.0), pt(P = 1.0, T = 1500.0, phi = 0.5, H = 5e-2), pt(P = 6.0, T = 2300.0, phi = 0.0))
            o  = solve(p); e, sys, _ = equilibrate(p, s0, o.tm)
            K  = count(>(0), e.n); z0 = _unknowns(e, Val(K))
            settled(h, u) = (E = _surroundings(sys, h);
                Unknowns{K,Float64}(h, u, ntuple(k -> settle(sys.law, z0.l[k], _offers(sys, h, E, k))[1], K), z0.whole))
            h, u = z0.h .+ SVector(-1e-3, 2e-3, 1e-3, -1e-3), z0.u .+ 0.01
            b  = balances(sys, settled(h, u))
            fd(j, d) = (v = setindex(vcat(h, u), vcat(h, u)[j] + d, j);
                balances(sys, settled(v[SVector(1, 2, 3, 4)], SVector{K}(v[4+k] for k in 1:K))).F)
            J  = hcat((@.((fd(j, 1e-5) - fd(j, -1e-5)) / 2e-5) for j in 1:4+K)...)
            @test ok(o) && K > 0 && isapprox(b.J, J; rtol = 1e-6)
        end
    end

    @testset "Silicate in the fluid: imposed amount, the whole rock, beside a melt" begin
        # An imposed fluid amount is that of its molecules: the dissolved silicate comes on top
        p = pt(P = 6.0, T = 1500.0, phi = 0.0)
        o = solve(p; fix = Fix(fO2 = emog(p) - 2, n = 1e-4, open = :H))
        z = shares(o.tm.liquid, o.eq.l[1])[1]
        @test ok(o) && z[LQ.O] > 0.05 && o.eq.n[1] * (sum(z) - z[LQ.O]) ≈ 1e-4
        # Through the dry melting temperature: no step, never more silicate than the rock
        at(dT) = solve(pt(P = 6.0, T = 1900.0, phi = 0.0, C = 1e-3, H = 1e-2, Tdry = 1900.0 + dT))
        a, b = at(0.01), at(-0.01)
        @test ok(a) && ok(b) && isapprox(a.eq.la, b.eq.la; atol = 1e-4) && isapprox(a.eq.f, b.eq.f; atol = 1e-4)
        # Below the merging, melt and watery fluid without carbon share the activities of water and silicate alone (the fluid's H2
        # takes a little)
        o = solve(pt(P = 2.0, T = 1450.0, C = 0.0, H = 5e-2, Oex = 1e-4)); t = water_tie(o.tm.liquid)
        @test ok(o) && fluid(o) > 0 && isfinite(t.n) && isapprox(o.eq.la, t.la; atol = 0.02) && isapprox(o.eq.s, t.las; atol = 0.02)
    end

    @testset "No allocations, inferred" begin
        for p in (pt(), pt(phi = 0.0), pt(C = 0.0, H = 0.0))
            pc = point_constants(1e4 * p.P, p.T); tm = @inferred point_terms(p, pc, s0, fe, wc)
            alloc(p, pc, tm) = @allocated solve_balances(p, pc, s0, tm)
            @inferred solve_balances(p, pc, s0, tm)
            alloc(p, pc, tm)
            @test alloc(p, pc, tm) == 0 skip = Base.JLOptions().check_bounds == 1     # forced bounds checks allocate
        end
    end

    @testset "Inputs, outputs, report" begin
        @test Composition(["MgO", "SiO2"], [1, 1]).w ≈ SVector(0.5, 0.5, 0, 0, 0, 0, 0)       # by name, reordered, normalised
        @test_throws ArgumentError Composition(["SiO2", "K2O"], [0.5, 0.5])
        ts = TableSource(synthetic_set(mktempdir()))
        tp(T, phi) = Point(P = 3.0, T = T, phi = phi, Oex = 1e-4, C = 1e-4, H = 1e-2, solid = table_solid(0.2), melt = basalt, Tdry = 1750.0)
        sol = solve_point(tp(1500.0, 0.05), ts); o = outputs(sol)
        @test sol.result.status == CONVERGED
        @test o.C_solid + o.C_melt + o.C_fluid ≈ 1 && o.H_solid + o.H_melt + o.H_fluid ≈ 1    # host shares of the budgets
        txt = sprint(report, sol)
        @test all(h -> occursin("\n" * h, txt), ("Point", "Budgets", "Redox", "Carbon", "Hydrogen (as H2O)", "Excess oxygen", "Water"))
        # Melting: the depression's slopes in melt fraction and temperature against differences
        dT(T, phi) = outputs(solve_point(tp(T, phi), ts)).dT
        s1 = Settings(slopes = true, extras = select_outputs(:dT, :ddT_dphi, :ddT_dT))
        v, vphi, vT = solve_point(tp(1500.0, 0.05), ts, s1).result.extras
        @test v > 0 && v ≈ o.dT && isapprox(vphi, (dT(1500.0, 0.0501) - dT(1500.0, 0.0499)) / 2e-4; rtol = 1e-3) &&
              isapprox(vT, (dT(1500.5, 0.05) - dT(1499.5, 0.05)); rtol = 1e-2, atol = 1e-4)
    end

end
