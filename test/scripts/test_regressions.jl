using Emblem, Test
using Emblem: point_terms, point_constants, solve_balances, settle, _seed, offers, Settings, SolidFeCurve, SolidWaterCurve,
              Composition, Point, SVector, Fix, table_solid, OVER_BUDGET, UNDER_BUDGET, CONVERGED

# Points that failed before their fixes
@testset "Regressions" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    fe     = SolidFeCurve([-0.002, 0.0, 0.002], [-12.0, -8.0, -4.0], [0.0, 0.0, 0.0], -0.003)
    wc     = SolidWaterCurve([-6.0, -3.0, -1.0, 0.0], [-5.0, -3.0, -2.0, -1.5])   # synthetic [wt%]
    s      = Settings()
    Osum(r) = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2
    terms(p, s, w, fix) = point_terms(p, point_constants(1e4 * p.P, p.T), s, fe, w, fix)
    solve(p; s = s, w = wc, fix = Fix()) = solve_balances(p, point_constants(1e4 * p.P, p.T), s, terms(p, s, w, fix))

    # Real MAGEMin water curves (coarse table set) of points that failed before: dense fluids at 16-44 GPa, the a_H2O = 1
    # corner; at every fO2 the budgets can ask for
    @testset "Real-curve hard cases" begin
        cases = (
            (P = 44.1454, T = 1975.27, x = 0.111303, C = 0.0005721, H = 0.0004037,
             la = [-6.907755279, -5.920933096, -4.934110914, -3.947288731, -2.960466548, -1.973644365, -0.9868221827, 0.0],
             lC = [-6.316194639, -5.822423676, -5.328423432, -4.834048121, -4.339059745, -3.843070592, -3.345451216, -2.845185431]),
            (P = 20.9461, T = 1410.77, x = 0.521101, C = 0.0001097, H = 0.0004192,
             la = [-6.907755279, -5.920933096, -4.934110914, -3.947288731, -2.960466548, -1.973644365, -0.9868221827, -0.5751440744, -0.5551440744, 0.0],
             lC = [-6.856572108, -6.047588962, -5.187272946, -4.286373956, -3.355888578, -2.405090767, -1.440918462, -1.03594378, 0.6353156203, 0.6376556688]),
            (P = 16.0126, T = 1504.57, x = 0.4321, C = 0.001534, H = 0.006512,
             la = [-6.907755279, -5.920933096, -4.934110914, -3.947288731, -2.960466548, -1.973644365, -0.9868221827, -0.5280762202, -0.5080762202, 0.0],
             lC = [-6.903848176, -6.095225266, -5.235207527, -4.334533808, -3.404207023, -2.453515423, -1.489411889, -1.038076831, -0.5488035662, -0.1891252262]),
            (P = 18.3621, T = 1800.36, x = 0.452129, C = 0.0004321, H = 0.000658,
             la = [-6.907755279, -5.920933096, -4.934110914, -3.947288731, -2.960466548, -1.973644365, -0.9868221827, 0.0],
             lC = [-7.057053666, -6.318811439, -5.521089525, -4.670191686, -3.776463054, -2.851055738, -1.903672755, -0.9417175635]),
            # :default set, 29.6 GPa: a_H2O held on a DHMS ramp (capacity x30 within 0.02 in ln a)
            (P = 29.618217676572446, T = 1421.1808697676017, x = 0.04879408325769929, C = 0.00027797060705554846,
             H = 0.009922689577707571,
             la = [-6.907755278982137, -6.447238260383328, -5.986721241784519, -5.52620422318571, -5.065687204586901,
                   -4.605170185988091, -4.144653167389282, -3.6841361487904734, -3.223619130191664, -2.763102111592855,
                   -2.3025850929940455, -1.8420680743952367, -1.3815510557964275, -0.9210340371976182, -0.5983032117208524,
                   -0.5783032117208524, -0.4605170185988091, -0.07936307194890821, -0.05936307194890821, 0.0],
             lC = [-6.555251861674784, -6.324802919839209, -6.094304721734178, -5.863744543773214, -5.63310638548348,
                   -5.402370131275955, -5.171510501126524, -4.940495738953202, -4.7092859761887285, -4.477831194957404,
                   -4.246068700520263, -4.013919996768663, -3.781286942654586, -3.548047053673618, -3.3841502037431384,
                   0.9139419916400657, 0.9140335515625554, 0.9143695866300847, 2.0938595593416216, 2.0938595593416216]))
        bad = Tuple{Int,Float64}[]                                            # failing (case, fO2)
        for (j, c) in enumerate(cases), f in -15.0:1.0:8.0
            p = Point(P = c.P, T = c.T, phi = 0.0, Oex = 0.0, C = c.C, H = c.H, solid = table_solid(c.x), melt = basalt)
            r = solve(p; w = SolidWaterCurve(c.la, c.lC), fix = Fix(fO2 = f)).result
            r.status == CONVERGED && r.H_solid + r.H_fluid ≈ c.H && r.C_graphite + r.C_carbonate + r.C_fluid ≈ c.C || push!(bad, (j, f))
        end
        @test bad == Tuple{Int,Float64}[]
    end

    # Beyond every capacity, and below the all-metal floor: state at the bound, Oex not held
    @testset "Over and under budget" begin
        for (Oex, st, fb) in ((0.5, OVER_BUDGET, s.logfO2_hi), (-0.5, UNDER_BUDGET, s.logfO2_lo))
            r = solve(Point(P = 3.0, T = 1600.0, phi = 0.05, Oex = Oex, C = 1e-3, H = 2e-2, solid = harz, melt = basalt)).result
            @test r.status == st && r.logfO2 ≈ fb && sign(Oex - Osum(r)) == sign(Oex)
        end
    end

    # A melt without a solid and more reduced than FeO: only its H2 can hold the budget (the starts look at the iron)
    @testset "All melt, reduced" begin
        q(Oex) = Point(P = 3.225, T = 2004.0, phi = 1.0, Oex = Oex, C = 2.586e-3, H = 5.061e-3, solid = harz, melt = basalt)
        r = solve(q(-1.606e-6)).result
        @test r.status == CONVERGED && isapprox(Osum(r), -1.606e-6; atol = 1e-10) && r.O_meltH2 < 0
        @test solve(q(-0.05)).result.status == UNDER_BUDGET
    end

    # An offer that is not a number ends the settling of a liquid (it halved a NaN step for ever)
    @testset "No endless settling" begin
        w = terms(Point(P = 3.0, T = 1600.0, phi = 0.05, Oex = 0.0, C = 1e-3, H = 2e-2, solid = harz, melt = basalt), s, wc, Fix()).liquid
        q = offers(w, NaN, -1.0, -8.0, 0.0)
        @test !last(settle(w, _seed(w, offers(w, -1.0, -1.0, -8.0, 0.0), Val(:silicate)), q))
    end

    # Trace fluid at the graphite-saturation edge, on the solid-carbon ramp (StagYY cell, 0.27 GPa, 775 K, :default water curve)
    @testset "Graphite-saturation edge, trace fluid" begin
        p  = Point(P = 0.2654455, T = 774.7939, phi = 0.0, Oex = 4.2804e-6, C = 1.82778e-7, H = 0.03472918,
                   solid = table_solid(0.0130187), melt = table_solid(0.0130187))
        wg = SolidWaterCurve([-6.907755279, -6.44723826, -5.986721242, -5.526204223, -5.065687205, -4.605170186,
                              -4.144653167, -3.684136149, -3.22361913, -2.763102112, -2.302585093, -1.842068074,
                              -1.381551056, -0.9210340372, -0.4605170186, 0.0],
                             [-7.885672726, -7.653228273, -7.420224601, -7.186520818, -5.079601034, -4.004399267,
                              -3.569901618, -3.252854667, -1.759091816, -1.73532866, -1.718940631, -0.3827989918,
                              0.2024369355, 0.2647797611, 0.2888732996, 1.368911514])
        for sil in (false, true), f in -24.5:0.05:-23.0                       # pure C-O-H fluid, and with silicate
            r = solve(p; s = Settings(silicate = sil), w = wg, fix = Fix(fO2 = f)).result
            @test r.status == CONVERGED && r.H_solid + r.H_fluid ≈ p.H && r.C_graphite + r.C_carbonate + r.C_fluid ≈ p.C
        end
    end

    # Carbon dust (StagYY cell, 2 GPa): below what the O balance resolves, solved as C = 0, held as graphite
    @testset "Negligible carbon" begin
        q(C) = Point(P = 2.0, T = 1711.7, phi = 0.0, Oex = 8.77e-5, C = C, H = 9.32e-7, solid = harz, melt = basalt)
        r0, rd = solve(q(0.0)).result, solve(q(1.26e-44)).result
        @test rd.status == r0.status == CONVERGED && rd.logfO2 == r0.logfO2
        @test rd.C_graphite == 1.26e-44 && rd.C_melt == rd.C_fluid == 0
        @test rd.O_solid + rd.O_melt + rd.O_fluid == r0.O_solid + r0.O_melt + r0.O_fluid
    end

    # Hydrogen dust (StagYY top-layer cells, 0.84 GPa, 620 K, carbonate-saturated): the same, held as solid water
    @testset "Negligible hydrogen" begin
        q(H) = Point(P = 0.844, T = 623.3, phi = 0.0, Oex = 2.639e-4, C = 3.525e-5, H = H, solid = harz, melt = basalt)
        r0, rd = solve(q(0.0)).result, solve(q(1.0e-14)).result
        @test rd.status == r0.status == CONVERGED && rd.logfO2 == r0.logfO2
        @test rd.H_solid ≈ 1.0e-14 rtol = 1e-14
        @test rd.H_melt == rd.H_meltH2 == rd.H_fluid == 0
        @test rd.O_solid + rd.O_melt + rd.O_fluid == r0.O_solid + r0.O_melt + r0.O_fluid
        @test rd.C_graphite + rd.C_carbonate == r0.C_graphite + r0.C_carbonate
    end

    # Same cell (0.84 GPa, 624 K, its :default water curve: hydrous phase flat down to a = 1e-3), H above the negligible
    #  threshold: the solid holds more than the budget even at the lowest a_H2O (LA_FLOOR). Closed there by the solid
    @testset "Hydrogen floor" begin
        wf = SolidWaterCurve([-6.908, -6.447, -5.987, -5.526, -5.066, -4.605, -4.145, -3.684, -3.224, -2.763, -2.303,
                              -1.842, -1.382, -0.921, -0.461, 0.0],
                             [-1.298, -1.254, -1.208, -1.155, -1.088, -0.644, 0.878, 1.203, 1.234, 1.246, 1.282,
                              1.626, 1.856, 2.098, 2.433, 2.434])
        q(H) = Point(P = 0.8444, T = 623.89, phi = 0.0, Oex = 2.6872e-4, C = 3.3418e-5, H = H, solid = table_solid(0.2),
                     melt = table_solid(0.2))
        r0 = solve(q(0.0); w = wf).result
        for H in (1e-11, 1e-9)
            o = solve(q(H); w = wf); r = o.result
            @test o.eq.hfloor && r.status == CONVERGED
            @test r.logfO2 ≈ r0.logfO2 atol = 1e-8
            @test r.H_solid ≈ H rtol = 1e-14
            @test r.H_melt == r.H_meltH2 == r.H_fluid == 0
        end
    end

    # Just below the merging of melt and water (3.2 GPa, 1543 K), a little melt at rising hydrogen: melt alone, melt beside a
    # fluid, and one liquid once the fluid can take the whole melt. a_H2O rises all the way
    @testset "Melt, fluid and one liquid" begin
        p(H) = Point(P = 3.186, T = 1543.0, phi = 0.0058, Oex = 2.7e-6, C = 2.3e-3, H = H, solid = harz, melt = basalt)
        os = [solve(p(H)) for H in 10 .^ (-3.5:0.05:-1.0)]
        two = [o.eq.n[2] > 0 for o in os]
        @test all(o -> o.result.status == CONVERGED, os) && all(>(0), diff([o.eq.la for o in os]))
        @test !two[1] && !two[end] && count(!iszero, diff(two)) == 2
    end

end
