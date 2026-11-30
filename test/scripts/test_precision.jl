using Emblem: Composition, Point, SVector
using Emblem: zd09, deng20_dV_integral, melt_iron_dV_integral, DENG20_FE12_FIT, DENG20_INTERP, ZHANG24,
              point_constants, PointConstants, MeltIronTerm, SolidIronTerm, SolidFeCurve,
              MeltCarbonTerm, SolidCarbonTerm, oxygen, logfO2, Settings,
              WaterActivity, ln_aw, MeltH2Term, MeltWaterTerm, SolidWaterTerm, SolidWaterCurve, hydrogen

# Float32 inputs must maintain their type to keep Metal compatibility
@testset "Working precision" begin

    for F in (Float32, Float64)
        @testset "$F" begin
            harz = Composition(SVector{7,F}(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
            bas  = Composition(SVector{7,F}(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
            p    = Point(P = F(3), T = F(1600), phi = F(0.1), Oex = F(1e-3), C = F(1e-4), H = F(1e-3),
                         solid = harz, melt = bas)
            s    = Settings{F}()
            Pbar, T = F(3e4), F(1600)

            # ZD09 EoS
            x = SVector{7,F}(0.1, 0.5, 0.2, 0.1, 0.05, 0.0, 0.05)
            @test zd09(x, Pbar, T).V isa F
            @test eltype(zd09(x, Pbar, T).lnφ) == F
            @test deng20_dV_integral(Pbar, T, DENG20_FE12_FIT) isa F
            @test melt_iron_dV_integral(Pbar, T, F(0.2), DENG20_INTERP) isa F
            @test melt_iron_dV_integral(Pbar, T, F(0.2), ZHANG24) isa F
            @test melt_iron_dV_integral(F(5e5), F(4000), F(0.2), ZHANG24) isa F     # split path above DENG20_TC

            # Point constants
            pc = point_constants(Pbar, T)
            @test pc isa PointConstants{F}

            # Melt and solid iron terms
            mi = MeltIronTerm(p, pc, s)
            @test mi isa MeltIronTerm{F}
            @test oxygen(mi, F(-8)) isa F
            curve = SolidFeCurve{F,Vector{F}}(F[-0.002, 0, 0.002], F[-12, -8, -4], F[0.01, 0, 0], F(-0.003))
            si = SolidIronTerm(p, pc, s, curve)
            @test si isa SolidIronTerm{F}
            @test oxygen(si, F(-8)) isa F && oxygen(si, F(0)) isa F
            @test isfinite(logfO2(si, si.stoich))          # top edge stays finite in F

            # Melt and solid carbon terms
            mc = MeltCarbonTerm(p, pc, s)
            sc = SolidCarbonTerm(p, pc, s)
            @test mc isa MeltCarbonTerm{F} && sc isa SolidCarbonTerm{F}
            @test oxygen(mc, F(-1), pc.logfO2_EMOG) isa F
            @test oxygen(sc, F(-0.1), pc.logfO2_EMOG) isa F

            # Water activity and hydrogen terms
            wa = WaterActivity(p, pc, s)
            la = ln_aw(wa, F(5), pc.logfO2_EMOG)
            @test wa isa WaterActivity{F} && la isa F
            mh = MeltH2Term(p, pc, s)
            mw = MeltWaterTerm(p, pc, s)
            sw = SolidWaterTerm(p, pc, s, SolidWaterCurve{F,Vector{F}}(F[-6, -3, 0], F[-4, -1, 0]))
            @test mh isa MeltH2Term{F} && mw isa MeltWaterTerm{F} && sw isa SolidWaterTerm{F}
            @test oxygen(mh, F(5)) isa F
            @test hydrogen(mw, la) isa F && hydrogen(sw, la) isa F
        end
    end

    # Float32 against Float64 on the (P, T) constants: agreement to Float32 resolution
    c32 = point_constants(3.0f4, 1600.0f0)
    c64 = point_constants(3.0e4, 1600.0)
    @test c32.logfO2_EMOG ≈ c64.logfO2_EMOG rtol = 1e-4
    @test c32.logB_melt ≈ c64.logB_melt rtol = 1e-5
    @test c32.lnphi_H2O ≈ c64.lnphi_H2O rtol = 1e-4
    @test all(isapprox.(c32.lnK, c64.lnK; rtol = 1e-4, atol = 1e-3))
end
