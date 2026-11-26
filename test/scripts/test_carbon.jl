using ForwardDiff
using Emblem: Composition, Point, SVector
using Emblem: MeltCarbonTerm, SolidCarbonTerm, XCO2, carbon, carbonate, carbonate_share, aCcap, oxygen,
              softcap, logistic, point_constants, Settings, ATOMIC_MASS, LN10

@testset "Carbon terms" begin

    basalt = Composition(SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
    harz   = Composition(SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
    p  = Point(P = 3.0, T = 1600.0, phi = 0.1, Oex = 1e-3, C = 1e-4, H = 1e-3, solid = harz, melt = basalt)
    pc = point_constants(3.0e4, 1600.0)
    s  = Settings()
    mt = MeltCarbonTerm(p, pc, s)
    st = SolidCarbonTerm(p, pc, s)
    fE = pc.logfO2_EMOG

    @testset "Types and allocations" begin
        @test isbits(mt) && isbits(st)
        D = ForwardDiff.Dual{Nothing,Float64,1}
        @test isbitstype(MeltCarbonTerm{D}) && isbitstype(SolidCarbonTerm{D})
        fd = ForwardDiff.Dual{Nothing}(fE - 1.0, 1.0)
        @test carbon(mt, -3.0, fd) isa ForwardDiff.Dual
        @test oxygen(st, -0.1, fd) isa ForwardDiff.Dual
        alloc(t, x, f) = @allocated oxygen(t, x, f)
        alloc(mt, -3.0, -8.0); alloc(st, -3.0, -8.0)
        @test alloc(mt, -3.0, -8.0) == 0
        @test alloc(st, -3.0, -8.0) == 0
        @static if RUN_JET
            JET.@test_opt carbon(mt, -3.0, -8.0)
            JET.@test_opt oxygen(st, -3.0, -8.0)
            JET.@test_opt MeltCarbonTerm(p, pc, s)
            JET.@test_opt SolidCarbonTerm(p, pc, s)
        end
    end

end
