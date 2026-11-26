using ForwardDiff
using Emblem: N_SPECIES, R_GAS
using Emblem: lnK_formation, logfO2_EMOG, point_constants, PointConstants, gibbs, gibbs_solid,
              GPH_DATA, DIAM_DATA, C2H6_DATA, T_REF, NU_C, NU_H2, NU_O2, ATOMIC_MASS, LN10

@testset "Thermodynamics" begin

    @testset "Pressure derivative (AD)" begin
        # ∂lnKᵢ/∂P = ν_C,ᵢ·V_C/(RT): gases at a 1-bar standard state, carbon at P (stable polymorph)
        function V_carbon(P, T)
            d = gibbs_solid(P, T, GPH_DATA) <= gibbs_solid(P, T, DIAM_DATA) ? GPH_DATA : DIAM_DATA
            V0T = d.V0 * exp(d.b1 * (T - T_REF) + 2d.b5 * (sqrt(T) - sqrt(T_REF)))
            K   = d.b6 + d.b7 * (T - T_REF)
            return V0T * (1 + d.b8 * (P - 1) / K)^(-1 / d.b8)          # J/bar
        end
        for (P, T) in ((2.0e4, 1400.0), (1.0e5, 2000.0))
            dk = ForwardDiff.derivative(p -> lnK_formation(p, T), P)
            for i in 1:N_SPECIES
                @test isapprox(dk[i], NU_C[i] * V_carbon(P, T) / (R_GAS * T); atol = 1e-14, rtol = 1e-10)
            end
        end
    end

    @testset "Types and allocations" begin
        # Test type of PointConstants and AD compatibility
        pc = point_constants(2.0e4, 1400.0)
        @test pc isa PointConstants{Float64}
        @test isbits(pc)
        for F in (Float32, ForwardDiff.Dual{Nothing,Float64,1})
            @test isbitstype(PointConstants{F})
        end
        pd = point_constants(2.0e4, ForwardDiff.Dual{Nothing}(1400.0, 1.0))
        @test pd.logfO2_EMOG isa ForwardDiff.Dual
        alloc(P, T) = @allocated point_constants(P, T)
        alloc(2.0e4, 1400.0)
        @test alloc(2.0e4, 1400.0) == 0
        @static if RUN_JET
            JET.@test_opt point_constants(2.0e4, 1400.0)
        end
    end

end
