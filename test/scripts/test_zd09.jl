using ForwardDiff
using Emblem: SVector
using Emblem: zd09, SP, N_SPECIES, R_GAS

@testset "ZD09" begin

    xmix = SVector(0.2, 0.3, 0.15, 0.1, 0.1, 0.05, 0.1)   # all 7 species, C2H6 and O2 included
    xw   = SVector(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)     # pure H2O
    Rcc  = 10R_GAS                                        # cm³ bar mol⁻¹ K⁻¹

    @testset "Ideal-gas limit" begin
        r = zd09(xmix, 1.0, 2000.0)
        @test all(abs.(r.lnφ) .< 1e-3)
        @test isapprox(r.V, Rcc * 2000.0 / 1.0; rtol = 1e-3)
    end

    @testset "Thermodynamic consistency (AD through the root)" begin
        # Σᵢ xᵢ ∂lnφᵢ/∂P = V/(RT) - 1/P
        for (x, P, T) in ((xw, 3.0e4, 1600.0), (xmix, 2.0e4, 1400.0))
            dlnφ = ForwardDiff.derivative(p -> zd09(x, p, T).lnφ, P)
            V    = zd09(x, P, T).V
            @test isapprox(sum(x .* dlnφ), V / (Rcc * T) - 1 / P; rtol = 1e-8)
        end
    end

    @testset "Pure H2 against NIST (Leachman et al. 2009), 1000 K" begin
        # φ from the NIST volumes by ∫(Z-1)/P dP; Table 4 constants: +15 % at 1 GPa, +31 % at 1.5 GPa
        xh = SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        @test isapprox(zd09(xh, 5.0e3, 1000.0).V, 30.39; rtol = 0.01)
        for (P, φ) in ((1.0e4, 5.33), (1.5e4, 10.92))
            @test isapprox(exp(zd09(xh, P, 1000.0).lnφ[SP.H2]), φ; rtol = 0.05)
        end
    end

    @testset "Failure returns NaN" begin
        r = zd09(zero(xmix), 2.0e4, 1400.0)
        @test isnan(r.V)
        @test all(isnan, r.lnφ)
    end

    @testset "Types and allocations" begin
        # Test result type
        r = zd09(xmix, 2.0e4, 1400.0)
        @test isbits(r)
        @test r.V isa Float64
        @test eltype(r.lnφ) === Float64
        Td = ForwardDiff.Dual{Nothing}(1400.0, 1.0)
        rd = zd09(xmix, 2.0e4, Td)
        @test rd.V isa ForwardDiff.Dual
        @test isbits(rd)
        # Test allocations
        alloc(x, P, T) = @allocated zd09(x, P, T)
        alloc(xmix, 2.0e4, 1400.0)
        @test alloc(xmix, 2.0e4, 1400.0) == 0
        @static if RUN_JET
            JET.@test_opt zd09(xmix, 2.0e4, 1400.0)
        end
    end

end
