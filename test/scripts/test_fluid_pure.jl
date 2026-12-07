# Pure-species references of the fluid: Pitzer & Sterner (1994) H2O and CO2 against the reference EoS (IAPWS-95,
# Span-Wagner; values from CoolProp), the stable root from 1 bar up, the hybrid ln φ_i = ZD09(x) + Δ_i(P, T) and its
# thermodynamic consistency, the held shift above 10 GPa, the water activity's reference.
using ForwardDiff
using Emblem: ps94, PS94_H2O, PS94_CO2, fh2o_ps94, pure_shift, PURE_PCAP, point_constants, zd09, SP, N_SPECIES,
              SVector, R_GAS, _ps94_coeffs, _ps94_P, _ps94_P3, _ps94_root, _ps94_root1, _ps94_tc

@testset "Fluid pure-species references" begin

    Rcc = 10R_GAS                                                          # cm³ bar mol⁻¹ K⁻¹

    @testset "PS94 against IAPWS-95 and Span-Wagner" begin
        # (P [bar], T [K], ln φ reference): vapour and liquid below the critical point, supercritical
        bw, bc = NTuple{2,Float64}[], NTuple{2,Float64}[]                    # failing (P, T): H2O, CO2
        for (P, T, l) in ((1.0, 500.0, -0.0041), (20.0, 500.0, -0.0879), (50.0, 500.0, -0.7459), (1e3, 500.0, -3.2678),
                          (10.0, 873.0, -0.0046), (100.0, 873.0, -0.0470), (1e3, 1073.0, -0.1630), (1e4, 1273.0, 0.6095))
            isapprox(ps94(PS94_H2O, P, T).lnφ, l; atol = 0.05) || push!(bw, (P, T))
        end
        for (P, T, l) in ((1.0, 1000.0, 0.0002), (1e3, 1000.0, 0.2604), (5e3, 1100.0, 1.5673))
            isapprox(ps94(PS94_CO2, P, T).lnφ, l; atol = 0.02) || push!(bc, (P, T))
        end
        @test bw == NTuple{2,Float64}[]
        @test bc == NTuple{2,Float64}[]
    end

    # The root tolerance stays above the rounding noise of P(ρ): converged and right to Float32 resolution
    @testset "Float32" begin
        for C in (PS94_H2O, PS94_CO2)
            d = [Float64(ps94(C, Float32(P), Float32(T)).lnφ) - ps94(C, P, T).lnφ for P in exp10.(range(2, 5.4; length = 120)),
                 T in range(700.0, 4000.0; length = 100)]
            @test count(!isfinite, d) <= 12 && maximum(abs, filter(isfinite, d)) < 2e-4     # 0.1 % of the states
        end
    end

    @testset "Ideal gas at 1 bar (gas root found at low pressure)" begin
        bw, bc = Float64[], Float64[]                                         # failing T: H2O, CO2
        for T in (500.0, 873.0, 1273.0, 1673.0, 2000.0)
            isapprox(fh2o_ps94(1e-4, T), 1e-4; rtol = 1e-2) || push!(bw, T)  # f_H2O [GPa] at 1 bar
            abs(ps94(PS94_CO2, 1.0, T).lnφ) < 1e-2 || push!(bc, T)
        end
        @test bw == Float64[]
        @test bc == Float64[]
        # Below the critical point: the stable root changes at saturation (~26 bar at 500 K), f continuous across it
        lf(P) = ps94(PS94_H2O, P, 500.0).lnφ + log(P)
        @test abs(lf(27.0) - lf(26.0)) < 0.05
        @test ps94(PS94_H2O, 20.0, 500.0).V > 1000                            # vapour
        @test ps94(PS94_H2O, 50.0, 500.0).V < 25                              # liquid
    end

    @testset "Consistency: d ln φ / dP = V / RT − 1 / P (AD)" begin
        for C in (PS94_H2O, PS94_CO2), (P, T) in ((5e2, 900.0), (3e4, 1373.15), (8e4, 1700.0))
            d = ForwardDiff.derivative(q -> ps94(C, q, T).lnφ, P)
            @test d ≈ ps94(C, P, T).V / (Rcc * T) - 1 / P rtol = 1e-8
        end
    end

    @testset "Root above the critical T: one root, Halley" begin
        nmono = 0; nroot = 0; nd2 = 0
        for C in (PS94_H2O, PS94_CO2)
            for T in (_ps94_tc(C), 700.0, 1200.0, 2500.0, 4500.0)                # P(ρ) rises strictly: one root
                c = _ps94_coeffs(C, T); RT = 1e6R_GAS * T
                nmono += !all(r -> _ps94_P(r, c, RT)[2] > 0, range(1e-6, 0.4, length = 20_000))
            end
            for P in exp.(range(log(1e2), log(1e6), length = 25)), T in range(_ps94_tc(C) + 1, 4500.0, length = 25)
                c = _ps94_coeffs(C, T); RT = 1e6R_GAS * T; Pp = 1e5P
                ρ1 = _ps94_root1(c, RT, Pp); ρg = _ps94_root(c, RT, Pp, Pp / RT); ρl = _ps94_root(c, RT, Pp, 0.1)
                nroot += !(isapprox(ρ1, ρg; rtol = 1e-11) && isapprox(ρ1, ρl; rtol = 1e-11))   # both starts, the same root
                h = 1e-6ρ1; fd = (_ps94_P(ρ1 + h, c, RT)[2] - _ps94_P(ρ1 - h, c, RT)[2]) / 2h
                q = _ps94_P3(ρ1, c, RT)
                nd2 += !(q[1:2] === _ps94_P(ρ1, c, RT) && isapprox(q[3], fd; rtol = 1e-5))
            end
        end
        @test nmono == 0 && nroot == 0 && nd2 == 0
    end

    @testset "Hybrid: ZD09 mixing on the PS94 pure species" begin
        pure(i) = SVector{N_SPECIES,Float64}(ntuple(j -> j == i ? 1.0 : 0.0, N_SPECIES))
        bl, bV = Tuple{Float64,Float64,Int}[], Tuple{Float64,Float64,Int}[]  # failing (P, T, species)
        bz, br = NTuple{2,Float64}[], NTuple{2,Float64}[]                    # failing (P, T)
        for (P, T) in ((1.0, 1473.15), (5e3, 1273.15), (3e4, 1073.15), (1e5, 1673.15))
            d = pure_shift(P, T)
            for (i, C) in ((SP.H2O, PS94_H2O), (SP.CO2, PS94_CO2))
                isapprox(zd09(pure(i), P, T).lnφ[i] + d.dlnφ[i], ps94(C, P, T).lnφ; atol = 1e-10) ||
                    push!(bl, (P, T, i))
                isapprox(zd09(pure(i), P, T).V + d.dV[i], ps94(C, P, T).V; rtol = 1e-10) || push!(bV, (P, T, i))
            end
            all(iszero, d.dlnφ[[SP.CH4, SP.H2, SP.CO, SP.O2, SP.C2H6]]) || push!(bz, (P, T))
            isapprox(point_constants(P, T).lnphi_H2O, ps94(PS94_H2O, P, T).lnφ; atol = 1e-10) || push!(br, (P, T))
        end
        @test bl == Tuple{Float64,Float64,Int}[]
        @test bV == Tuple{Float64,Float64,Int}[]
        @test bz == NTuple{2,Float64}[]                                       # no shift on the other species
        @test br == NTuple{2,Float64}[]                                       # water activity reference
        # One pure-water ZD09 solve up to PURE_PCAP: point_constants = the reference taken on its own, bitwise
        for (P, T) in ((1.0, 900.0), (5e3, 1273.15), (PURE_PCAP, 1673.15), (2PURE_PCAP, 1673.15), (1e6, 3000.0))
            @test point_constants(P, T).lnphi_H2O === Emblem.lnphi_H2O_pure(P, T) + pure_shift(P, T).dlnφ[SP.H2O]
        end
        # Above PURE_PCAP: the shift held, no volume term (ZD09 volumes)
        d10, d20 = pure_shift(PURE_PCAP, 1673.15), pure_shift(2PURE_PCAP, 1673.15)
        @test d20.dlnφ == d10.dlnφ
        @test all(iszero, d20.dV)
        # Mixture consistency: Σ x_i ∂ln φ_i/∂P = V/RT − 1/P with V = V_ZD09 + Σ x_i ΔV_i
        x = SVector(0.15, 0.45, 0.2, 0.1, 0.05, 0.0, 0.05)
        for (P, T) in ((5e3, 1273.15), (4e4, 1573.15))
            lnφ(q) = zd09(x, q, T).lnφ .+ pure_shift(q, T).dlnφ
            V = zd09(x, P, T).V + sum(x .* pure_shift(P, T).dV)
            @test sum(x .* ForwardDiff.derivative(lnφ, P)) ≈ V / (Rcc * T) - 1 / P rtol = 1e-7
        end
    end

    @testset "Allocations" begin
        point_constants(3e4, 1373.15)
        @test (@allocated point_constants(3e4, 1373.15)) == 0
        @test (@allocated pure_shift(3e4, 1373.15)) == 0
    end

    @testset "Integer temperature" begin                                  # T = 1600 (not 1600.0): float coefficients
        @test point_constants(3e4, 1600) == point_constants(3e4, 1600.0)
        @test pure_shift(3e4, 1600) == pure_shift(3e4, 1600.0)
    end

end
