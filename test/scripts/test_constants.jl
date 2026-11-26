@testset "Constants" begin

    @testset "isbits" begin
        @test isbits(Emblem.ATOMIC_MASS)
        @test isbits(Emblem.OXIDE_MASS)
        @test isbits(Emblem.SPECIES_MASS)
    end

    @testset "Fundamental values" begin
        @test Emblem.R_GAS === 8.31446261815324
        @test Emblem.N_A   === 6.02214076e23
        @test Emblem.GPA_TO_BAR * Emblem.BAR_TO_GPA ≈ 1.0
        @test exp(Emblem.LN10) ≈ 10.0
    end

    @testset "Derived molar masses" begin
        A = Emblem.ATOMIC_MASS
        @test Emblem.OXIDE_MASS.FeO      ≈ A.Fe + A.O
        @test Emblem.OXIDE_MASS.Al2O3    ≈ 2A.Al + 3A.O
        @test Emblem.SPECIES_MASS.H2O    ≈ 2A.H + A.O
        @test Emblem.SPECIES_MASS.C2H6   ≈ 2A.C + 6A.H
        @test keys(Emblem.SPECIES_MASS) == (:CH4, :H2O, :CO2, :H2, :CO, :O2, :C2H6)
    end

end
