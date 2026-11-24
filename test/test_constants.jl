@testset "Constants" begin

    @testset "isbits" begin
        @test isbits(EMBLEM.ATOMIC_MASS)
        @test isbits(EMBLEM.OXIDE_MASS)
        @test isbits(EMBLEM.SPECIES_MASS)
    end

    @testset "Fundamental values" begin
        @test EMBLEM.R_GAS === 8.31446261815324
        @test EMBLEM.N_A   === 6.02214076e23
        @test EMBLEM.GPA_TO_BAR * EMBLEM.BAR_TO_GPA ≈ 1.0
        @test exp(EMBLEM.LN10) ≈ 10.0
    end

    @testset "Derived molar masses" begin
        A = EMBLEM.ATOMIC_MASS
        @test EMBLEM.OXIDE_MASS.FeO      ≈ A.Fe + A.O
        @test EMBLEM.OXIDE_MASS.Al2O3    ≈ 2A.Al + 3A.O
        @test EMBLEM.SPECIES_MASS.H2O    ≈ 2A.H + A.O
        @test EMBLEM.SPECIES_MASS.C2H6   ≈ 2A.C + 6A.H
        @test keys(EMBLEM.SPECIES_MASS) == (:CH4, :H2O, :CO2, :H2, :CO, :O2, :C2H6)
    end

end
