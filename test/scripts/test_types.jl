using ForwardDiff
using EMBLEM: OX, N_OXIDES, oxide_slots, Composition, Point, Settings, Result, Status, NOT_SOLVED, SVector,
              SP, N_SPECIES, SPECIES_MASS, ALL_SPECIES, DEFAULT_SPECIES

@testset "Types" begin

    # Test composition
    kw   = (SiO2 = 0.4347, MgO = 0.4597, FeO = 0.0835, CaO = 0.0090, Al2O3 = 0.0100, Na2O = 0.0001, Cr2O3 = 0.0030)
    harz = Composition(SVector(values(kw)))

    @testset "Oxide slots" begin
        @test isbits(OX)
        @test collect(values(OX)) == 1:N_OXIDES
    end

    @testset "Species slots and masks" begin
        @test isbits(SP)
        @test collect(values(SP)) == 1:N_SPECIES
        @test keys(SP) == keys(SPECIES_MASS)
        @test Settings().species == DEFAULT_SPECIES && !Settings().species[SP.O2] && count(ALL_SPECIES) == N_SPECIES
        # Test with species switched off (no O2, no C2H6)
        nospecies = ntuple(i -> i ∉ (SP.O2, SP.C2H6), N_SPECIES)
        s = Settings(species = nospecies)
        @test !s.species[SP.O2] && !s.species[SP.C2H6]
        @test count(s.species) == 5
        @test isbits(s)
    end

    @testset "Composition" begin
        @test sum(harz.w) ≈ 1
        @test harz[OX.FeO] ≈ 0.0835 / sum(values(kw))
        # Automatic reordering of oxides to match OX.
        names = ["Cr2O3", "Na2O", "Al2O3", "CaO", "FeO", "MgO", "SiO2"]
        vals  = [getfield(kw, Symbol(n)) for n in names]
        @test Composition(names, vals).w ≈ harz.w
        @test Composition(Symbol.(names), vals).w ≈ harz.w
        # Missing oxides are zero
        sub = Composition(["MgO", "SiO2"], [1, 1])
        @test sub.w ≈ SVector(0.5, 0.5, 0, 0, 0, 0, 0)
        @test eltype(sub.w) === Float64
        @test eltype(Composition(["SiO2"], [1.0f0]).w) === Float32
        # What should throw.
        @test_throws ArgumentError Composition(["SiO2", "MgO"], [-0.1, 1.0])
        @test_throws ArgumentError Composition(["SiO2"], [0.0])
        @test_throws ArgumentError Composition(["SiO2", "K2O"], [0.5, 0.5])
        @test_throws ArgumentError Composition(["SiO2", "SiO2"], [0.5, 0.5])
        @test_throws ArgumentError Composition(["SiO2"], [0.5, 0.5])
    end

    @testset "Point" begin
        # Type tests
        p = Point(P = 5, T = 1600, phi = 0.01, Oex = -1e-3, C = 1e-4, H = 1e-3, solid = harz, melt = harz)
        @test p isa Point{Float64}
        @test p.Oex == -1e-3
        p32 = Point(P = 5, T = 1600, phi = 0.01f0, Oex = 0, C = 0, H = 0,
                    solid = Composition(["SiO2"], [1.0f0]), melt = Composition(["SiO2"], [1.0f0]))
        @test p32 isa Point{Float32}
        base = (P = 5, T = 1600, phi = 0.01, Oex = 0, C = 0, H = 0, solid = harz, melt = harz)
        # What should throw (unphysical).
        @test_throws ArgumentError Point(; base..., P = -1)
        @test_throws ArgumentError Point(; base..., T = 0)
        @test_throws ArgumentError Point(; base..., phi = 1.5)
        @test_throws ArgumentError Point(; base..., C = -1e-3)
        @test_throws ArgumentError Point(; base..., H = -1e-3)
    end

    @testset "isbits" begin
        # Test GPU-safety
        for F in (Float64, Float32)
            @test isbitstype(Composition{F})
            @test isbitstype(Point{F})
            @test isbitstype(Settings{F,Tuple{}})
            @test isbitstype(Result{F,Tuple{}})
            # Selected extras stay isbits: tags in Settings, numbers in Result
            sx = Settings{F}(extras = EMBLEM.select_outputs(:aH2O, :dFMQ))
            @test isbits(sx) && isbits(Result{F}(sx)) && length(Result{F}(sx).extras) == 2
        end
        @test isbitstype(Status)
        # Test AD compatibility on GPU kernels
        D = ForwardDiff.Dual{Nothing,Float64,1}
        @test isbitstype(Composition{D})
        @test isbitstype(Point{D})
        @test isbitstype(Result{D,Tuple{}})
    end

    @testset "Dual compatibility" begin
        # d/dx of the normalised FeO fraction when FeO = x and everything else fixed
        rest = sum(values(kw)) - kw.FeO
        f(x) = Composition(SVector(merge(kw, (FeO = x,))...))[OX.FeO]
        x0 = kw.FeO
        @test ForwardDiff.derivative(f, x0) ≈ rest / (rest + x0)^2
        # Point built from Duals keeps the Dual type
        g(T) = Point(P = 5.0, T = T, phi = 0.01, Oex = 1e-3, C = 0.0, H = 0.0, solid = harz, melt = harz).T
        @test ForwardDiff.derivative(g, 1600.0) == 1.0
        @test Result{ForwardDiff.Dual{Nothing,Float64,1}}().status == NOT_SOLVED
    end

end
