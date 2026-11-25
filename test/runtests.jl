using EMBLEM
using Test

# JET: Run static analysis only for Julia versions that released.
const RUN_JET = isempty(VERSION.prerelease)
@static if RUN_JET
    using JET
end

@testset "EMBLEM.jl" begin

    @testset "Loading" begin
        @test EMBLEM isa Module
    end

    # Test suite
    include("scripts/test_constants.jl")
    include("scripts/test_types.jl")
    include("scripts/test_zd09.jl")
    include("scripts/test_thermo.jl")
    include("scripts/test_iron.jl")
    include("scripts/test_carbon.jl")
    include("scripts/test_hydrogen.jl")
    include("scripts/test_inner.jl")
    include("scripts/test_precision.jl")

    @static if RUN_JET
        @testset "JET static analysis" begin
            JET.test_package(EMBLEM)
        end
    end

end
