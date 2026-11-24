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
    include("test_constants.jl")
    include("test_types.jl")
    include("test_zd09.jl")
    include("test_thermo.jl")

    @static if RUN_JET
        @testset "JET static analysis" begin
            JET.test_package(EMBLEM)
        end
    end

end
