using Emblem
using Test
using Aqua

# JET: released Julia 1.13+ only (older JETs report Base internals reached from generic signatures)
const RUN_JET = isempty(VERSION.prerelease) && VERSION >= v"1.13"
@static if RUN_JET
    using JET
end

# Real-GPU test on the first working backend found (skip with Pkg.test(test_args = ["nogpu"])).
function _detect_gpu()
    ("nogpu" in ARGS || get(ENV, "CI", "") == "true") && return nothing   # GitHub Actions sets CI=true
    for (pkg, host) in ((:Metal, Sys.isapple()), (:CUDA, !Sys.isapple()), (:AMDGPU, Sys.islinux()))
        host && Base.find_package(string(pkg)) !== nothing || continue
        try
            @eval using $pkg
            Base.invokelatest(() -> getfield(Main, pkg).functional()) && return pkg   # new binding: latest world
        catch
        end
    end
    return nothing
end

@testset "Emblem.jl" begin

    @testset "Loading" begin
        @test Emblem isa Module
    end

    # JET first, before any GPU package is loaded: with one loaded, JET follows generic broadcasts in the
    # CPU setup code (fits, table specs) into GPUArrays/KernelAbstractions internals and reports those
    @static if RUN_JET
        @testset "JET static analysis" begin
            JET.test_package(Emblem)
            # The KernelAbstractions extension (test_package does not see extensions): KA alone, no GPU package
            @eval import KernelAbstractions
            ext = Base.get_extension(Emblem, :EmblemKernelAbstractionsExt)
            @test ext isa Module
            JET.test_package(ext; target_modules = (ext,))
        end
    end

    # Package QA: ambiguities, unbound type parameters, exports, stale deps, compat, piracy, persistent tasks
    @testset "Aqua" begin
        Aqua.test_all(Emblem)
    end

    # CI: the essentials only (synthetic tables, no MAGEMin, no GPU)
    include("scripts/test_regressions.jl")  # points that failed before their fixes
    include("scripts/test_essentials.jl")   # tables, bulk, imposed fO2, exotic slices, robustness

    # Local only (julia --project=test test/scripts/test_<name>.jl, or uncomment)
    # include("scripts/test_constants.jl")
    # include("scripts/test_zd09.jl")
    # include("scripts/test_thermo.jl")
    # include("scripts/test_iron.jl")
    # include("scripts/test_carbon.jl")
    # include("scripts/test_hydrogen.jl")
    # include("scripts/test_inner.jl")      # ~35 s
    # include("scripts/test_outer.jl")      # ~47 s
    # include("scripts/test_types.jl")
    # include("scripts/test_devices.jl")
    # include("scripts/test_precision.jl")
    # include("scripts/test_fluid_pure.jl")   # PS94 pure H2O/CO2 and the hybrid fluid
    # include("scripts/test_melt_water.jl")   # melt water: Sun & Yao / Burnham / Gerya et al. by pressure
    # include("scripts/test_carb_buffer.jl")  # the solid's carbonate-graphite buffer (MAGEMin parts: local only)
    # include("scripts/test_solid.jl")
    # include("scripts/test_outputs.jl")
    # include("scripts/test_fixed_fO2.jl")
    # include("scripts/test_constraints.jl")  # open-system constraints (Fix)
    # include("scripts/test_tables.jl")
    # include("scripts/test_exotic.jl")       # exotic slices from gen/coarse (not on CI)
    # include("scripts/test_bulk.jl")
    # include("scripts/test_gpu_bulk.jl")     # host side of GPU bulk (launches: test_gpu.jl)
    # include("scripts/test_contract.jl")     # inference, 0 B, JET per entry point, precision and profile
    # include("scripts/test_fuzz.jl")         # random and extreme inputs
    # include("scripts/test_ad.jl")           # ForwardDiff through every table-mode entry point vs FD (dual compile: minutes)
    # benchmark/test/runtests.jl              # benchmark helpers: own env (julia --project=benchmark ...)

    # Real GPU (local: Metal / CUDA / AMDGPU; never on CI)
    gpu = _detect_gpu() # loads the GPU package (after JET)
    @eval const GPU_BACKEND = $(QuoteNode(gpu))
    if gpu !== nothing
        include("scripts/test_gpu.jl")
    else
        @info "No working GPU backend found: real-GPU test skipped"
    end

end
