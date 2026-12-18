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
    # include("scripts/test_laws.jl")         # each law against a reference or an identity
    # include("scripts/test_solver.jl")       # planted roots, limit cases, allocations, outputs
    # include("scripts/test_gpu_bulk.jl")     # host side of GPU bulk (launches: test_gpu.jl)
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
