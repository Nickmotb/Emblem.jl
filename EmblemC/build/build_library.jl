# Builds libemblem with PackageCompiler into EmblemC/build/libemblem/{lib,include,share}.
#   julia --project=EmblemC/build EmblemC/build/build_library.jl [--gpu=none] [--cpu=<target>] [--cc=<compiler>]
# Build on each target architecture (Euler for production). --cpu=native for the build machine only.
using PackageCompiler

const BUILD = @__DIR__
const ROOT  = dirname(BUILD)

function opt(name, default)
    i = findlast(a -> startswith(a, "--$name="), ARGS)
    return i === nothing ? default : String(split(ARGS[i], "="; limit = 2)[2])
end
const GPU = opt("gpu", "none")
const CPU = opt("cpu", PackageCompiler.default_app_cpu_target())
GPU == "none" || error("--gpu=$GPU: only the CPU flavour exists yet (the CUDA flavour comes with EmblemCCUDAExt)")

# --- C compiler: --cc, else JULIA_CC, else the first of cc, gcc, clang that links a shared library here
function links(cc)
    Sys.which(first(Base.shell_split(cc))) === nothing && return false
    mktempdir() do d
        write(joinpath(d, "t.c"), "int emblem_probe(void) { return 0; }\n")
        success(pipeline(`$(Base.shell_split(cc)) -shared -fPIC $(joinpath(d, "t.c")) -o $(joinpath(d, "t.so"))`;
                         stdout = devnull, stderr = devnull))
    end
end
const CC = something(opt("cc", nothing), get(ENV, "JULIA_CC", nothing), filter(links, ["cc", "gcc", "clang"])...,
                     Some(nothing))
CC === nothing && error("no C compiler links a shared library here; pass --cc=<compiler>")
links(CC) || error("--cc/JULIA_CC = $CC cannot link a shared library here")
println("C compiler: ", CC)

julia = `$(Base.julia_cmd()) --startup-file=no --project=$ROOT`
run(`$julia -e 'using Pkg; Pkg.instantiate()'`)
run(`$julia $(joinpath(BUILD, "gen_interfaces.jl"))`)

withenv("JULIA_NUM_THREADS" => "2", "JULIA_CC" => CC) do     # the precompile run reaches the threaded path
    create_library(ROOT, joinpath(BUILD, "libemblem");
                   lib_name = "emblem",
                   precompile_execution_file = joinpath(BUILD, "precompile_lib.jl"),
                   header_files = [joinpath(ROOT, "include", "emblem.h")],
                   julia_init_c_file = [PackageCompiler.default_julia_init(), joinpath(ROOT, "c", "emblem_start.c")],
                   cpu_target = CPU,
                   force = true)
end
println("libemblem built in ", joinpath(BUILD, "libemblem"))
