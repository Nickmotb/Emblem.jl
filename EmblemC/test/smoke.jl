# Library smoke test: Julia reference (10^4 cells, :coarse), then the C and Fortran callers against the built libemblem
# with 1 and 4 threads, on the device the build is tested for. Run after build_library.jl:
#   julia --project=EmblemC EmblemC/test/smoke.jl                                     # CPU
#   julia --project=EmblemC/build/flavour/cuda EmblemC/test/smoke.jl --device=gpu [--precision=32]
#   julia --project=EmblemC EmblemC/test/smoke.jl --flavour=cuda                     # a GPU flavour on the CPU
# The reference runs the same device and precision through the Julia entry points, so the library must reproduce it
# (RTOL below; the GPU against the CPU is EmblemC/test/gpu.jl's). Compilers: CC (else cc, gcc, clang) and FC
# (else gfortran).
using EmblemC, Emblem
using EmblemC: NIN, NOUT, NSTATE, OK, DEVICE_CPU, DEVICE_GPU

opt(name, default) = (i = findlast(a -> startswith(a, "--$name="), ARGS);
                      i === nothing ? default : String(split(ARGS[i], "="; limit = 2)[2]))
const DEVICE = opt("device", "cpu")
const PREC   = parse(Int, opt("precision", "64"))
const MODE   = DEVICE == "gpu" ? DEVICE_GPU : DEVICE_CPU
# --- Relative tolerance on the rows (statuses exact). The library's code (PackageCompiler's multi-versioned CPU target)
#     and this session's JIT round differently, moved by up to ~3e-8 through the iterative solve (x86; on the Mac they
#     match to 1e-12); a Float32 kernel amplifies that
const RTOL   = DEVICE == "gpu" && PREC == 32 ? "1e-4" : "1e-7"
backend = nothing
if DEVICE == "gpu"                                            # the flavour's backend: EmblemC<Backend>Ext sets the adapter
    for pkg in (:CUDA, :Metal, :AMDGPU)
        Base.find_package(string(pkg)) === nothing || (@eval using $pkg; global backend = lowercase(string(pkg)); break)
    end
    backend === nothing && error("--device=gpu: run from a GPU flavour project (EmblemC/build/flavour/<gpu>)")
end
const FLAVOUR = opt("flavour", something(backend, "none"))   # which build: build/libemblem[-<gpu>]

const ROOT = dirname(@__DIR__)
const LIB  = joinpath(ROOT, "build", FLAVOUR == "none" ? "libemblem" : "libemblem-$FLAVOUR")
const WORK = joinpath(ROOT, "build", "smoke")
const GEN  = joinpath(pkgdir(Emblem), "gen")
const N    = 10_000

function cells(n; seed = 7)
    r = seed
    rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
    x = zeros(NIN, n)
    for k in 1:n
        x[:, k] .= (0.5 + 20rnd(), 1200 + 600rnd(), rnd() < 0.3 ? 0.1rnd() : 0.0, 2e-4rnd() - 5e-5, 1e-3rnd(),
                    2e-3rnd(), rnd(), 1.0)
    end
    x[1, 1:3] .= -1.0                                         # invalid cells
    return x
end

function reference()
    mkpath(WORK)
    GC.@preserve GEN begin
        tag = "coarse"
        GC.@preserve tag EmblemC.emblem_init(Base.unsafe_convert(Cstring, GEN), Base.unsafe_convert(Cstring, tag),
                                             MODE, Cint(PREC)) == OK || error("init ($DEVICE, Float$PREC)")
    end
    x = cells(N); st = zeros(NSTATE, N); out = zeros(NOUT, N); status = zeros(Cint, N)
    GC.@preserve x st out status begin                        # raw pointers: the arrays must outlive the calls
        EmblemC.emblem_reset_state(Cint(N), pointer(st))
        EmblemC.emblem_solve_cells(Cint(N), pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)) == OK ||
            error("solve")
    end
    write(joinpath(WORK, "in.bin"), x); write(joinpath(WORK, "out.bin"), out)
    write(joinpath(WORK, "status.bin"), Float64.(status))
    # Capacities without a solve: the same cells' P, T, basalt fractions, FeR across [-0.3, 0.3] (three invalid items)
    xc = vcat(x[1:2, :], x[7:8, :], [-0.3 + 0.6(k - 1) / (N - 1) for k in 1:N]'); oc = zeros(EmblemC.NCOUT, N)
    GC.@preserve xc oc status begin
        EmblemC.emblem_capacity_cells(Cint(N), pointer(xc), pointer(oc), pointer(status)) == OK || error("capacities")
    end
    write(joinpath(WORK, "cap_in.bin"), xc); write(joinpath(WORK, "cap_out.bin"), oc)
    write(joinpath(WORK, "cap_status.bin"), Float64.(status))
    # IW of the solved cells: P, T and the solves' logfO2 (unsolved cells NaN: invalid items)
    xw = vcat(x[1:2, :], out[1:1, :]); ow = zeros(EmblemC.NIWOUT, N)
    GC.@preserve xw ow status begin
        EmblemC.emblem_iw_cells(Cint(N), pointer(xw), pointer(ow), pointer(status)) == OK || error("iw")
    end
    write(joinpath(WORK, "iw_in.bin"), xw); write(joinpath(WORK, "iw_out.bin"), ow)
    write(joinpath(WORK, "iw_status.bin"), Float64.(status))
    EmblemC.emblem_finalize()
end

# --- Compilers and link flags (Unix: lib/ + rpath; Windows: the DLLs in bin/, found through PATH at run time)
compiler(var, names) = something(get(ENV, var, nothing), (c for c in names if Sys.which(c) !== nothing)...,
                                 Some(nothing))
const BIN = joinpath(LIB, Sys.iswindows() ? "bin" : "lib")
const EXE = Sys.iswindows() ? ".exe" : ""
link() = Sys.iswindows() ? ["-L$BIN", "-lemblem"] :
         ["-L$BIN", "-lemblem", "-Wl,-rpath,$BIN", "-Wl,-rpath,$(joinpath(BIN, "julia"))"]

function build()
    cc, fc = compiler("CC", ("cc", "gcc", "clang")), compiler("FC", ("gfortran",))
    (cc === nothing || fc === nothing) && error("need a C compiler (CC) and gfortran (FC)")
    inc = joinpath(LIB, "include")
    run(`$(Base.shell_split(cc)) -O2 -Wall -I$inc $(joinpath(@__DIR__, "smoke.c")) $(link()) -lm -o $(joinpath(WORK, "smoke_c$EXE"))`)
    cd(WORK) do
        run(`$(Base.shell_split(fc)) -O2 -Wall -fdefault-real-8 $(joinpath(ROOT, "fortran", "emblem_api.f90"))
             $(joinpath(@__DIR__, "smoke.f90")) $(link()) -o smoke_f$EXE`)
    end
end

isdir(LIB) || error("build libemblem first (EmblemC/build/build_library.jl)")
reference(); build()
ok = true
runenv(cmd) = Sys.iswindows() ? addenv(cmd, "PATH" => BIN * ";" * get(ENV, "PATH", "")) : cmd
for exe in ("smoke_c", "smoke_f"), nt in (1, 4)
    p = run(ignorestatus(runenv(`$(joinpath(WORK, exe * EXE)) $GEN coarse $WORK $nt $MODE $PREC $RTOL`)))
    global ok &= success(p)
    println(exe, " (", DEVICE, ", Float", PREC, ", ", nt, " threads): ", success(p) ? "PASS" : "FAIL")
end
ok || exit(1)
