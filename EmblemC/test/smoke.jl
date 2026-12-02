# Library smoke test: Julia reference (10^4 cells, :coarse), then the C and Fortran callers against the built libemblem
# with 1 and 4 threads. Run after build_library.jl:  julia --project=EmblemC EmblemC/test/smoke.jl
using EmblemC, Emblem
using EmblemC: NIN, NOUT, NSTATE, OK

const ROOT = dirname(@__DIR__)
const LIB  = joinpath(ROOT, "build", "libemblem")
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
                                             EmblemC.DEVICE_CPU, Cint(64)) == OK || error("init")
    end
    x = cells(N); st = zeros(NSTATE, N); out = zeros(NOUT, N); status = zeros(Cint, N)
    EmblemC.emblem_reset_state(Cint(N), pointer(st))
    EmblemC.emblem_solve_cells(Cint(N), pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)) == OK ||
        error("solve")
    write(joinpath(WORK, "in.bin"), x); write(joinpath(WORK, "out.bin"), out)
    write(joinpath(WORK, "status.bin"), Float64.(status))
    EmblemC.emblem_finalize()
end

function build()
    inc, lib = joinpath(LIB, "include"), joinpath(LIB, "lib")
    link = ["-L$lib", "-lemblem", "-Wl,-rpath,$lib", "-Wl,-rpath,$(joinpath(lib, "julia"))"]
    run(`cc -O2 -Wall -I$inc $(joinpath(@__DIR__, "smoke.c")) $link -lm -o $(joinpath(WORK, "smoke_c"))`)
    cd(WORK) do
        run(`gfortran -O2 -Wall -fdefault-real-8 $(joinpath(ROOT, "fortran", "emblem_api.f90"))
             $(joinpath(@__DIR__, "smoke.f90")) $link -o smoke_f`)
    end
end

isdir(LIB) || error("build libemblem first (EmblemC/build/build_library.jl)")
reference(); build()
ok = true
for exe in ("smoke_c", "smoke_f"), nt in (1, 4)
    p = run(ignorestatus(`$(joinpath(WORK, exe)) $GEN coarse $WORK $nt`))
    global ok &= success(p)
    println(exe, " (", nt, " threads): ", success(p) ? "PASS" : "FAIL")
end
ok || exit(1)
