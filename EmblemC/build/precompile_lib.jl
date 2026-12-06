# Precompile execution for the library build: every entry point, cold and seeded, serial and threaded
# (the build sets JULIA_NUM_THREADS=2), closed and imposed fO2 in each frame, on the :coarse tables; in a GPU flavour also
# on the device (Float64 and Float32, GPU and auto mode, the A/B). Fails loudly without clean execution.
# ===========================================================================================================================================
# ===========================================================================================================================================

using EmblemC, Emblem
using EmblemC: NIN, NOUT, NSTATE, NTIMING, NDEVICE, OK, FRAME_ABS, FRAME_DFMQ, FRAME_DIW, DEVICE_AUTO, DEVICE_CPU,
               DEVICE_GPU, ERR_NO_GPU

# --- GPU flavour (build_library.jl --gpu=...): its backend loaded, so EmblemC<Backend>Ext sets the adapter
const GPU_PKG = Dict("cuda" => :CUDA, "metal" => :Metal, "amdgpu" => :AMDGPU)
const FLAVOUR = get(ENV, "EMBLEM_BUILD_GPU", "none")
FLAVOUR == "none" || @eval using $(GPU_PKG[FLAVOUR])

function cells(n)
    r = 1
    rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
    x = zeros(NIN, n)
    for k in 1:n
        x[1:8, k] .= (0.5 + 20rnd(), 1200 + 600rnd(), rnd() < 0.3 ? 0.1rnd() : 0.0, 2e-4rnd() - 5e-5, 1e-3rnd(),
                    2e-3rnd(), rnd(), 1.0)
    end
    x[1, n] = -1.0                                            # one invalid cell
    return x
end

check(c) = c == OK || error("libemblem precompile: entry point returned $c")

const GEN = joinpath(pkgdir(Emblem), "gen")
init(mode, prec) = GC.@preserve GEN EmblemC.emblem_init(Base.unsafe_convert(Cstring, GEN),
                                                        Base.unsafe_convert(Cstring, "coarse"), Cint(mode), Cint(prec))

# --- Every entry point on the device init chose; on a GPU, also calls of PROBE_MIN+ cells (the A/B: CPU, then GPU)
function calls(sizes)
    sz = zeros(Cint, 7); GC.@preserve sz check(EmblemC.emblem_layout(pointer(sz)))
    EmblemC.emblem_nthreads()
    for n in sizes
        x = cells(n); st = zeros(NSTATE, n); out = zeros(NOUT, n); status = zeros(Cint, n); fo = zeros(n)
        GC.@preserve x st out status fo begin                 # raw pointers: the arrays must outlive the calls
            check(EmblemC.emblem_reset_state(Cint(n), pointer(st)))
            for sd in (Cint(0), Cint(1), Cint(1))             # cold, seeded, seeded again
                check(EmblemC.emblem_solve_cells(Cint(n), pointer(x), pointer(st), sd, pointer(out), pointer(status)))
                x[2, :] .+= 5.0
            end
            for (frame, f) in ((FRAME_ABS, -8.0), (FRAME_DFMQ, 0.0), (FRAME_DIW, 2.0)), sd in (Cint(0), Cint(1))
                fo .= f
                check(EmblemC.emblem_solve_cells_at_fO2(Cint(n), pointer(x), pointer(fo), frame, pointer(st), sd,
                                                        pointer(out), pointer(status)))
            end
            for _ in 1:3                                      # Darcy-like single-cell sequence
                x[6, 1] += 1e-5
                check(EmblemC.emblem_solve_cell(pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)))
            end
        end
        xc = vcat(x[1:2, :], x[7:8, :], zeros(1, n)); oc = zeros(EmblemC.NCOUT, n)   # capacities (one invalid item)
        GC.@preserve xc oc status check(EmblemC.emblem_capacity_cells(Cint(n), pointer(xc), pointer(oc), pointer(status)))
        xw = vcat(x[1:2, :], fill(-8.0, 1, n)); ow = zeros(EmblemC.NIWOUT, n)            # IW of solved cells (one invalid)
        GC.@preserve xw ow status check(EmblemC.emblem_iw_cells(Cint(n), pointer(xw), pointer(ow), pointer(status)))
    end
    sc = zeros(Cint, 2); GC.@preserve sc check(EmblemC.emblem_cap_layout(pointer(sc)))
    GC.@preserve sc check(EmblemC.emblem_iw_layout(pointer(sc)))
    t = zeros(NTIMING); GC.@preserve t check(EmblemC.emblem_last_timing(pointer(t)))
    d = zeros(NDEVICE); GC.@preserve d check(EmblemC.emblem_device_info(pointer(d)))
    check(EmblemC.emblem_finalize())
    return nothing
end

function exercise()
    s = fill(NaN, EmblemC.NSET)                              # settings: defaults (before any init)
    GC.@preserve s check(EmblemC.emblem_settings(pointer(s)))
    if FLAVOUR == "none"
        init(DEVICE_GPU, 64) == ERR_NO_GPU || error("GPU mode in a CPU build")
    else
        EmblemC.GPU_HOOK[] isa EmblemC.GPUAdapter || error("$FLAVOUR flavour: no GPU adapter (extension not loaded)")
        probe = (10, 200, 2EmblemC.PROBE_MIN)
        if init(DEVICE_GPU, 64) == OK                         # GPU branch, both precisions (Float32 only: 32 twice)
            calls(probe)
            check(init(DEVICE_GPU, 32)); calls(probe)
            check(init(DEVICE_AUTO, 64)); calls(probe)
        else
            @warn "libemblem precompile: $FLAVOUR flavour built without a usable device: GPU code compiles at run time"
            init(DEVICE_GPU, 64) == ERR_NO_GPU || error("GPU mode without a device must give ERR_NO_GPU")
        end
    end
    nm = rpad("nosuch", EmblemC.EXO_NLEN)                    # exotic names: one the set lacks, then none again
    GC.@preserve nm check(EmblemC.emblem_exotic_setup(Cint(1), pointer(nm)))
    init(DEVICE_CPU, 64) == EmblemC.ERR_EXOTIC || error("an exotic name the set lacks was accepted")
    check(EmblemC.emblem_exotic_setup(Cint(0), Ptr{UInt8}(C_NULL)))
    check(init(DEVICE_AUTO, 64))
    check(EmblemC.emblem_exotic_oxides(Cint(0), Ptr{Float64}(C_NULL)))
    check(init(DEVICE_CPU, 64)); calls((10, 200))           # serial, threaded
    return nothing
end

exercise()
