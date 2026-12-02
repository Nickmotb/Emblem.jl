# Precompile execution for the library build: every entry point, cold and seeded, serial and threaded
# (the build sets JULIA_NUM_THREADS=2), closed and imposed fO2 in each frame, on the :coarse tables. Fails loudly without clean execution.
# ===========================================================================================================================================
# ===========================================================================================================================================

using EmblemC, Emblem
using EmblemC: NIN, NOUT, NSTATE, NTIMING, NDEVICE, OK, FRAME_ABS, FRAME_DFMQ, FRAME_DIW, DEVICE_AUTO, DEVICE_CPU,
               DEVICE_GPU, ERR_NO_GPU

function cells(n)
    r = 1
    rnd() = (r = (1103515245r + 12345) % 2^31; r / 2^31)
    x = zeros(NIN, n)
    for k in 1:n
        x[:, k] .= (0.5 + 20rnd(), 1200 + 600rnd(), rnd() < 0.3 ? 0.1rnd() : 0.0, 2e-4rnd() - 5e-5, 1e-3rnd(),
                    2e-3rnd(), rnd(), 1.0)
    end
    x[1, n] = -1.0                                            # one invalid cell
    return x
end

check(c) = c == OK || error("libemblem precompile: entry point returned $c")

function exercise()
    gen = joinpath(pkgdir(Emblem), "gen")
    GC.@preserve gen begin
        cs(s) = Base.unsafe_convert(Cstring, s)
        tag = "coarse"
        GC.@preserve tag begin
            EmblemC.emblem_init(cs(gen), cs(tag), DEVICE_GPU, Cint(64)) == ERR_NO_GPU || error("GPU mode in a CPU build")
            check(EmblemC.emblem_init(cs(gen), cs(tag), DEVICE_AUTO, Cint(64)))
            check(EmblemC.emblem_init(cs(gen), cs(tag), DEVICE_CPU, Cint(64)))
        end
    end
    sz = zeros(Cint, 6); check(EmblemC.emblem_layout(pointer(sz)))
    EmblemC.emblem_nthreads()
    for n in (10, 200)                                        # serial, threaded
        x = cells(n); st = zeros(NSTATE, n); out = zeros(NOUT, n); status = zeros(Cint, n); fo = zeros(n)
        check(EmblemC.emblem_reset_state(Cint(n), pointer(st)))
        for sd in (Cint(0), Cint(1), Cint(1))                 # cold, seeded, seeded again
            check(EmblemC.emblem_solve_cells(Cint(n), pointer(x), pointer(st), sd, pointer(out), pointer(status)))
            x[2, :] .+= 5.0
        end
        for (frame, f) in ((FRAME_ABS, -8.0), (FRAME_DFMQ, 0.0), (FRAME_DIW, 2.0)), sd in (Cint(0), Cint(1))
            fo .= f
            check(EmblemC.emblem_solve_cells_at_fO2(Cint(n), pointer(x), pointer(fo), frame, pointer(st), sd,
                                                    pointer(out), pointer(status)))
        end
        for _ in 1:3                                          # Darcy-like single-cell sequence
            x[6, 1] += 1e-5
            check(EmblemC.emblem_solve_cell(pointer(x), pointer(st), Cint(1), pointer(out), pointer(status)))
        end
    end
    t = zeros(NTIMING); check(EmblemC.emblem_last_timing(pointer(t)))
    d = zeros(NDEVICE); check(EmblemC.emblem_device_info(pointer(d)))
    check(EmblemC.emblem_finalize())
    return nothing
end

exercise()
