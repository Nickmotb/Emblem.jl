# StagYY's EMBLEM dumps (emblem_dump_every) re-solved here: each cell from its dumped state, through the EmblemC entry
# point and through Emblem._solve_point. Pass: rows and statuses identical (solve_us aside: wall time). Not in runtests.
# usage: julia --project=EmblemC EmblemC/test/check_stagyy_dump.jl <dump.bin>... [--tables=<dir>] [--tag=default]
using EmblemC, Emblem, Printf
using EmblemC: NIN, NOUT, NSTATE, OK, SETTINGS, STATE_T, CORE_NAMES, OUT_US
using Emblem: _solve_point, CPUDevice, CONVERGED, table_solid, workspace

opt(k, d) = (a = findfirst(s -> startswith(s, "--$k="), ARGS); a === nothing ? d : split(ARGS[a], '=')[2])
const TABLES = opt("tables", joinpath(pkgdir(Emblem), "gen"))
const TAG    = opt("tag", "default")
const FILES  = filter(s -> !startswith(s, "--"), ARGS)

# --- One dump: n, NIN, NOUT, NSTATE (Int32); cells (4, n) Int32; in, state before; out; status
function read_dump(f)
    open(f) do io
        n, nin, nout, nst = (read(io, Int32) for _ in 1:4)
        (nin, nout, nst) == (NIN, NOUT, NSTATE) || error("$f: layout $nin/$nout/$nst, this EmblemC $NIN/$NOUT/$NSTATE")
        rd(T, dims...) = (a = Array{T}(undef, dims...); read!(io, a); a)
        cells = rd(Int32, 4, n); x = rd(Float64, NIN, n); st = rd(Float64, NSTATE, n)
        out = rd(Float64, NOUT, n); status = rd(Int32, n)
        eof(io) || error("$f: trailing bytes")
        (; n = Int(n), cells, x, st, out, status)
    end
end

point(x, k) = Emblem.Point(P = x[1, k], T = x[2, k], phi = x[3, k], Oex = x[4, k], C = x[5, k], H = x[6, k],
                           solid = table_solid(x[7, k]), melt = table_solid(x[8, k]))

GC.@preserve TABLES TAG begin
    EmblemC.emblem_init(Base.unsafe_convert(Cstring, TABLES), Base.unsafe_convert(Cstring, TAG), Cint(1), Cint(64)) == OK ||
        error("emblem_init on $TABLES ($TAG)")
end
src = EmblemC.CTX[].src; ws = workspace(src)
rows = [j for j in 1:NOUT if j != OUT_US]
bad = 0
for f in FILES
    d = read_dump(f)
    st = copy(d.st); out = zeros(NOUT, d.n); status = zeros(Cint, d.n)
    GC.@preserve st out status d EmblemC.emblem_solve_cells(Cint(d.n), pointer(d.x), pointer(st), Cint(1),
                                                             pointer(out), pointer(status)) == OK || error("solve")
    # Entry point: every row and status
    nrow = count(k -> !isequal(out[rows, k], d.out[rows, k]), 1:d.n)
    nst  = count(k -> status[k] != d.status[k], 1:d.n)
    # EMBLEM itself: the seeded (converged state) or cold point solve, core rows
    ncore = 0
    for k in 1:d.n
        d.status[k] == Int32(Emblem.INVALID_INPUT) && continue   # no Point for it (entry point compared above)
        prev = GC.@preserve d unsafe_load(Ptr{STATE_T}(pointer(d.st, (k - 1) * NSTATE + 1)))
        sol  = prev.result.status == CONVERGED ? _solve_point(ws, point(d.x, k), src, SETTINGS, CPUDevice(), prev) :
                                                 _solve_point(ws, point(d.x, k), src, SETTINGS, CPUDevice())
        # a failed seeded solve is retried cold by the library
        sol.result.status != CONVERGED && prev.result.status == CONVERGED &&
            (sol = _solve_point(ws, point(d.x, k), src, SETTINGS, CPUDevice()))
        r = sol.result
        ncore += !isequal([getfield(r, i) for i in 3:2+length(CORE_NAMES)], d.out[1:length(CORE_NAMES), k])
    end
    dmax = maximum(k -> maximum(abs.(out[rows, k] .- d.out[rows, k]) ./ (abs.(d.out[rows, k]) .+ 1e-300),
                                init = 0.0), 1:d.n; init = 0.0)
    @printf("%s: %d cells (%d converged)  entry rows differing %d  statuses %d  _solve_point core rows %d  max rel %.1e\n",
            basename(f), d.n, count(==(Int32(1)), d.status), nrow, nst, ncore, isnan(dmax) ? 0.0 : dmax)
    global bad += nrow + nst + ncore
end
EmblemC.emblem_finalize()
println(bad == 0 ? "PASS: StagYY's library results are EMBLEM's" : "FAIL: $bad differences")
bad == 0 || exit(1)
