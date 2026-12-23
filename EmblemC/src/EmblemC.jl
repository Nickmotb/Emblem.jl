# EmblemC: EMBLEM's C boundary, compiled into a shared library (PackageCompiler) for StagYY.
# Init once per rank (tables, one workspace per thread), then batched or single-cell solves on caller-owned arrays.
# No exception crosses the boundary: entry points return a code, cells a status.
# ======================================================================================================
module EmblemC

using Emblem
using Emblem: Point, Settings, TableSource, Workspace, PointState, Result, Fix, CPUDevice, CONVERGED, INVALID_INPUT,
              select_outputs, workspace, table_solid, checked_point, settings, logfO2_FMQ, logfO2_IW, GPA_TO_BAR,
              _solve_point, _record, _fe_curve, _water_capacity, _threaded!,
              MAX_EXOTIC

include("layout.jl")


# Types and context
# ======================================================================================================

const SETTINGS = Settings(extras = select_outputs(EXTRA_NAMES...))     # defaults; its type is every context's
const SET_T    = typeof(SETTINGS)
const RES_T    = typeof(Result{Float64}(SETTINGS))
const STATE_T  = typeof(PointState{Float64}(SETTINGS))
const NSTATE   = cld(sizeof(STATE_T), sizeof(Float64))
const NCORE    = length(CORE_NAMES)
const CHUNK    = 64                           # cells per task chunk (upper bound) and serial threshold
const OUT_US   = NCORE + findfirst(==(:solve_us), EXTRA_NAMES)   # output row of the cell's wall time

@assert isbitstype(STATE_T)
@assert fieldnames(RES_T)[3:2+NCORE] == CORE_NAMES

# --- The caller's exotic slices (emblem_exotic_setup) against the loaded set: how many it names, the caller's slot of each
#     loaded set slice (init loads only the named ones), and the row strides that follow (base rows + 2K)
struct ExoMap
    K::Int
    slot::NTuple{NEXO,Int}
    nin::Int                                  # cell input stride: NIN + 2K
    ncin::Int                                 # capacity input stride: NCIN + 2K
end

# --- The map of the caller's names on the set src; nothing if a name is not one of its slices
function _exomap(names::Vector{String}, src::TableSource)
    set = src.ts.spec.exotic
    all(in(set), names) || return nothing
    K = length(names)
    return ExoMap(K, ntuple(i -> i <= length(set) ? something(findfirst(==(set[i]), names), 0) : 0, Val(NEXO)),
                  NIN + 2K, NCIN + 2K)
end

mutable struct Context
    src::TableSource
    ex::ExoMap                                # the caller's exotic slices (strides of the input rows)
    settings::SET_T                           # SETTINGS with the caller's values (emblem_settings)
    ws::Vector{Workspace{Float64}}            # one per thread
    device::Cint
    reason::Float64
    n_star::Float64                           # calls of at least this many cells go to the GPU (auto: the A/B's call size; Inf: CPU)
    cpu_rate::Float64
    gpu_rate::Float64
    gpu_mem::Float64
    precision::Float64                        # bits of the solve (64 on the CPU)
    timing::Vector{Float64}                   # last bulk call (TIMING_NAMES)
    stats::Vector{NTuple{5,Float64}}          # per task: busy [s], seeded, cold, retries, iterations
end

const CTX   = Ref{Context}()
const READY = Ref(false)
const NEXT  = Ref(SETTINGS)                   # settings the next emblem_init takes
const NEXT_EXO = Ref(String[])                # exotic slices the next emblem_init maps (emblem_exotic_setup)
_ready() = READY[]
_null(ps::Ptr...) = any(p -> p == C_NULL, ps)

# --- GPU back end (gpu.jl): a backend extension (EmblemCCUDAExt, EmblemCMetalExt, EmblemCAMDGPUExt) sets its adapter
#     here at load; gpu_setup! replaces it with the set-up solver. Nothing in the CPU-only build
const GPU_HOOK = Ref{Any}(nothing)


# Cells
# ======================================================================================================

@inline _in(inp::Ptr{Float64}, k, j, n = NIN) = unsafe_load(inp, (k - 1) * n + j)
@inline _statep(state::Ptr{Float64}, k) = Ptr{STATE_T}(state + (k - 1) * NSTATE * sizeof(Float64))

# --- Exotic fractions of item k (stride n) in the set's slice order: the caller's row base + its slot, 0 for set slices
#     it does not name (−0.0 read as 0.0)
@inline _exo_rows(inp::Ptr{Float64}, k, n, base, ex::ExoMap) =
    ntuple(i -> (j = ex.slot[i]; j > 0 ? unsafe_load(inp, (k - 1) * n + base + j) + 0.0 : 0.0), Val(NEXO))

# --- Whether a slice named for the set `tag` in dir is not among the set's slices
function _exo_missing(dir, tag, names)
    h = joinpath(dir, tag)
    isfile(joinpath(h, "set.toml")) || return false
    have = try Emblem._read_header(h)[1].exotic catch; return false end
    return any(n -> !(n in have), names)
end

# --- Exotic fractions of a phase: finite, ≥ 0, Σ ≤ 1
@inline _exo_ok(y) = all(map(v -> isfinite(v) & (v >= 0), y)) & (sum(y) <= 1 + 1e-12)

# --- Cell k as a Point (line basalt fractions, then the caller's exotic fractions -> compositions in the table set);
#     false if rejected
@inline function _point(inp::Ptr{Float64}, k, src::TableSource, ex::ExoMap)
    n  = ex.nin
    P, T, phi, Oex, C, H, xs, xm, Td = ntuple(j -> _in(inp, k, j, n), Val(NIN))
    ys = _exo_rows(inp, k, n, NIN, ex); ym = _exo_rows(inp, k, n, NIN + ex.K, ex)
    okx = isfinite(xs) & isfinite(xm) & (0 <= xs <= 1) & (0 <= xm <= 1) & _exo_ok(ys) & _exo_ok(ym)
    cs = settings(src)
    ok, p = checked_point(P, T, phi, Oex, C, H, okx ? table_solid(xs, ys, src) : table_solid(0.0, cs),
                          okx ? table_solid(xm, ym, src) : table_solid(1.0, cs), Td > 0 ? Td : NaN)     # none given: the default
    return ok & okx, p
end

@inline function _write!(out::Ptr{Float64}, k, r::RES_T, oex::Float64)
    b = (k - 1) * NOUT
    for (j, v) in enumerate(ntuple(i -> getfield(r, i + 2), Val(NCORE)))
        unsafe_store!(out, v, b + j)
    end
    for (j, v) in enumerate(r.extras)
        unsafe_store!(out, v, b + NCORE + j)
    end
    unsafe_store!(out, oex, b + NOUT)
    return nothing
end

@inline function _nan!(out::Ptr{Float64}, k)
    b = (k - 1) * NOUT
    for j in 1:NOUT
        unsafe_store!(out, NaN, b + j)
    end
    return nothing
end

# --- EMBLEM's FMQ at the cell: the table QFM of its solid, SLB Gibbs where missing (as outputs' FMQ)
@inline function _fmq(ws::Workspace, p::Point, src::TableSource)
    q = _fe_curve(ws, _record(ws, p, src).scan).qfm
    return isfinite(q) ? q : logfO2_FMQ(p.P * GPA_TO_BAR, p.T)
end

# --- Closed solve of cell k, seeded from its state when that converged (one cold retry if the seeded solve fails).
#     Returns (seeded, cold, retry, iterations)
@inline function _closed!(ws, src, ex::ExoMap, s::SET_T, inp, state, seeded::Bool, out, status, k)
    t0 = time_ns()
    ok, p = _point(inp, k, src, ex)
    if !ok
        _nan!(out, k); unsafe_store!(status, Cint(INVALID_INPUT), k)
        return (0, 0, 0, 0)
    end
    sp   = _statep(state, k)
    prev = unsafe_load(sp)
    warm = seeded && prev.result.status == CONVERGED
    sol  = warm ? _solve_point(ws, p, src, s, CPUDevice(), prev) : _solve_point(ws, p, src, s, CPUDevice())
    retry = warm && sol.result.status != CONVERGED
    retry && (sol = _solve_point(ws, p, src, s, CPUDevice()))
    unsafe_store!(sp, PointState(sol))
    _write!(out, k, sol.result, p.Oex)
    unsafe_store!(out, (time_ns() - t0) / 1e3, (k - 1) * NOUT + OUT_US)   # whole cell, cold retry included
    unsafe_store!(status, Cint(sol.result.status), k)
    return (Int(warm), Int(!warm || retry), Int(retry), Int(sol.result.iters))
end

# --- Imposed-fO2 solve of cell k (frame: absolute, ΔFMQ, ΔIW); the implied Oex goes to the last output
@inline function _at_fO2!(ws, src, ex::ExoMap, s::SET_T, inp, f::Ptr{Float64}, frame::Cint, state, seeded::Bool, out,
                          status, k)
    t0 = time_ns()
    ok, p = _point(inp, k, src, ex)
    fk = unsafe_load(f, k)
    if !ok || !isfinite(fk)
        _nan!(out, k); unsafe_store!(status, Cint(INVALID_INPUT), k)
        return (0, 0, 0, 0)
    end
    lf = frame == FRAME_ABS ? fk : frame == FRAME_DFMQ ? fk + _fmq(ws, p, src) : fk + logfO2_IW(p.P * GPA_TO_BAR, p.T)
    fix  = Fix(fO2 = lf)
    sp   = _statep(state, k)
    prev = unsafe_load(sp)
    warm = seeded && prev.result.status == CONVERGED
    sol  = warm ? _solve_point(ws, p, src, s, CPUDevice(), prev; fix) : _solve_point(ws, p, src, s, CPUDevice(); fix)
    unsafe_store!(sp, PointState(sol))
    _write!(out, k, sol.result, sol.result.status == CONVERGED ? sol.point.Oex : NaN)
    unsafe_store!(out, (time_ns() - t0) / 1e3, (k - 1) * NOUT + OUT_US)
    unsafe_store!(status, Cint(sol.result.status), k)
    return (Int(warm), Int(!warm), 0, Int(sol.result.iters))
end


# Iron-wüstite buffer (no solve)
# ======================================================================================================

@inline function _iw_store!(out::Ptr{Float64}, status::Ptr{Cint}, k, a, b, st::Cint)
    unsafe_store!(out, a, (k - 1) * NIWOUT + 1); unsafe_store!(out, b, (k - 1) * NIWOUT + 2)
    unsafe_store!(status, st, k)
    return nothing
end

# --- Item k of an IW call (see emblem_iw_cells)
@inline function _iw!(inp::Ptr{Float64}, out::Ptr{Float64}, status::Ptr{Cint}, k)
    try
        P, T, f = ntuple(j -> unsafe_load(inp, (k - 1) * NIWIN + j), Val(NIWIN))
        if isfinite(P) & isfinite(T) & isfinite(f) & (P >= 0) & (T > 0)
            r = delta_IW(P, T, f)
            isfinite(r.IW) ? _iw_store!(out, status, k, r.IW, r.dIW, Cint(CONVERGED)) :
                             _iw_store!(out, status, k, NaN, NaN, CELL_ERROR)
        else
            _iw_store!(out, status, k, NaN, NaN, Cint(INVALID_INPUT))
        end
    catch
        _iw_store!(out, status, k, NaN, NaN, CELL_ERROR)
    end
    return nothing
end


# Capacities (no solve)
# ======================================================================================================

@inline _cin(inp::Ptr{Float64}, k, j, n = NCIN) = unsafe_load(inp, (k - 1) * n + j)

@inline function _cap_store!(out::Ptr{Float64}, status::Ptr{Cint}, k, a, b, st::Cint)
    unsafe_store!(out, a, (k - 1) * NCOUT + 1); unsafe_store!(out, b, (k - 1) * NCOUT + 2)
    unsafe_store!(status, st, k)
    return nothing
end

# --- Item k of a capacity call: caps at a_H2O = 1 into out(NCOUT, k), status CONVERGED; NaN rows with
#     INVALID_INPUT (P, T, basalt fractions or FeR out of range) or CELL_ERROR (a throw)
@inline function _capacity!(ws, src, ex::ExoMap, inp::Ptr{Float64}, out::Ptr{Float64}, status::Ptr{Cint}, k)
    try
        n = ex.ncin
        P, T, xs, xm, R = ntuple(j -> _cin(inp, k, j, n), Val(NCIN))
        ys = _exo_rows(inp, k, n, NCIN, ex); ym = _exo_rows(inp, k, n, NCIN + ex.K, ex)
        cs  = settings(src)
        okx = isfinite(xs) & isfinite(xm) & (0 <= xs <= 1) & (0 <= xm <= 1) & isfinite(R) & (-2 <= R <= 1) &
              _exo_ok(ys) & _exo_ok(ym)
        ok, p = checked_point(P, T, 0.0, 0.0, 0.0, 0.0, okx ? table_solid(xs, ys, src) : table_solid(0.0, cs),
                              okx ? table_solid(xm, ym, src) : table_solid(1.0, cs))
        if ok & okx
            c = _water_capacity(ws, p, R, src)
            _cap_store!(out, status, k, c.solid, c.melt, Cint(CONVERGED))
        else
            _cap_store!(out, status, k, NaN, NaN, Cint(INVALID_INPUT))
        end
    catch
        _cap_store!(out, status, k, NaN, NaN, CELL_ERROR)
    end
    return nothing
end


# Thread pool
# ======================================================================================================

# --- Cells lo..hi of the batch on workspace i, each guarded (a throw marks the cell, the batch goes on)
function _run!(cell::C, ctx::Context, i::Int, next::Threads.Atomic{Int}, n::Int, ch::Int,
               out::Ptr{Float64}, status::Ptr{Cint}) where {C}
    ws = ctx.ws[i]
    t0 = time_ns(); ns = nc = nr = it = 0
    while true
        lo = Threads.atomic_add!(next, ch)
        lo > n && break
        for k in lo:min(lo + ch - 1, n)
            try
                a, b, c, d = cell(ws, k)
                ns += a; nc += b; nr += c; it += d
            catch
                _nan!(out, k); unsafe_store!(status, CELL_ERROR, k)
            end
        end
    end
    ctx.stats[i] = ((time_ns() - t0) / 1e9, ns, nc, nr, it)
    return nothing
end

function _bulk!(cell::C, ctx::Context, n::Int, out::Ptr{Float64}, status::Ptr{Cint}) where {C}
    t0 = time_ns()
    nt = n <= CHUNK ? 1 : min(length(ctx.ws), cld(n, CHUNK))
    ch = 1                                    # one cell at a time: slow neighbours do not queue on one task
    next = Threads.Atomic{Int}(1)
    if nt == 1
        _run!(cell, ctx, 1, next, n, n, out, status)
    else
        tasks = Vector{Task}(undef, nt)
        for i in 1:nt
            tasks[i] = Threads.@spawn _run!(cell, ctx, i, next, n, ch, out, status)
        end
        foreach(wait, tasks)
    end
    busy = (s[1] for s in view(ctx.stats, 1:nt))
    tot  = reduce((a, b) -> a .+ b, view(ctx.stats, 1:nt))
    ctx.timing .= ((time_ns() - t0) / 1e9, maximum(busy), minimum(busy), tot[2], tot[3], tot[4],
                   tot[2] + tot[3] > 0 ? tot[5] / (tot[2] + tot[3]) : 0.0, Float64(DEVICE_CPU), 0.0)
    return nothing
end


# Entry points (C ABI)
# ======================================================================================================

# --- Tables `tag` from `dir`, one workspace per Julia thread, the device (§ device_mode); OK or an error code
Base.@ccallable function emblem_init(dir::Cstring, tag::Cstring, device_mode::Cint, precision::Cint)::Cint
    try
        (dir == C_NULL || tag == C_NULL) && return ERR_ARGUMENT
        device_mode in (DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU) || return ERR_ARGUMENT
        d, t, names = unsafe_string(dir), unsafe_string(tag), NEXT_EXO[]
        src = try
            TableSource(t; dir = d, exotic = names)                 # only the slices named (none: the line alone)
        catch
            return _exo_missing(d, t, names) ? ERR_EXOTIC : ERR_INIT
        end
        ex  = _exomap(names, src)
        ex === nothing && return ERR_EXOTIC
        nt  = Threads.nthreads()
        ctx = Context(src, ex, NEXT[], [workspace(src) for _ in 1:nt], DEVICE_CPU, REASON_REQUESTED, Inf, NaN, NaN, NaN,
                      64.0, zeros(NTIMING), fill((0.0, 0.0, 0.0, 0.0, 0.0), nt))
        if device_mode != DEVICE_CPU
            if GPU_HOOK[] === nothing
                device_mode == DEVICE_GPU && return ERR_NO_GPU
                ctx.reason = REASON_NO_GPU_LIB
            else
                code = gpu_setup!(GPU_HOOK[], ctx, device_mode, precision)
                code == OK || return code
            end
        end
        CTX[] = ctx; READY[] = true
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Settings for the next emblem_init: values(NSET) in SETTING_NAMES order, NaN = EMBLEM's default (all NaN: back
#     to the defaults). Before emblem_init only (the GPU branch builds its batches from them there)
Base.@ccallable function emblem_settings(values::Ptr{Float64})::Cint
    (values == C_NULL || _ready()) && return ERR_ARGUMENT
    try
        v = ntuple(j -> unsafe_load(values, j), Val(NSET))
        Pmax, sil, slo = ntuple(j -> isnan(v[j]) ? Float64(getfield(SETTINGS, SETTING_NAMES[j])) : v[j], Val(NSET))
        (isfinite(Pmax) && Pmax > 0 && sil in (0.0, 1.0) && slo in (0.0, 1.0)) || return ERR_ARGUMENT
        NEXT[] = Settings(; extras = SETTINGS.extras, fluid_Pmax = Pmax, silicate = sil == 1, slopes = slo == 1)
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Layout sizes: [NIN + 2K, NOUT, NSTATE, NEXTRA, NTIMING, NDEVICE, NSET], K the exotic slices named (of the context,
#     or set up for the next emblem_init)
_nexo() = _ready() ? CTX[].ex.K : length(NEXT_EXO[])

Base.@ccallable function emblem_layout(sizes::Ptr{Cint})::Cint
    sizes == C_NULL && return ERR_ARGUMENT
    for (j, v) in enumerate((NIN + 2_nexo(), NOUT, NSTATE, NEXTRA, NTIMING, NDEVICE, NSET))
        unsafe_store!(sizes, Cint(v), j)
    end
    return OK
end

Base.@ccallable function emblem_nthreads()::Cint
    return _ready() ? Cint(length(CTX[].ws)) : Cint(Threads.nthreads())
end

# --- Blank states (NOT_SOLVED: the next solve of the cell is cold)
Base.@ccallable function emblem_reset_state(n::Cint, state::Ptr{Float64})::Cint
    (n < 0 || (n > 0 && state == C_NULL)) && return ERR_ARGUMENT
    blank = PointState{Float64}(SETTINGS)
    for k in 1:n
        unsafe_store!(_statep(state, k), blank)
    end
    return OK
end

# --- Closed solve of n cells: in(NIN, n), state(NSTATE, n) read and written, out(NOUT, n), status(n)
Base.@ccallable function emblem_solve_cells(n::Cint, inp::Ptr{Float64}, state::Ptr{Float64}, seeded::Cint,
                                            out::Ptr{Float64}, status::Ptr{Cint})::Cint
    _ready() || return ERR_NOT_READY
    n < 0 && return ERR_ARGUMENT
    n == 0 && return OK
    _null(inp, state, out, status) && return ERR_ARGUMENT
    try
        ctx = CTX[]; src = ctx.src; s = ctx.settings; sd = seeded != 0
        ex = ctx.ex
        cell = (ws, k) -> _closed!(ws, src, ex, s, inp, state, sd, out, status, k)
        if ctx.device != DEVICE_CPU && n >= ctx.n_star
            return gpu_solve!(GPU_HOOK[], ctx, Int(n), inp, state, sd, out, status)
        end
        _bulk!(cell, ctx, Int(n), out, status)
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Capacities of n items, no solve: in(NCIN, n), out(NCOUT, n) [wt%], status(n) (see _capacity!). Threaded over
#     the workspaces above CHUNK items; always CPU; the solve timing (emblem_last_timing) is left as it was
Base.@ccallable function emblem_capacity_cells(n::Cint, inp::Ptr{Float64}, out::Ptr{Float64}, status::Ptr{Cint})::Cint
    _ready() || return ERR_NOT_READY
    n < 0 && return ERR_ARGUMENT
    n == 0 && return OK
    _null(inp, out, status) && return ERR_ARGUMENT
    try
        ctx = CTX[]; src = ctx.src; ex = ctx.ex
        if n <= CHUNK || length(ctx.ws) == 1
            ws = ctx.ws[1]
            for k in 1:Int(n)
                _capacity!(ws, src, ex, inp, out, status, k)
            end
        else
            _threaded!((ws, k) -> _capacity!(ws, src, ex, inp, out, status, k), Int(n), ctx.ws)
        end
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Exotic slices the caller uses, for the next emblem_init (before it, as emblem_settings): k names (0..NEXO) in
#     names(k * EXO_NLEN), EXO_NLEN characters each, blank- or NUL-padded, in the order of the caller's exotic rows.
#     emblem_init maps them on the loaded set's slices (ERR_EXOTIC if one is not there). k = 0: none (the default)
Base.@ccallable function emblem_exotic_setup(k::Cint, names::Ptr{UInt8})::Cint
    (_ready() || !(0 <= k <= NEXO) || (k > 0 && names == C_NULL)) && return ERR_ARGUMENT
    try
        v = String[]
        for j in 1:Int(k)
            b = UInt8[unsafe_load(names, (j - 1) * EXO_NLEN + c) for c in 1:EXO_NLEN]
            push!(v, strip(String(map(c -> c == 0x00 ? UInt8(' ') : c, b))))
        end
        (all(!isempty, v) && allunique(v)) || return ERR_ARGUMENT
        NEXT_EXO[] = v
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Compositions of the caller's exotic slices (after emblem_init): w[NOX*k], column j the slice named j-th in
#     emblem_exotic_setup, normalised mass fractions (SiO2 MgO FeO CaO Al2O3 Na2O Cr2O3, FeO total); k = the names' count
Base.@ccallable function emblem_exotic_oxides(k::Cint, w::Ptr{Float64})::Cint
    _ready() || return ERR_NOT_READY
    ex = CTX[].ex
    (k == ex.K && (k == 0 || w != C_NULL)) || return ERR_ARGUMENT
    try
        ts = CTX[].src.ts
        for i in eachindex(ts.exotic)
            j = ex.slot[i]
            j > 0 || continue
            c = Emblem._slice_comp(ts.exotic[i])
            c = c / sum(c)
            for o in 1:NOX
                unsafe_store!(w, c[o], (j - 1) * NOX + o)
            end
        end
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Capacity layout sizes: [NCIN + 2K, NCOUT]
Base.@ccallable function emblem_cap_layout(sizes::Ptr{Cint})::Cint
    sizes == C_NULL && return ERR_ARGUMENT
    unsafe_store!(sizes, Cint(NCIN + 2_nexo()), 1); unsafe_store!(sizes, Cint(NCOUT), 2)
    return OK
end

# --- Iron-wüstite buffer of n solved cells: in(NIWIN, n) = P [GPa], T [K], log10 fO2; out(NIWOUT, n) = IW, ΔIW (log10
#     units); status(n): CONVERGED, INVALID_INPUT (P < 0, T ≤ 0 or non-finite: NaN rows) or CELL_ERROR (no stable SLB
#     volume, or a throw: NaN rows). No tables needed: works before emblem_init (serially); threaded above CHUNK items
Base.@ccallable function emblem_iw_cells(n::Cint, inp::Ptr{Float64}, out::Ptr{Float64}, status::Ptr{Cint})::Cint
    n < 0 && return ERR_ARGUMENT
    n == 0 && return OK
    _null(inp, out, status) && return ERR_ARGUMENT
    try
        if !_ready() || n <= CHUNK || length(CTX[].ws) == 1
            for k in 1:Int(n)
                _iw!(inp, out, status, k)
            end
        else
            _threaded!((_, k) -> _iw!(inp, out, status, k), Int(n), CTX[].ws)
        end
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- IW layout sizes: [NIWIN, NIWOUT]
Base.@ccallable function emblem_iw_layout(sizes::Ptr{Cint})::Cint
    sizes == C_NULL && return ERR_ARGUMENT
    unsafe_store!(sizes, Cint(NIWIN), 1); unsafe_store!(sizes, Cint(NIWOUT), 2)
    return OK
end

# --- One cell, serial, on the first workspace (the Darcy sweep's per-parcel call; always CPU)
Base.@ccallable function emblem_solve_cell(inp::Ptr{Float64}, state::Ptr{Float64}, seeded::Cint, out::Ptr{Float64},
                                           status::Ptr{Cint})::Cint
    _ready() || return ERR_NOT_READY
    _null(inp, state, out, status) && return ERR_ARGUMENT
    try
        ctx = CTX[]
        try
            _closed!(ctx.ws[1], ctx.src, ctx.ex, ctx.settings, inp, state, seeded != 0, out, status, 1)
        catch
            _nan!(out, 1); unsafe_store!(status, CELL_ERROR, 1)
        end
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Imposed-fO2 solve of n cells: fO2(n) in `frame` (FRAME_ABS, FRAME_DFMQ, FRAME_DIW); implied Oex in the last output
Base.@ccallable function emblem_solve_cells_at_fO2(n::Cint, inp::Ptr{Float64}, fO2::Ptr{Float64}, frame::Cint,
                                                   state::Ptr{Float64}, seeded::Cint, out::Ptr{Float64},
                                                   status::Ptr{Cint})::Cint
    _ready() || return ERR_NOT_READY
    (n < 0 || !(frame in (FRAME_ABS, FRAME_DFMQ, FRAME_DIW))) && return ERR_ARGUMENT
    n == 0 && return OK
    _null(inp, fO2, state, out, status) && return ERR_ARGUMENT
    try
        ctx = CTX[]; src = ctx.src; s = ctx.settings; sd = seeded != 0
        ex = ctx.ex
        cell = (ws, k) -> _at_fO2!(ws, src, ex, s, inp, fO2, frame, state, sd, out, status, k)
        _bulk!(cell, ctx, Int(n), out, status)
        return OK
    catch
        return ERR_INTERNAL
    end
end

# --- Last bulk call: TIMING_NAMES
Base.@ccallable function emblem_last_timing(t::Ptr{Float64})::Cint
    _ready() || return ERR_NOT_READY
    t == C_NULL && return ERR_ARGUMENT
    for (j, v) in enumerate(CTX[].timing)
        unsafe_store!(t, v, j)
    end
    return OK
end

# --- Device choice: DEVICE_NAMES
Base.@ccallable function emblem_device_info(info::Ptr{Float64})::Cint
    _ready() || return ERR_NOT_READY
    info == C_NULL && return ERR_ARGUMENT
    c = CTX[]
    for (j, v) in enumerate((Float64(c.device), c.reason, Float64(length(c.ws)), c.gpu_mem, c.n_star, c.cpu_rate,
                             c.gpu_rate, c.precision))
        unsafe_store!(info, v, j)
    end
    return OK
end

Base.@ccallable function emblem_finalize()::Cint
    READY[] = false
    isassigned(CTX) && empty!(CTX[].ws)                    # workspaces released; tables stay mapped until exit
    return OK
end

# --- GPU interface: gpu_setup!(hook, ctx, device_mode, precision) and gpu_solve!(hook, ctx, n, in, state, seeded, out,
#     status), methods in gpu.jl on the hook's type
function gpu_setup! end
function gpu_solve! end

include("gpu.jl")

end # module
