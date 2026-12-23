# GPU branch of emblem_solve_cells, backend-generic: the cells go through EMBLEM's GPU bulk path and leave with the 
# CPU path's rows, statuses and states, so the caller cannot tell which device ran. A backend extension 
# (ext/EmblemC<Backend>Ext.jl) supplies a GPUAdapter and sets it in GPU_HOOK at load; gpu_setup! replaces it with the set-up GPUSolver.
# ======================================================================================================

using Emblem: GPUDevice, GPUBatch, NOT_SOLVED, _gpu_bulk!, _BulkErrors, _threaded!, _unsolved, _T_floor, _to, _fix_type

@assert sizeof(STATE_T) == NSTATE * sizeof(Float64)   # states are wrapped in place (no padding)

const BLANK     = PointState{Float64}(SETTINGS)       # unsolved state: the next solve of the cell is cold
const BATCH     = 2^16                                # cells per device batch (fewer if the device memory is short)
const BATCH_MIN = 1024                                # below this the device is not worth it
const IUS       = findfirst(==(:solve_us), EXTRA_NAMES)
const OUT_DFMQ  = NCORE + findfirst(==(:dFMQ), EXTRA_NAMES)


# Adapter (one per backend)
# ======================================================================================================

abstract type GPUAdapter end

# --- Interface, methods in each backend extension:
#     gpu_backend(a): the KernelAbstractions backend;  gpu_functional(a): driver and a usable device;
#     gpu_ndevices(a);  gpu_memory(a, id): (free, total) bytes of device id (1-based);  gpu_float64(a): Float64 kernels
function gpu_backend end
function gpu_functional end
function gpu_ndevices end
function gpu_memory end
function gpu_float64 end


# Solver
# ======================================================================================================

# --- Online A/B of the devices on the caller's own cells: the first seeded call of at least PROBE_MIN cells runs on
#     the CPU, the next on the GPU, both timed; then AUTO keeps the faster one and GPU mode warns if it is the CPU.
#     A rank calls with the same cells every step, so one A/B at its own call size settles it (no model for other n)
const PROBE_MIN  = 1024                               # smaller calls are not timed (nor sent to the GPU in AUTO)
const PROBE_WARM = 0.9                                # seeded share of the probed calls (cold steps are not compared)

mutable struct Probe
    phase::Int                                # 0: CPU not timed yet, 1: CPU timed, 2: decided
    n::Int                                    # cells of the GPU-timed call
    tcpu::Float64                             # [s per cell]
    tgpu::Float64
end

# --- The set-up GPU branch of the process: device, mode, batch size and per-call buffers (grown, never shrunk).
#     Concrete, so a call costs one dynamic dispatch (on GPU_HOOK[]) and is typed from there
struct GPUSolver{A<:GPUAdapter,D<:GPUDevice}
    adapter::A
    dev::D
    mode::Cint                                # DEVICE_AUTO or DEVICE_GPU
    batch::Int
    ab::Probe
    pts::Vector{Point{Float64}}               # the valid cells
    idx::Vector{Int}                          # cell of each valid entry
    res::Vector{RES_T}
    st::Vector{STATE_T}                       # states gathered when some cells are invalid
    warm::Vector{Bool}                        # seeded from a converged state
    retry::Vector{Int}                        # seeded entries that did not converge (cold retry on the CPU)
    errs::_BulkErrors
end

GPUSolver(a, dev, mode, batch) = GPUSolver(a, dev, mode, batch, Probe(0, 0, NaN, NaN), Point{Float64}[], Int[],
                                           RES_T[], STATE_T[], Bool[], Int[], _BulkErrors())


# Setup
# ======================================================================================================

gpu_setup!(s::GPUSolver, ctx::Context, mode::Cint, precision::Cint) = gpu_setup!(s.adapter, ctx, mode, precision)

# --- Device of this rank, buffers and kernel compile (warm-up). The devices are compared later, on the caller's
#     cells (Probe). No usable device: ERR_NO_GPU in GPU mode, the CPU (REASON_NO_DEVICE) in AUTO mode
function gpu_setup!(a::GPUAdapter, ctx::Context, mode::Cint, precision::Cint)
    precision in (32, 64) || return ERR_ARGUMENT
    s = try
        (gpu_functional(a) && gpu_ndevices(a) > 0) ? _solver(a, ctx, mode, precision) : nothing
    catch
        nothing
    end
    s === nothing && return _no_device(ctx, mode)
    ok = try
        _warm!(s, ctx)
        true
    catch
        false
    end
    ok || return _no_device(ctx, mode)
    # Until the A/B: GPU mode on the GPU; AUTO on the GPU from PROBE_MIN cells (gpu_solve! runs the probes)
    ctx.device, ctx.reason = DEVICE_GPU, mode == DEVICE_GPU ? REASON_REQUESTED : REASON_CALIBRATED
    ctx.n_star = mode == DEVICE_GPU ? 0.0 : Float64(PROBE_MIN)
    ctx.precision = 8sizeof(_precision(s.dev))
    GPU_HOOK[] = s
    return OK
end

_no_device(ctx::Context, mode::Cint) = mode == DEVICE_GPU ? ERR_NO_GPU : (ctx.reason = REASON_NO_DEVICE; OK)

# --- Device of this rank (node-local rank mod the visible devices), precision (Float32 where the device has no
#     Float64), batch from the free memory (two buffer sets in at most half of it: other ranks share the device)
function _solver(a::GPUAdapter, ctx::Context, mode::Cint, precision)
    id = _local_rank() % gpu_ndevices(a) + 1
    T  = precision == 64 && gpu_float64(a) ? Float64 : Float32
    per = 2 * _slot_bytes(T, ctx.src)
    B   = min(BATCH, fld(first(gpu_memory(a, id)) ÷ 2, per))
    B >= BATCH_MIN || return nothing
    ctx.gpu_mem = B * per / 1e9
    return GPUSolver(a, GPUDevice(gpu_backend(a); devices = (id,), precision = T), mode, B)
end

_precision(::GPUDevice{B,T}) where {B,T} = T

# --- Device bytes of one batch slot (one buffer set): the kernel's inputs, outputs and the slot index
function _slot_bytes(::Type{T}, src::TableSource) where {T}
    sp = src.ts.spec
    hb = GPUBatch(T, Float64, _to(T, SETTINGS), sp, 1, _fix_type(T, Fix()))
    return sum(sizeof, (hb.res, hb.eq, hb.pts, hb.pcs, hb.fix, hb.seed, hb.W, hb.Fv, hb.M, hb.wfl, hb.qfm, hb.emog,
                        hb.LA, hb.LC, hb.nw, hb.Rs)) + sizeof(Int32)
end

# --- Node-local rank from the launcher (Slurm, Open MPI, MPICH/Intel MPI, PMI); 0 when not under one
function _local_rank()
    for v in ("SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "PMI_LOCAL_RANK")
        r = tryparse(Int, get(ENV, v, ""))
        r === nothing || return max(r, 0)
    end
    return 0
end

# --- n synthetic cells over the tables' range (deterministic): warm-up
function _calib_cells(n::Int, nin::Int = NIN)                   # nin: the context's stride (exotic rows 0)
    x = zeros(nin, n)
    u = Ref(0x9e3779b97f4a7c15)
    r() = (u[] = u[] * 0x5851f42d4c957f2d + 0x14057b7ef767814f; (u[] >> 11) * 2.0^-53)
    for k in 1:n
        s = r(); P = s < 1 / 3 ? 0.5 + 6r() : s < 2 / 3 ? 7 + 18r() : 25 + 100r()
        x[1, k], x[2, k] = P, P < 7 ? 1100 + 800r() : 1400 + 2000r()
        x[3, k] = r() < 0.4 ? 0.0 : 0.005 + 0.15r()
        x[4, k] = 10.0^(-4 + 2r()) * (r() < 0.5 ? -1 : 1)
        x[5, k], x[6, k] = 10.0^(-4 + 1.5r()), 10.0^(-3.5 + 2r())
        x[7, k], x[8, k] = r()^2, 1.0
        x[9, k] = NaN                                           # Tdry: the default dry solidus
    end
    return x
end

# --- Kernel and host code compiled before any threaded call: one task first (cold, then seeded), then all
function _warm!(s::GPUSolver, ctx::Context)
    n = 256
    x = _calib_cells(n, ctx.ex.nin); st = zeros(NSTATE, n); out = zeros(NOUT, n); status = zeros(Cint, n)
    GC.@preserve x st out status begin
        for nt in (1, length(ctx.ws)), sd in (false, true)
            _gpu_run!(s, ctx, n, pointer(x), pointer(st), sd, pointer(out), pointer(status), nt)
        end
    end
    return nothing
end

# --- The probe's verdict, measured at the probed call size: AUTO takes the GPU for calls of at least that size if it
#     was faster there (n_star = that size; Inf: the CPU). GPU mode stays on the GPU, with a warning if the CPU was faster
function _decide!(s::GPUSolver, ctx::Context)
    ab = s.ab
    ab.phase = 2
    c, g = ab.tcpu, ab.tgpu
    ctx.cpu_rate, ctx.gpu_rate = 1 / c, 1 / g
    if s.mode == DEVICE_AUTO
        ctx.n_star = g < c ? Float64(ab.n) : Inf
        ctx.device = isfinite(ctx.n_star) ? DEVICE_GPU : DEVICE_CPU
    elseif c < g
        @warn "EMBLEM: device_mode = GPU, but on this rank's cells the CPU ($(length(ctx.ws)) threads) is " *
              "$(round(g / c; digits = 2))× faster: $(round(1e6c; digits = 2)) µs/cell on the CPU, " *
              "$(round(1e6g; digits = 2)) µs/cell on the GPU ($(ab.n) cells per call). device_mode = AUTO picks " *
              "the faster device." maxlog = 1
    end
    return nothing
end


# Solve
# ======================================================================================================

# --- A call on the device; until the A/B is decided, the first eligible call (seeded, ≥ PROBE_MIN cells) runs on the
#     CPU and the next on the GPU, both timed (Probe). A failure of the device itself (memory, launch, kernel) re-runs
#     the call on the CPU and keeps the process there (REASON_GPU_FAILED): the caller still gets OK and complete arrays
function gpu_solve!(s::GPUSolver, ctx::Context, n::Int, inp::Ptr{Float64}, state::Ptr{Float64}, sd::Bool,
                    out::Ptr{Float64}, status::Ptr{Cint})
    ab  = s.ab
    src = ctx.src; ex = ctx.ex; set = ctx.settings
    probe = ab.phase < 2 && n >= PROBE_MIN && sd && _warm_share(state, n) >= PROBE_WARM
    t0 = time_ns()
    if probe && ab.phase == 0
        _bulk!((ws, k) -> _closed!(ws, src, ex, set, inp, state, sd, out, status, k), ctx, n, out, status)
        ab.tcpu, ab.phase = (time_ns() - t0) / 1e9 / n, 1
        return OK
    end
    try
        _gpu_run!(s, ctx, n, inp, state, sd, out, status, length(ctx.ws))
    catch err
        err isa InterruptException && rethrow()
        ctx.device, ctx.reason = DEVICE_CPU, REASON_GPU_FAILED
        _bulk!((ws, k) -> _closed!(ws, src, ex, set, inp, state, sd, out, status, k), ctx, n, out, status)
        return OK
    end
    if probe
        ab.tgpu, ab.n = (time_ns() - t0) / 1e9 / n, n
        _decide!(s, ctx)
    end
    return OK
end

# --- Share of the n cells whose state converged (seeded solves), from the status byte of each state
const OFF_STATUS = fieldoffset(STATE_T, 1) + fieldoffset(RES_T, 1)
function _warm_share(state::Ptr{Float64}, n::Int)
    c = 0
    for k in 1:n
        c += unsafe_load(Ptr{Emblem.Status}(state + (k - 1) * NSTATE * sizeof(Float64) + OFF_STATUS)) == CONVERGED
    end
    return c / n
end

# --- The cells on the device with nt host tasks: parse (invalid cells: NaN rows, INVALID_INPUT), states in place
#     (gathered if some cells are invalid), the GPU bulk solve, a cold CPU retry of seeded cells that did not
#     converge (as the CPU path), then the CPU path's rows: missing dFMQ on the host, solve_us the call's
#     share (plus the cell's own time where the CPU solved it), thrown cells CELL_ERROR
function _gpu_run!(s::GPUSolver, ctx::Context, n::Int, inp::Ptr{Float64}, state::Ptr{Float64}, sd::Bool,
                   out::Ptr{Float64}, status::Ptr{Cint}, nt::Int)
    t0  = time_ns()
    src = ctx.src
    nv  = _gpu_cells!(s, n, inp, out, status, src, ctx.ex)
    sv  = nv == n ? unsafe_wrap(Array, Ptr{STATE_T}(state), n; own = false) : _gather!(s, state, nv)
    resize!(s.res, nv); resize!(s.warm, nv)
    for q in 1:nv
        sd || (sv[q] = BLANK)
        s.warm[q] = sd && sv[q].result.status == CONVERGED
    end
    s.errs.count, s.errs.index, s.errs.first = 0, 0, nothing
    nv > 0 && _gpu_bulk!(s.res, s.pts, src, ctx.settings, s.dev, sv, nt, s.batch, s.errs, Fix(), ctx.ws)
    nredo = count(q -> isfinite(s.res[q].extras[IUS]), 1:nv)          # timed: re-solved on the CPU
    nr = 0
    for q in 1:nv
        s.warm[q] && s.res[q].status != CONVERGED || continue
        nr += 1
        nr > length(s.retry) ? push!(s.retry, q) : (s.retry[nr] = q)
    end
    nr > 0 && _threaded!((ws, j) -> _cold!(s, sv, ws, src, ctx.settings, s.retry[j]), nr, ctx.ws)
    nv > 0 && _threaded!((_, q) -> _out_cell!(s, src, out, status, q), nv, ctx.ws)   # SLB FMQ where needed: threaded
    it = 0
    for q in 1:nv
        it += s.res[q].iters
    end
    nv == n || _scatter!(s, state, nv)
    wall = (time_ns() - t0) / 1e9
    share = wall * 1e6 / n
    for q in 1:nv
        j = (s.idx[q] - 1) * NOUT + OUT_US
        v = unsafe_load(out, j)
        unsafe_load(status, s.idx[q]) == CELL_ERROR || unsafe_store!(out, (isnan(v) ? 0.0 : v) + share, j)
    end
    ns = count(view(s.warm, 1:nv))
    ctx.timing .= (wall, wall, wall, ns, nv - ns + nr, nr, nv > 0 ? it / nv : 0.0, Float64(DEVICE_GPU), nredo)
    return nothing
end

# --- Valid cells into s.pts / s.idx (input order); invalid ones get NaN rows and INVALID_INPUT. Returns their count
function _gpu_cells!(s::GPUSolver, n::Int, inp::Ptr{Float64}, out::Ptr{Float64}, status::Ptr{Cint}, src::TableSource,
                     ex::ExoMap)
    resize!(s.pts, n); resize!(s.idx, n)
    nv = 0
    for k in 1:n
        ok, p = _point(inp, k, src, ex)
        if ok
            nv += 1
            s.pts[nv], s.idx[nv] = p, k
        else
            _nan!(out, k); unsafe_store!(status, Cint(INVALID_INPUT), k)
        end
    end
    resize!(s.pts, nv); resize!(s.idx, nv)
    return nv
end

function _gather!(s::GPUSolver, state::Ptr{Float64}, nv::Int)
    resize!(s.st, nv)
    for q in 1:nv
        s.st[q] = unsafe_load(_statep(state, s.idx[q]))
    end
    return s.st
end

function _scatter!(s::GPUSolver, state::Ptr{Float64}, nv::Int)
    for q in 1:nv
        unsafe_store!(_statep(state, s.idx[q]), s.st[q])
    end
    return nothing
end

# --- Cold CPU retry of entry q (the CPU path's retry of a failed seeded solve); a throw leaves it NOT_SOLVED
function _cold!(s::GPUSolver, sv, ws, src::TableSource, set::SET_T, q::Int)
    try
        sol = _solve_point(ws, s.pts[q], src, set, CPUDevice())
        s.res[q] = sol.result
        sv[q] = PointState(sol)
    catch
        s.res[q] = _unsolved(RES_T, SETTINGS)
    end
    return nothing
end

# --- Rows and status of entry q (its cell's row); a cell the host stage or a re-solve threw on: NaN row, CELL_ERROR
@inline function _out_cell!(s::GPUSolver, src::TableSource, out::Ptr{Float64}, status::Ptr{Cint}, q::Int)
    k, r = s.idx[q], s.res[q]
    if r.status == NOT_SOLVED
        _nan!(out, k); unsafe_store!(status, CELL_ERROR, k)
        return nothing
    end
    _write!(out, k, r, s.pts[q].Oex)
    _host_rows!(out, k, r, s.pts[q], src)
    unsafe_store!(status, Cint(r.status), k)
    return nothing
end

# --- Rows the lean kernel leaves NaN, as the CPU computes them at the (P, T) the cell was solved at: dFMQ where the
#     curve has no MAGEMin QFM (SLB FMQ)
@inline function _host_rows!(out::Ptr{Float64}, k, r::RES_T, p::Point, src::TableSource)
    isfinite(r.logfO2) || return nothing
    b = (k - 1) * NOUT
    q, _ = _T_floor(p, src)
    Pb = q.P * GPA_TO_BAR
    isnan(unsafe_load(out, b + OUT_DFMQ)) && unsafe_store!(out, r.logfO2 - logfO2_FMQ(Pb, q.T), b + OUT_DFMQ)
    return nothing
end
