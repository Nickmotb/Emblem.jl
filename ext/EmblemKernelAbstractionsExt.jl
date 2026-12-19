# GPU bulk solves: the kernel and its launcher (loaded with KernelAbstractions).
# Host stage, conversions and the solubility at the root (host finish): src/bulk/gpu_stage.jl.
# ======================================================================================================
# ======================================================================================================

module EmblemKernelAbstractionsExt

using Emblem
using Emblem: GPUBatch, TableSource, Settings, GPUDevice, CPUDevice, MeltMemory, workspace, _precision, _to, _pfloat,
              _threaded!, _stage_slot!, _write_slot!, _bulk_point!, _slot_solve, _cpu_redo, _fix_type
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index


# Kernel
# ======================================================================================================

# --- Slot act[j], solved by _slot_solve (src/bulk/gpu_stage.jl: the same code runs on the host in the tests); Rs:
#     the solid's Fe³⁺/ΣFe at the root, where the host finish takes the solubility
@kernel function _fO2_kernel!(res, inn, Rs, @Const(act), @Const(pts), @Const(pcs), s, @Const(seedr), @Const(seedi),
                              W, Fv, M, @Const(wfl), @Const(qfm), @Const(emog), LA, LC, @Const(nw), Rax, @Const(fix), jm)
    j = @index(Global)
    k = act[j]
    r, i, R = _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix, jm)
    res[k] = r
    inn[k] = i
    Rs[k]  = R
end


# Launcher
# ======================================================================================================

# --- wss: the caller's host workspaces (one per host task, reused across calls), or nothing (new ones per call)
function Emblem._gpu_bulk!(out, pts, src::TableSource, s::Settings, dev::GPUDevice, state, ntasks, batch, errs, fix,
                           wss = nothing)
    backend = dev.backend
    T = _precision(dev)
    T === Float64 && !KA.supports_float64(backend) &&
        throw(ArgumentError("$(typeof(backend)) does not support Float64: use GPUDevice(backend; precision = Float32)"))
    ids = dev.devices === nothing ? (1:KA.ndevices(backend)) : dev.devices
    isempty(ids) && throw(ArgumentError("no devices selected"))
    n    = length(pts)
    B    = min(batch, n)
    nb   = cld(n, B)
    nd   = min(length(ids), nb)
    sT   = _to(T, s)
    next = Threads.Atomic{Int}(1)                                          # next batch
    nh   = max(1, ntasks ÷ nd)                                             # host tasks per driver
    drivers = [_spawn_driver(backend, Int(ids[d]), out, state, pts, src, s, sT, B, nb, next, errs, fix,
                             _driver_ws(wss, src, d, nh)) for d in 1:nd]
    foreach(wait, drivers)
    return nothing
end

# --- Host workspaces of driver d: its slice of the caller's, else new ones
_driver_ws(::Nothing, src, _, nh) = [workspace(src) for _ in 1:nh]
_driver_ws(wss::AbstractVector, src, d, nh) =
    length(wss) >= d * nh ? view(wss, (d - 1) * nh + 1:d * nh) : [workspace(src) for _ in 1:nh]

# --- One driver task per device (KA.@spawn: the task runs on that device, its queued work done when it ends)
_spawn_driver(backend, id, args...) = KA.@spawn backend device=id _driver!(backend, id, args...)

# --- A driver: two buffer sets and the device axes, pooled per device (the key holds the axes' values)
function _driver!(backend, id, out, state, pts, src, s, sT::Settings{T}, B, nb, next, errs, fix, wss) where {T}
    sp    = src.ts.spec
    F     = _pfloat(eltype(pts))
    FX    = _fix_type(T, fix)                       # the slots' Fix type (modes: compile-time; here, not through the spawn)
    key   = (T, F, typeof(sT), FX, B, sp.R, length(sp.cs.la), length(sp.Rw))
    pool  = _take(backend, id, key, () -> (_bufset(backend, T, F, sT, sp, B, FX), _bufset(backend, T, F, sT, sp, B, FX),
                                           (Rax = _device(backend, T.(sp.R)),)))
    try
        _drive!(pool, backend, sT, B, nb, next, wss, out, state, pts, src, s, errs, fix)
    finally
        _give(backend, id, key, pool)
    end
end

# --- The batch loop on the pooled sets (function barrier: one dispatch on the untyped pool entry per call); the host
#     work of one batch (stage of the next, CPU re-solves and results of the last) overlaps the device work of the other
function _drive!((a, b, ax)::Tuple, backend, sT, B, nb, next, wss, out, state, pts, src, s, errs, fix)
    n = length(pts)
    j = _claim!(next, nb, B, n)
    j === nothing && return nothing
    _prepare!(a, j, wss, out, state, pts, src, s, errs, fix)
    _launch!(backend, a, ax, sT)
    while true
        jn = _claim!(next, nb, B, n)
        jn === nothing || _prepare!(b, jn, wss, out, state, pts, src, s, errs, fix)
        _collect!(a)
        jn === nothing || _launch!(backend, b, ax, sT)
        _finish!(a, wss, out, state, pts, src, s, errs, fix)
        jn === nothing && return nothing
        a, b = b, a
    end
end

# --- Points of the next batch (nothing: none left)
function _claim!(next, nb, B, n)
    j = Threads.atomic_add!(next, 1)
    return j > nb ? nothing : ((j - 1) * B + 1):min(j * B, n)
end


# Buffer sets
# ======================================================================================================

# --- Host batch, its device copies and the launched slots
mutable struct _BufSet{H,D}
    const hb::H
    const db::D
    const act::Vector{Int32}
    r::UnitRange{Int}                       # points of the batch in it
    na::Int                                 # slots launched
    t_stage::Float64                        # [ms]
    t_wait::Float64                         # [ms] blocked on the device
end

function _bufset(backend, ::Type{T}, ::Type{F}, sT, sp, B, ::Type{FX}) where {T,F,FX}
    hb = GPUBatch(T, F, sT, sp, B, FX)
    al(a) = KA.allocate(backend, eltype(a), size(a))
    db = (res = al(hb.res), inn = al(hb.inn), Rs = al(hb.Rs), act = KA.allocate(backend, Int32, B), pts = al(hb.pts), pcs = al(hb.pcs),
          fix = al(hb.fix), seedr = al(hb.seedr), seedi = al(hb.seedi), W = al(hb.W), Fv = al(hb.Fv), M = al(hb.M),
          wfl = al(hb.wfl), qfm = al(hb.qfm), emog = al(hb.emog), LA = al(hb.LA), LC = al(hb.LC), nw = al(hb.nw),
          jm = _device(backend, MeltMemory(T, B)))
    return _BufSet(hb, db, Vector{Int32}(undef, B), 1:0, 0, 0.0, 0.0)
end

_device(backend, a::Array) = (d = KA.allocate(backend, eltype(a), size(a)); copyto!(d, a); d)

# --- The joined melt's memory on the device, one place per slot (never moved: the kernel resets a slot's place itself)
_device(backend, m::MeltMemory) =
    MeltMemory(_device(backend, m.calls), _device(backend, m.nc), _device(backend, m.warm), _device(backend, m.series), 1)

# --- Reused across calls: buffer sets and device axes per backend, device and key (the batch size is in the key: the
#     uploads copy whole buffers, so sizes are not shared), the POOL_MAX most recent kept (callers alternating sizes,
#     e.g. a calibration, reuse theirs). A call in progress holds its entry; a concurrent call allocates its own
const _POOL = Any[]
const _POOL_LOCK = ReentrantLock()
const _POOL_MAX = 8

function _take(backend, id, key, make)
    e = lock(_POOL_LOCK) do
        i = findlast(e -> e.backend == backend && e.id == id && e.key == key, _POOL)
        i === nothing ? nothing : popat!(_POOL, i)
    end
    return e === nothing ? make() : e.sets
end

function _give(backend, id, key, sets)
    lock(_POOL_LOCK) do
        push!(_POOL, (backend = backend, id = id, key = key, sets = sets))
        length(_POOL) > _POOL_MAX && popfirst!(_POOL)              # the least recently used
    end
    return nothing
end


# Batch steps
# ======================================================================================================

# --- Host stage of the batch's points on the driver's CPU tasks; the staged slots
function _prepare!(set::_BufSet, r, wss, out, state, pts, src, s, errs, fix)
    t0 = time_ns()
    hb, m = set.hb, length(r)
    set.r = r
    _threaded!((ws, k) -> _stage_slot!(hb, k, ws, r[k], out, state, pts, src, s, errs, fix), m, wss)
    set.na = _select!(set.act, k -> hb.ok[k], 1:m)
    set.t_stage = (time_ns() - t0) / 1e6
    return nothing
end

# --- Inputs up, kernel queued (returns before it completes)
function _launch!(backend, set::_BufSet, ax, sT)
    set.na == 0 && return nothing
    hb, db = set.hb, set.db
    _upload!(db, hb)
    copyto!(db.act, 1, set.act, 1, set.na)
    _fO2_kernel!(backend)(db.res, db.inn, db.Rs, db.act, db.pts, db.pcs, sT, db.seedr, db.seedi, db.W, db.Fv, db.M,
                          db.wfl, db.qfm, db.emog, db.LA, db.LC, db.nw, ax.Rax, db.fix, db.jm; ndrange = set.na)
    return nothing
end

# --- The batch inputs, host -> device (one concrete copyto! per field)
@inline function _upload!(db, hb)
    copyto!(db.pts, hb.pts); copyto!(db.pcs, hb.pcs); copyto!(db.fix, hb.fix); copyto!(db.seedr, hb.seedr)
    copyto!(db.seedi, hb.seedi); copyto!(db.W, hb.W); copyto!(db.Fv, hb.Fv); copyto!(db.M, hb.M)
    copyto!(db.wfl, hb.wfl); copyto!(db.qfm, hb.qfm); copyto!(db.emog, hb.emog); copyto!(db.LA, hb.LA)
    copyto!(db.LC, hb.LC); copyto!(db.nw, hb.nw)
    return nothing
end

# --- Wait for the kernel, results down
function _collect!(set::_BufSet)
    set.na == 0 && return nothing
    t0 = time_ns()
    KA.synchronize(KA.get_backend(set.db.res))
    copyto!(set.hb.res, set.db.res); copyto!(set.hb.inn, set.db.inn); copyto!(set.hb.Rs, set.db.Rs)
    set.t_wait = (time_ns() - t0) / 1e6
    return nothing
end

# --- One pass on the driver's CPU tasks: points handed back or not converged in the kernel re-solved whole on the
#     CPU (full profile, Float64, seeded from state); the rest converted, their solubility taken at the root, written
function _finish!(set::_BufSet, wss, out, state, pts, src, s, errs, fix)
    t0 = time_ns()
    hb, m, ts = set.hb, length(set.r), src.ts
    _threaded!(m, wss) do ws, k
        hb.ok[k] || return nothing
        _cpu_redo(hb.res[k].status) ?
            _bulk_point!(out, state, ws, pts, hb.idx[k], src, s, CPUDevice(), errs, fix) :
            _write_slot!(out, state, hb, k, s.extras, ts)
        return nothing
    end
    @debug "GPU batch" points = m cpu_resolved = count(k -> hb.ok[k] && _cpu_redo(hb.res[k].status), 1:m) stage_ms = set.t_stage wait_ms = set.t_wait finish_ms = (time_ns() - t0) / 1e6
    return nothing
end

# --- act[1:c] ← the slots of ks passing pred
function _select!(act, pred::P, ks) where {P}
    c = 0
    for k in ks
        pred(k) || continue
        c += 1
        act[c] = k
    end
    return c
end

end # module EmblemKernelAbstractionsExt
