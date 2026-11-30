# GPU bulk solves: the kernel and its launcher (loaded with KernelAbstractions).
# Host stage, conversions and the solubility table: src/bulk/gpu_stage.jl.
# ======================================================================================================
# ======================================================================================================

module EmblemKernelAbstractionsExt

using Emblem
using Emblem: GPUBatch, TableSource, Settings, GPUDevice, CPUDevice, workspace, csat_nodes, _precision, _to, _pfloat,
              _threaded!, _stage_slot!, _write_slot!, _bulk_point!, _slot_solve, _cpu_redo, _fix_type
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index


# Kernel
# ======================================================================================================

# --- Slot act[j], solved by _slot_solve (src/bulk/gpu_stage.jl: the same code runs on the host in the tests)
@kernel function _fO2_kernel!(res, inn, @Const(act), @Const(pts), @Const(pcs), s, @Const(seedr), @Const(seedi),
                              W, Fv, M, @Const(wfl), @Const(qfm), @Const(emog), LA, LC, @Const(nw), Rax, RC, CT,
                              @Const(fix))
    j = @index(Global)
    k = act[j]
    r, i = _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, RC, CT, fix)
    res[k] = r
    inn[k] = i
end


# Launcher
# ======================================================================================================

function Emblem._gpu_bulk!(out, pts, src::TableSource, s::Settings, dev::GPUDevice, state, ntasks, batch, errs, fix)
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
    FX   = _fix_type(T, fix)                                               # the slots' Fix type (modes: compile-time)
    next = Threads.Atomic{Int}(1)                                          # next batch
    nh   = max(1, ntasks ÷ nd)                                             # host tasks per driver
    drivers = [_spawn_driver(backend, Int(ids[d]), out, state, pts, src, s, sT, B, nb, next, nh, errs, fix, FX)
               for d in 1:nd]
    foreach(wait, drivers)
    return nothing
end

# --- One driver task per device (KA.@spawn: the task runs on that device, its queued work done when it ends)
_spawn_driver(backend, id, args...) = KA.@spawn backend device=id _driver!(backend, id, args...)

# --- A driver: two buffer sets, so the host work of one batch (stage of the next, CPU re-solves and results of
#     the last) overlaps the device work of the other
function _driver!(backend, id, out, state, pts, src, s, sT::Settings{T}, B, nb, next, nh, errs, fix,
                  ::Type{FX}) where {T,FX}
    sp    = src.ts.spec
    F     = _pfloat(eltype(pts))
    nodes = csat_nodes(sp)
    key   = (T, F, typeof(sT), FX, B, length(sp.R), length(sp.cs.la), length(nodes))
    sets  = _take(backend, id, key, () -> (_bufset(backend, T, F, sT, sp, B, FX), _bufset(backend, T, F, sT, sp, B, FX)))
    ax    = (Rax = _device(backend, T.(sp.R)), RC = _device(backend, T.(nodes)))
    wss   = [workspace(src) for _ in 1:nh]
    a, b  = sets
    n     = length(pts)
    try
        j = _claim!(next, nb, B, n)
        j === nothing && return nothing
        _prepare!(a, j, wss, out, state, pts, src, s, errs, nodes, fix)
        _launch!(backend, a, ax, sT)
        while true
            jn = _claim!(next, nb, B, n)
            jn === nothing || _prepare!(b, jn, wss, out, state, pts, src, s, errs, nodes, fix)
            _collect!(a)
            jn === nothing || _launch!(backend, b, ax, sT)
            _finish!(a, wss, out, state, pts, src, s, errs, fix)
            jn === nothing && return nothing
            a, b = b, a
        end
    finally
        _give(backend, id, key, sets)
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
    db = (res = al(hb.res), inn = al(hb.inn), act = KA.allocate(backend, Int32, B), pts = al(hb.pts), pcs = al(hb.pcs),
          fix = al(hb.fix), seedr = al(hb.seedr), seedi = al(hb.seedi), W = al(hb.W), Fv = al(hb.Fv), M = al(hb.M),
          wfl = al(hb.wfl), qfm = al(hb.qfm), emog = al(hb.emog), LA = al(hb.LA), LC = al(hb.LC), nw = al(hb.nw),
          CT = al(hb.CT))
    return _BufSet(hb, db, Vector{Int32}(undef, B), 1:0, 0, 0.0, 0.0)
end

_device(backend, a::Array) = (d = KA.allocate(backend, eltype(a), size(a)); copyto!(d, a); d)

# --- Reused across calls: one entry per backend and device, kept while the sizes match (a call in progress
#     holds its sets; a concurrent call on the same device allocates its own)
const _POOL = Dict{Any,Any}()
const _POOL_LOCK = ReentrantLock()

function _take(backend, id, key, make)
    e = lock(() -> pop!(_POOL, (backend, id), nothing), _POOL_LOCK)
    return e !== nothing && e.key == key ? e.sets : make()
end

_give(backend, id, key, sets) = lock(() -> (_POOL[(backend, id)] = (key = key, sets = sets)), _POOL_LOCK)


# Batch steps
# ======================================================================================================

# --- Host stage of the batch's points on the driver's CPU tasks; the staged slots
function _prepare!(set::_BufSet, r, wss, out, state, pts, src, s, errs, nodes, fix)
    t0 = time_ns()
    hb, m = set.hb, length(r)
    set.r = r
    _threaded!((ws, k) -> _stage_slot!(hb, k, ws, r[k], out, state, pts, src, s, errs, nodes, fix), m, wss)
    set.na = _select!(set.act, k -> hb.ok[k], 1:m)
    set.t_stage = (time_ns() - t0) / 1e6
    return nothing
end

# --- Inputs up, kernel queued (returns before it completes)
function _launch!(backend, set::_BufSet, ax, sT)
    set.na == 0 && return nothing
    hb, db = set.hb, set.db
    for name in (:pts, :pcs, :fix, :seedr, :seedi, :W, :Fv, :M, :wfl, :qfm, :emog, :LA, :LC, :nw, :CT)
        copyto!(getfield(db, name), getfield(hb, name))
    end
    copyto!(db.act, 1, set.act, 1, set.na)
    _fO2_kernel!(backend)(db.res, db.inn, db.act, db.pts, db.pcs, sT, db.seedr, db.seedi, db.W, db.Fv, db.M, db.wfl,
                          db.qfm, db.emog, db.LA, db.LC, db.nw, ax.Rax, ax.RC, db.CT, db.fix; ndrange = set.na)
    return nothing
end

# --- Wait for the kernel, results down
function _collect!(set::_BufSet)
    set.na == 0 && return nothing
    t0 = time_ns()
    KA.synchronize(KA.get_backend(set.db.res))
    copyto!(set.hb.res, set.db.res); copyto!(set.hb.inn, set.db.inn)
    set.t_wait = (time_ns() - t0) / 1e6
    return nothing
end

# --- Points handed back or not converged in the kernel re-solved whole on the CPU (full profile, Float64, seeded
#     from state); the rest converted and written
function _finish!(set::_BufSet, wss, out, state, pts, src, s, errs, fix)
    t0 = time_ns()
    hb, m = set.hb, length(set.r)
    nr = _select!(set.act, k -> hb.ok[k] && _cpu_redo(hb.res[k].status), 1:m)
    act = set.act
    _threaded!((ws, q) -> _bulk_point!(out, state, ws, pts, hb.idx[act[q]], src, s, CPUDevice(), errs, fix), nr, wss)
    for k in 1:m
        hb.ok[k] && !_cpu_redo(hb.res[k].status) && _write_slot!(out, state, hb, k, s.extras)
    end
    @debug "GPU batch" points = m cpu_resolved = nr stage_ms = set.t_stage wait_ms = set.t_wait finish_ms = (time_ns() - t0) / 1e6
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
