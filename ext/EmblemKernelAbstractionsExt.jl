# GPU bulk solves: the kernels and their launcher (loaded with KernelAbstractions).
# Host stage, conversions and the solubility at the root (host finish): src/bulk/gpu_stage.jl.
# The same stage and solubility on the device, with the CPU's consistency passes (backends with Float64):
# src/bulk/gpu_prepare.jl.
# ======================================================================================================
# ======================================================================================================

module EmblemKernelAbstractionsExt

using Emblem
using Emblem: GPUBatch, TableSource, Settings, GPUDevice, CPUDevice, MeltMemory, JointRun, CurveNumbers, workspace,
              device_tables, device_stage, DEVICE_STAGE, _precision, _to, _pfloat, _fix_type, _staged, _threaded!,
              _stage_slot!, _write_slot!, _bulk_point!, _cpu_redo, _slot_solve, _slot_first, _slot_run, _slot_result,
              _slot_in_try!, _slot_prepare!, _slot_again!, _slot_capacity, _write_slot_dev!,
              GROUP_NONE, GROUP_PLAIN, GROUP_FLUID, GROUP_READY, SLOT_OFF, SLOT_CPU
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index


# Kernels
# ======================================================================================================

# --- Slot act[j], solved by _slot_solve (src/bulk/gpu_stage.jl: the same code runs on the host in the tests); Rs:
#     the solid's Fe³⁺/ΣFe at the root, where the host finish takes the solubility. Imposed intensives (Fix).
#     new = false: a later consistency pass of the same points
@kernel function _fO2_kernel!(res, inn, Rs, @Const(act), @Const(pts), @Const(pcs), s, @Const(seedr), @Const(seedi),
                              W, Fv, M, @Const(wfl), @Const(qfm), @Const(emog), LA, LC, @Const(nw), Rax, @Const(fix),
                              jm, new)
    j = @index(Global)
    k = act[j]
    r, i, R = _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix, jm, new)
    res[k] = r
    inn[k] = i
    Rs[k]  = R
end

# --- The closed system in stages (_slot_first, _slot_run, _slot_result of src/bulk/gpu_stage.jl); J: each slot's state
#     between them, grp: what it needs next. Start of slot act[j]
@kernel function _first_kernel!(J, grp, @Const(act), @Const(pts), @Const(pcs), s, @Const(seedr), @Const(seedi),
                                W, Fv, M, @Const(wfl), @Const(qfm), @Const(emog), LA, LC, @Const(nw), @Const(fix),
                                jm, new)
    k = act[@index(Global)]
    J[k], grp[k] = _slot_first(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, new)
end

# --- One run of slot sel[j] (sel: the slots of one group, so a launch runs one system)
@kernel function _run_kernel!(J, grp, @Const(sel), @Const(pts), @Const(pcs), s, W, Fv, M, @Const(wfl), @Const(qfm),
                              @Const(emog), LA, LC, @Const(nw), @Const(fix), jm)
    k = sel[@index(Global)]
    J[k], grp[k] = _slot_run(k, J[k], pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm)
end

# --- Result of slot act[j]
@kernel function _result_kernel!(res, inn, Rs, @Const(J), @Const(act), @Const(pts), @Const(pcs), s, W, Fv, M,
                                 @Const(wfl), @Const(qfm), @Const(emog), LA, LC, @Const(nw), Rax, @Const(fix), jm)
    k = act[@index(Global)]
    res[k], inn[k], Rs[k] = _slot_result(k, J[k], pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix, jm)
end

# --- The curve stage of slot k on the device (_slot_prepare! of src/bulk/gpu_prepare.jl); o: the batch rows it writes,
#     wk: the Fe curve's rows in Float64
@kernel function _prepare_kernel!(o, wk, @Const(raw), @Const(fix), tb, cn, s)
    _slot_prepare!(@index(Global), o, wk, raw, fix, tb, cn, s)
end

# --- The consistency decision of slot act[j] after its solve (_slot_again!): the slots that go again get
#     grp = GROUP_READY, their new water curve and their seed
@kernel function _again_kernel!(o, wk, @Const(act), @Const(raw), @Const(res), @Const(inn), seedr, seedi, @Const(fix),
                                tb, cn, s, sT)
    _slot_again!(act[@index(Global)], o, wk, raw, res, inn, seedr, seedi, fix, tb, cn, s, sT)
end

# --- Solid solubility at the root of slot act[j] (_slot_capacity)
@kernel function _capacity_kernel!(csat, @Const(res), @Const(act), @Const(raw), @Const(pcs), wk, sc, tb, cn, s)
    k = act[@index(Global)]
    csat[k] = _slot_capacity(k, raw, res, pcs, wk, sc, tb, cn, s)
end

# --- sel[pos[k]] ← k for the slots of group g (pos: their running count): the group's slots, in slot order
@kernel function _gather_kernel!(sel, @Const(grp), @Const(pos), g)
    k = @index(Global)
    if grp[k] == g
        sel[pos[k]] = k
    end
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
    dv    = DEVICE_STAGE[] && KA.supports_float64(backend) && device_stage(src.ts)   # the curves built on the device
    key   = (T, F, typeof(sT), FX, B, sp.R, length(sp.cs.la), length(sp.Rw), dv)
    set() = _bufset(backend, T, F, sT, sp, B, FX, dv)
    pool  = _take(backend, id, key, () -> (set(), set(), (Rax = _device(backend, T.(sp.R)),)))
    try
        a, b, ax = pool
        dv && (ax = merge(ax, _tables(backend, id, src.ts)))
        _drive!((a, b, ax), backend, id, sT, B, nb, next, wss, out, state, pts, src, s, errs, fix)
    finally
        _give(backend, id, key, pool)
    end
end

# --- The batch loop on the pooled sets (function barrier: one dispatch on the untyped pool entry per call); the host
#     work of one batch (stage of the next, CPU re-solves and results of the last) overlaps the device work of the other
function _drive!((a, b, ax)::Tuple, backend, id, sT, B, nb, next, wss, out, state, pts, src, s, errs, fix)
    n = length(pts)
    j = _claim!(next, nb, B, n)
    j === nothing && return nothing
    _prepare!(a, j, wss, out, state, pts, src, s, errs, fix)
    _launch!(backend, id, a, ax, sT, s)
    while true
        jn = _claim!(next, nb, B, n)
        jn === nothing || _prepare!(b, jn, wss, out, state, pts, src, s, errs, fix)
        _collect!(a)
        jn === nothing || _launch!(backend, id, b, ax, sT, s)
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
    const ord::Vector{Int}                  # the batch's points in order of pressure
    const staged::Bool                      # solved in stages (closed system), else by the one kernel
    const dev::Bool                         # curves built on the device (else by the host stage)
    task::Union{Task,Nothing}               # the stages in progress
    r::UnitRange{Int}                       # points of the batch in it
    na::Int                                 # slots launched
    t_stage::Float64                        # [ms]
    t_wait::Float64                         # [ms] blocked on the device
end

# --- Device side of a set: the batch's copies and, for the stages, each slot's state (J), group (grp), and the
#     regrouping's work arrays (mark, pos) and list (sel). dv: the curve stage on the device (_prepare_bufs)
function _bufset(backend, ::Type{T}, ::Type{F}, sT, sp, B, ::Type{FX}, dv::Bool = false) where {T,F,FX}
    hb = GPUBatch(T, F, sT, sp, B, FX)
    al(a) = KA.allocate(backend, eltype(a), size(a))
    ad(E) = KA.allocate(backend, E, B)
    db = (res = al(hb.res), inn = al(hb.inn), Rs = al(hb.Rs), act = ad(Int32), pts = al(hb.pts), pcs = al(hb.pcs),
          fix = al(hb.fix), seedr = al(hb.seedr), seedi = al(hb.seedi), W = al(hb.W), Fv = al(hb.Fv), M = al(hb.M),
          wfl = al(hb.wfl), qfm = al(hb.qfm), emog = al(hb.emog), LA = al(hb.LA), LC = al(hb.LC), nw = al(hb.nw),
          jm = _device(backend, MeltMemory(T, B)), J = ad(JointRun{T}), grp = ad(Int8), mark = ad(Int32),
          pos = ad(Int32), sel = ad(Int32))
    dv && (db = merge(db, _prepare_bufs(backend, T, hb, db, sp, B)))
    return _BufSet(hb, db, Vector{Int32}(undef, B), Vector{Int}(undef, B), _staged(FX), dv, nothing, 1:0, 0, 0.0, 0.0)
end

# --- What the curve stage on the device adds to a set: the points as given (raw), each slot's Fe³⁺/ΣFe (R), state
#     (flag) and solubility (csat), scratch rows (sc, paw), the Fe curve's rows in Float64 (wk: the batch's own in a
#     Float64 batch), and for the consistency passes a second pair of water-curve rows (LA2, LC2) and slot list (act2)
function _prepare_bufs(backend, ::Type{T}, hb, db, sp, B) where {T}
    nR, na = length(sp.R), length(sp.cs.la)
    al(a)    = KA.allocate(backend, eltype(a), size(a))
    ad(E)    = KA.allocate(backend, E, B)
    am(E, n) = KA.allocate(backend, E, B, n)
    wk = T === Float64 ? (W = db.W, Fv = db.Fv, M = db.M) :
                         (W = am(Float64, nR), Fv = am(Float64, nR), M = am(Float64, nR))
    return (raw = al(hb.raw), R = ad(Float64), flag = ad(Int8), csat = ad(Float64), sc = am(Float64, na + 1),
            paw = am(Int32, nR), wk = wk, LA2 = al(hb.LA), LC2 = al(hb.LC), act2 = ad(Int32))
end

# --- A table set on a device, uploaded once and kept (the most recent sets; one upload at a time): its arrays (tb) and
#     numbers (cn). The key tells sets apart: the directory, the loaded slices, and the numbers themselves (the
#     settings and the slices' compositions and edges)
const _TABLES = Any[]
const _TABLES_MAX = 4

function _tables(backend, id, ts)
    cn  = CurveNumbers(ts)
    key = (ts.dir, Tuple(ts.spec.exotic), cn)
    return lock(_POOL_LOCK) do
        i = findfirst(e -> e.backend == backend && e.id == id && e.key == key, _TABLES)
        i === nothing || return _TABLES[i].t
        t = (tb = device_tables(ts, a -> _device(backend, a)), cn = cn)
        push!(_TABLES, (backend = backend, id = id, key = key, t = t))
        length(_TABLES) > _TABLES_MAX && popfirst!(_TABLES)
        return t
    end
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

# --- Host stage of the batch's points on the driver's CPU tasks; the staged slots. Slots in order of pressure: pressure
#     decides most of a point's path through the solve, and the lanes of a warp run together only on the same path.
#     Curves built on the device: the host fills the points as given and the seeds, every slot is launched
function _prepare!(set::_BufSet, r, wss, out, state, pts, src, s, errs, fix)
    t0 = time_ns()
    hb, m = set.hb, length(r)
    set.r = r
    ord = sortperm!(view(set.ord, 1:m), view(pts, r); by = p -> p.P)
    if set.dev
        _threaded!((ws, k) -> _slot_in_try!(hb, k, r[ord[k]], out, state, pts, s, errs, fix), m, wss)
        set.na = m
    else
        _threaded!((ws, k) -> _stage_slot!(hb, k, ws, r[ord[k]], out, state, pts, src, s, errs, fix), m, wss)
        set.na = _select!(set.act, k -> hb.ok[k], 1:m)
    end
    set.t_stage = (time_ns() - t0) / 1e6
    return nothing
end

# --- Inputs up, the solve queued (returns before it completes): the stages in a task of their own (they wait on the
#     device between launches), or the one kernel. Curves built on the device: the points, seeds and imposed intensives
#     up, the whole batch in a task (s: the call's settings, for the curve stage)
function _launch!(backend, id, set::_BufSet, ax, sT, s)
    set.na == 0 && return nothing
    hb, db = set.hb, set.db
    if set.dev
        _upload_points!(db, hb)
        set.task = _spawn_device(backend, id, db, set.na, ax, sT, set.staged, s)
    else
        _upload!(db, hb)
        copyto!(db.act, 1, set.act, 1, set.na)
        if set.staged
            set.task = _spawn_stages(backend, id, db, set.na, ax, sT)
        else
            _solve_kernel!(backend, db, db.act, set.na, ax, sT, true)
        end
    end
    return nothing
end

_spawn_stages(backend, id, args...) = KA.@spawn backend device=id _solve_stages!(backend, args...)
_spawn_device(backend, id, args...) = KA.@spawn backend device=id _device_solve!(backend, args...)

# --- The one kernel on the n slots act (imposed intensives), queued; new = false: a later pass of the same points
function _solve_kernel!(backend, db, act, n, ax, sT, new::Bool)
    _fO2_kernel!(backend)(db.res, db.inn, db.Rs, act, db.pts, db.pcs, sT, db.seedr, db.seedi, db.W, db.Fv, db.M, db.wfl,
                          db.qfm, db.emog, db.LA, db.LC, db.nw, ax.Rax, db.fix, db.jm, new; ndrange = n)
    return nothing
end

# --- The rows of a set the curve stage writes (and the consistency decision rewrites)
_curve_rows(db) = (pts = db.pts, pcs = db.pcs, W = db.W, Fv = db.Fv, M = db.M, wfl = db.wfl, qfm = db.qfm,
                   emog = db.emog, LA = db.LA, LC = db.LC, nw = db.nw, R = db.R, flag = db.flag, grp = db.grp,
                   sc = db.sc, paw = db.paw, LA2 = db.LA2, LC2 = db.LC2)

# --- A batch whole on the device: the curve stage of its m slots, the slots built (in slot order), their solve (in
#     stages, or the one kernel), then the CPU's consistency passes (the water curve of a slot rebuilt at the solid's
#     Fe³⁺/ΣFe at its root and the slot solved again from that root, while the curve moves: R_maxpass solves at
#     most), their solubility at the root. The host reads the count of built slots and of the slots of each pass
function _device_solve!(backend, db, m, ax, sT, staged::Bool, s)
    o, tb, cn = _curve_rows(db), ax.tb, ax.cn
    fill!(db.grp, GROUP_NONE)
    _prepare_kernel!(backend)(o, db.wk, db.raw, db.fix, tb, cn, s; ndrange = m)
    na = _regroup!(backend, db, GROUP_READY, db.act)
    if na > 0
        _device_pass!(backend, db, db.act, na, ax, sT, staged, true)
        n, act = na, db.act
        for _ in 2:(cn.R_consistent ? cn.R_maxpass : 1)
            fill!(db.grp, GROUP_NONE)
            _again_kernel!(backend)(o, db.wk, act, db.raw, db.res, db.inn, db.seedr, db.seedi, db.fix, tb, cn, s, sT;
                                    ndrange = n)
            n = _regroup!(backend, db, GROUP_READY, db.act2)
            n == 0 && break
            act = db.act2
            _device_pass!(backend, db, act, n, ax, sT, staged, false)
        end
        _capacity_kernel!(backend)(db.csat, db.res, db.act, db.raw, db.pcs, db.wk, db.sc, tb, cn, s; ndrange = na)
    end
    KA.synchronize(backend)
    return nothing
end

# --- One solve of the n slots act on the device; new = false: a later pass of the same points (the joined melt's
#     memory is kept, as between the CPU's passes)
_device_pass!(backend, db, act, n, ax, sT, staged::Bool, new::Bool) =
    staged ? _solve_stages!(backend, db, n, ax, sT; reset = false, act, new) :
             _solve_kernel!(backend, db, act, n, ax, sT, new)

# --- The closed system on the device: start of every slot; then, while any slot has a run to do, one launch per group
#     of slots on the same system (up to three runs a slot); result of every slot. The host reads one count per group.
#     reset = false: the groups are already set (the curve stage's); act: the slots solved; new = false: a later pass
function _solve_stages!(backend, db, na, ax, sT; reset::Bool = true, act = db.act, new::Bool = true)
    curves = (db.W, db.Fv, db.M, db.wfl, db.qfm, db.emog, db.LA, db.LC, db.nw)
    reset && fill!(db.grp, GROUP_NONE)
    _first_kernel!(backend)(db.J, db.grp, act, db.pts, db.pcs, sT, db.seedr, db.seedi, curves..., db.fix, db.jm, new;
                            ndrange = na)
    run! = _run_kernel!(backend)
    busy = true
    while busy
        busy = false
        for g in (GROUP_PLAIN, GROUP_FLUID)
            n = _regroup!(backend, db, g)
            n == 0 && continue
            run!(db.J, db.grp, db.sel, db.pts, db.pcs, sT, curves..., db.fix, db.jm; ndrange = n)
            busy = true
        end
    end
    _result_kernel!(backend)(db.res, db.inn, db.Rs, db.J, act, db.pts, db.pcs, sT, curves..., ax.Rax, db.fix, db.jm;
                             ndrange = na)
    KA.synchronize(backend)
    return nothing
end

# --- sel[1:n] ← the slots of group g in slot order, on the device; n (the one number read back)
function _regroup!(backend, db, g::Int8, sel = db.sel)
    B = length(db.grp)
    db.mark .= db.grp .== g
    accumulate!(+, db.pos, db.mark)
    n = Int(Array(view(db.pos, B:B))[1])
    n > 0 && _gather_kernel!(backend)(sel, db.grp, db.pos, g; ndrange = B)
    return n
end

# --- The batch inputs, host -> device (one concrete copyto! per field)
@inline function _upload!(db, hb)
    copyto!(db.pts, hb.pts); copyto!(db.pcs, hb.pcs); copyto!(db.fix, hb.fix); copyto!(db.seedr, hb.seedr)
    copyto!(db.seedi, hb.seedi); copyto!(db.W, hb.W); copyto!(db.Fv, hb.Fv); copyto!(db.M, hb.M)
    copyto!(db.wfl, hb.wfl); copyto!(db.qfm, hb.qfm); copyto!(db.emog, hb.emog); copyto!(db.LA, hb.LA)
    copyto!(db.LC, hb.LC); copyto!(db.nw, hb.nw)
    return nothing
end

# --- Same where the device builds the curves: the points as given, their imposed intensives, seeds and states
@inline function _upload_points!(db, hb)
    copyto!(db.raw, hb.raw); copyto!(db.fix, hb.fix); copyto!(db.seedr, hb.seedr); copyto!(db.seedi, hb.seedi)
    copyto!(db.R, hb.R); copyto!(db.flag, hb.flag)
    return nothing
end

# --- Wait for the kernel, results down
function _collect!(set::_BufSet)
    set.na == 0 && return nothing
    t0 = time_ns()
    task = set.task
    task === nothing || (wait(task); set.task = nothing)
    KA.synchronize(KA.get_backend(set.db.res))
    copyto!(set.hb.res, set.db.res); copyto!(set.hb.inn, set.db.inn); copyto!(set.hb.Rs, set.db.Rs)
    set.dev && (copyto!(set.hb.R, set.db.R); copyto!(set.hb.flag, set.db.flag); copyto!(set.hb.csat, set.db.csat))
    set.t_wait = (time_ns() - t0) / 1e6
    return nothing
end

# --- One pass on the driver's CPU tasks: points handed back or not converged in the kernel re-solved whole on the
#     CPU (full profile, Float64, seeded from state); the rest converted and written, their solubility taken at the
#     root (on the host, or read from the device where it built the curves)
function _finish!(set::_BufSet, wss, out, state, pts, src, s, errs, fix)
    t0 = time_ns()
    hb, m, ts = set.hb, length(set.r), src.ts
    _threaded!(m, wss) do ws, k
        _slot_live(set, k) || return nothing
        if _slot_redo(set, k)
            _bulk_point!(out, state, ws, pts, hb.idx[k], src, s, CPUDevice(), errs, fix)
        elseif set.dev
            _write_slot_dev!(out, state, hb, k, s.extras)
        else
            _write_slot!(out, state, hb, k, s.extras, ts)
        end
        return nothing
    end
    @debug("GPU batch", points = m, cpu_resolved = count(k -> _slot_live(set, k) && _slot_redo(set, k), 1:m),
           stage_ms = set.t_stage, wait_ms = set.t_wait, finish_ms = (time_ns() - t0) / 1e6)
    return nothing
end

# --- Whether slot k holds a point (it did not fail on the host before the launch), and whether the CPU solves it
#     (the device could not build its curves, or the kernel handed it back or did not converge)
@inline _slot_live(set::_BufSet, k) = set.dev ? set.hb.flag[k] != SLOT_OFF : set.hb.ok[k]
@inline _slot_redo(set::_BufSet, k) = (set.dev && set.hb.flag[k] == SLOT_CPU) || _cpu_redo(set.hb.res[k].status)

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
