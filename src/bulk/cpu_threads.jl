# Bulk solves on CPU threads: many points per call, dynamic scheduling, per-cell seeds if cyclic calls.
# Table mode: Dynamically scheduled chunks per-task.
# Live mode: Serialized with internal MAGEMin parallelism.
# ======================================================================================================
# ======================================================================================================


# Per-cell state
# ======================================================================================================

"""
    PointState{F,E}

State of one cell between calls (isbits): its last result and what seeds the next solve of the same cell.
Accepted as `prev` by `solve_point` and as `state` entries by `solve_points!`.
"""
struct PointState{F<:Real,E<:Tuple,G<:Real}
    result::Result{F,E}             # last solve
    inner::InnerResult{F}           # inner state at its root (warm start)
    R::G                            # Fe³⁺/ΣFe the water curve was built at [-] (Float64; a dual solve's dual type)
end

PointState(o) = PointState(o.result, o.inner, convert(_rec_type(typeof(o.R)), o.R))

# --- Unsolved placeholder (the next solve of the cell is cold)
function PointState{F}(s::Settings = Settings()) where {F<:Real}
    n = convert(F, NaN); v = SVector(ntuple(_ -> n, Val(N_SPECIES)))
    return PointState(Result{F}(s), InnerResult{F}(n, n, n, n, v, v, Int32(0), false, false, false, false, false),
                      convert(_rec_type(F), NaN))
end


# Bulk solve
# ======================================================================================================

"""
    solve_points!(out, pts, src, s = Settings(), dev = CPUDevice(); state = nothing, fix = Fix(),
                  ntasks = Threads.nthreads(), chunk = 0, batch = 2^16) -> out

Solves every point of `pts` with the solid curves of `src`, writing `out[i]` (`Result`). Table sources run on
`ntasks` tasks that take chunks of `chunk` points (0: automatic) as they finish; live sources solve one point at a
time. With `state` (one `PointState` per point), each point is seeded from its entry when that converged and the
entry is overwritten. A point that throws is reported `NOT_SOLVED` (one warning per call). Element types:
`typeof(Result{F}(s))` and `typeof(PointState{F}(s))`, with `F` the points' float type.

With `dev = GPUDevice(backend; ...)` (table sources; the backend package loaded), the points are solved on the GPU in
batches of `batch`; DEFERRED points are re-solved on the CPU. Where the backend has Float64 the curves are built on
the GPU too, from the table set (exotic slices included) uploaded once per device, and the Fe³⁺/ΣFe consistency
passes of the CPU solve run there: the results are the CPU's to the kernel precision. Else the curves are built on
`ntasks` CPU tasks, at an estimate of the solid's Fe³⁺/ΣFe (one pass).

`fix`: imposed intensive variables (`Fix`), one for all points or a vector of one per point (same modes). On the GPU,
each set of modes compiles its own kernel; a fixed fO2 is one inner solve per point (no outer root).
"""
function solve_points!(out::AbstractVector{<:Result}, pts::AbstractVector{<:Point}, src::RecordSource,
                       s::Settings = Settings(), dev::Device = CPUDevice(); state = nothing, fix = Fix(),
                       ntasks::Integer = Threads.nthreads(), chunk::Integer = 0, batch::Integer = 2^16)
    Base.require_one_based_indexing(out, pts)
    n = length(pts)
    length(out) == n || throw(DimensionMismatch("out has $(length(out)) entries for $n points"))
    if state !== nothing
        Base.require_one_based_indexing(state)
        length(state) == n || throw(DimensionMismatch("state has $(length(state)) entries for $n points"))
    end
    _check_fix(fix, n, dev)
    check_extras(s, dev)
    _check_eltypes(out, state, pts, s)
    dev isa GPUDevice && return _gpu_points!(out, pts, src, s, dev, state, ntasks, batch, fix)
    errs = _BulkErrors()
    if _bulk_threaded(src) && ntasks > 1 && n > 1
        ch   = chunk > 0 ? Int(chunk) : clamp(n ÷ (8ntasks), 1, 64)
        next = Threads.Atomic{Int}(1)
        tasks = [Threads.@spawn(_bulk_worker!(out, state, pts, src, s, dev, next, ch, errs, fix))
                 for _ in 1:min(Int(ntasks), cld(n, ch))]
        foreach(wait, tasks)
    else
        _bulk_threaded(src) || _live_bulk_warn(src)
        ws = workspace(src, _bulk_type(pts, fix))
        for i in 1:n
            _bulk_point!(out, state, ws, pts, i, src, s, dev, errs, fix)
        end
    end
    _bulk_report(errs, n)
    return out
end

# --- One Fix for all points, or one per point (an isbits vector: one set of modes)
function _check_fix(fix, n, ::Device)
    fix isa Fix || fix isa AbstractVector{<:Fix} ||
        throw(ArgumentError("fix must be a Fix or a vector of them, got $(typeof(fix))"))
    if fix isa AbstractVector
        Base.require_one_based_indexing(fix)
        length(fix) == n || throw(DimensionMismatch("fix has $(length(fix)) entries for $n points"))
        isconcretetype(eltype(fix)) || throw(ArgumentError("fix: every entry must impose the same variables " *
                                                           "(one Fix type), got $(eltype(fix))"))
    end
    return nothing
end

@inline _fix_at(fix::Fix, i) = fix
@inline _fix_at(fix::AbstractVector, i) = fix[i]

# --- Number type of a bulk call's workspaces: the points' and the imposed values' (Float64 unless differentiated;
#     points of mixed types: each solve adapts)
_bulk_type(pts, fix) = promote_type(_pfloat_any(eltype(pts)), _fix_float(fix))
_pfloat_any(::Type{<:Point{F}}) where {F} = F
_pfloat_any(::Type) = Float64
_fix_float(::Fix{G}) where {G} = G
_fix_float(::AbstractVector{<:Fix{G}}) where {G} = G

# --- The Fix type of a bulk call in float type T (its modes, values in T): one per batch slot on the GPU
_fix_type(::Type{T}, ::Fix{F,M}) where {T,F,M} = Fix{T,M}
_fix_type(::Type{T}, ::AbstractVector{Fix{F,M}}) where {T,F,M} = Fix{T,M}

"""
    solve_points(pts, src, s = Settings(), dev = CPUDevice(); kw...) -> Vector{Result}

As `solve_points!`, allocating the results.
"""
function solve_points(pts::AbstractVector{<:Point}, src::RecordSource, s::Settings = Settings(),
                      dev::Device = CPUDevice(); kw...)
    out = Vector{typeof(Result{_pfloat(eltype(pts))}(s))}(undef, length(pts))
    return solve_points!(out, pts, src, s, dev; kw...)
end

# IW of solved points (no solve)
# ======================================================================================================

delta_IW(p::Point, r::Result) = delta_IW(p.P, p.T, r.logfO2)

"""
    delta_IW(p::Point, r::Result) -> (IW, dIW)
    delta_IW!(out, pts, res; ntasks = Threads.nthreads()) -> out
    delta_IW(pts, res; ntasks = Threads.nthreads()) -> Vector{(IW, dIW)}

ΔIW of one solved point, or of a bulk solve from its points and results (`solve_points`), one
`delta_IW(P, T, logfO2)` per point, on `ntasks` tasks for large batches. A point with non-finite P, T or a
non-positive T gives NaN.
"""
function delta_IW!(out::AbstractVector, pts::AbstractVector{<:Point}, res::AbstractVector{<:Result};
                   ntasks::Integer = Threads.nthreads())
    Base.require_one_based_indexing(out, pts, res)
    n = length(pts)
    (length(res) == n && length(out) == n) ||
        throw(DimensionMismatch("$n points, $(length(res)) results, $(length(out)) outputs"))
    f = (_, i) -> @inbounds(out[i] = _iw_item(pts[i], res[i]))
    if ntasks > 1 && n > 64
        _threaded!(f, n, Base.OneTo(Int(ntasks)))
    else
        for i in 1:n; f(nothing, i); end
    end
    return out
end

function delta_IW(pts::AbstractVector{<:Point}, res::AbstractVector{<:Result}; ntasks::Integer = Threads.nthreads())
    F = float(promote_type(_pfloat(eltype(pts)), _rfloat(eltype(res))))
    return delta_IW!(Vector{@NamedTuple{IW::F, dIW::F}}(undef, length(pts)), pts, res; ntasks)
end

_rfloat(::Type{<:Result{F}}) where {F} = F

@inline function _iw_item(p::Point, r::Result)
    F = float(promote_type(typeof(p.P), typeof(r.logfO2)))
    ok = isfinite(p.P) & isfinite(p.T) & (p.P >= 0) & (p.T > 0)
    ok || return (IW = convert(F, NaN), dIW = convert(F, NaN))
    q = delta_IW(p, r)
    return (IW = convert(F, q.IW), dIW = convert(F, q.dIW))
end

# --- GPU bulk: host checks, then the launcher of the KernelAbstractions extension
function _gpu_points!(out, pts, src::RecordSource, s::Settings, dev::GPUDevice, state, ntasks, batch, fix = Fix())
    dev.backend === nothing && throw(ArgumentError("GPU bulk solves need a backend: GPUDevice(MetalBackend()), " *
                                                   "GPUDevice(CUDABackend()) or GPUDevice(ROCBackend())"))
    src isa TableSource || throw(ArgumentError("GPU bulk solves need a TableSource (curves interpolated on the host): " *
                                               "use TableSource(:default) or another generated set (list_tables())"))
    (batch > 0 && ntasks > 0) || throw(ArgumentError("batch and ntasks must be positive"))
    _bulk_type(pts, fix) <: AbstractFloat || throw(ArgumentError("GPU bulk solves take Float64 or Float32 points and " *
        "Fix values, got $(_bulk_type(pts, fix)): differentiate (ForwardDiff) on the CPU (CPUDevice)"))
    errs = _BulkErrors()
    isempty(pts) || _gpu_bulk!(out, pts, src, s, dev, state, Int(ntasks), Int(batch), errs, fix)
    _bulk_report(errs, length(pts))
    return out
end

# --- One task: its own workspace, chunks of points from the shared counter until none are left
function _bulk_worker!(out, state, pts, src, s, dev, next, ch, errs, fix = Fix())
    ws, n = workspace(src, _bulk_type(pts, fix)), length(pts)
    while true
        i0 = Threads.atomic_add!(next, ch)              # first index of the chunk (old value)
        i0 > n && return nothing
        for i in i0:min(i0 + ch - 1, n)
            _bulk_point!(out, state, ws, pts, i, src, s, dev, errs, fix)
        end
    end
end

# --- One point: cold or seeded; a throw marks it unsolved and is recorded
function _bulk_point!(out, state, ws, pts, i, src, s, dev, errs, fix = Fix())
    try
        fx = _fix_at(fix, i)
        o = state === nothing ? _solve_point(ws, pts[i], src, s, dev; fix = fx) :
                                _solve_point(ws, pts[i], src, s, dev, state[i]; fix = fx)
        out[i] = o.result
        state === nothing || (state[i] = PointState(o))
    catch err
        err isa InterruptException && rethrow()
        out[i] = _unsolved(eltype(out), s)
        state === nothing || (state[i] = _unsolved(eltype(state), s))
        _bulk_error!(errs, i, err)
    end
    return nothing
end

_unsolved(::Type{<:Result{F}}, s::Settings) where {F}     = Result{F}(s)
_unsolved(::Type{<:PointState{F}}, s::Settings) where {F} = PointState{F}(s)

# --- Float type of a point type; element types checked on the host (a mismatch would fail every point)
_pfloat(::Type{<:Point{F}}) where {F} = F
function _check_eltypes(out, state, pts, s::Settings)
    isconcretetype(eltype(pts)) || return nothing
    F = _pfloat(eltype(pts))
    R = typeof(Result{F}(s))
    eltype(out) === R || throw(ArgumentError("out must hold $R for these points and Settings, got $(eltype(out))"))
    S = typeof(PointState{F}(s))
    state === nothing || eltype(state) === S ||
        throw(ArgumentError("state must hold $S for these points and Settings, got $(eltype(state))"))
    return nothing
end

# --- Threaded only where the source is thread-safe and per-point cheap (tables)
_bulk_threaded(::TableSource)  = true
_bulk_threaded(::RecordSource) = false

_live_bulk_warn(::LiveSource) = @warn "solve_points! with a LiveSource solves the points one at a time (MAGEMin runs " *
    "each point's minimizations in parallel): ~0.1-0.3 s per point against ~0.1 ms in table mode. For bulk work use " *
    "TableSource(:default) or another generated set (list_tables())." maxlog = 1
_live_bulk_warn(::RecordSource) = nothing


# Errors
# ======================================================================================================

mutable struct _BulkErrors
    const lock::ReentrantLock
    count::Int                      # points that threw
    index::Int                      # lowest such point
    first::Any                      # its exception
end
_BulkErrors() = _BulkErrors(ReentrantLock(), 0, 0, nothing)

function _bulk_error!(e::_BulkErrors, i, err)
    lock(e.lock) do
        e.count += 1
        (e.first === nothing || i < e.index) && (e.index = i; e.first = err)
    end
    return nothing
end

function _bulk_report(e::_BulkErrors, n)
    e.count == 0 && return nothing
    @warn "solve_points!: $(e.count) of $n points threw and are reported NOT_SOLVED; first (point $(e.index)): " *
          sprint(showerror, e.first)
    return nothing
end
