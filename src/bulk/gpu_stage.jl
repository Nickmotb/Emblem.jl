# GPU bulk solves, host side: records, curves and P-T constants built on CPU threads (Float64), packed per
# point for the kernel (precision T). One corrected pass: the water curve at an estimate of the solid's
# Fe³⁺/ΣFe at the root. The same stage in a kernel, from the tables on the device, with the CPU's consistency
# passes: gpu_prepare.jl (this host stage serves the backends without Float64 and the sets a device cannot take).
# ======================================================================================================
# ======================================================================================================

# --- Implemented by the KernelAbstractions extension (loaded with any GPU backend package)
_gpu_bulk!(args...) = error("GPU bulk solves need KernelAbstractions: load the backend package (using Metal, CUDA or AMDGPU)")


# Conversions to the kernel precision (and back)
# ======================================================================================================

_to(::Type{T}, p::Point) where {T}          = Point{T}(p.P, p.T, p.phi, p.Oex, p.C, p.H, p.solid, p.melt)
_to(::Type{T}, c::PointConstants) where {T} = PointConstants{T}(ntuple(k -> getfield(c, k), Val(fieldcount(typeof(c))))...)
_to(::Type{T}, s::Settings) where {T}       = Settings{T,typeof(s.extras)}(ntuple(k -> getfield(s, k), Val(fieldcount(typeof(s))))...)
_to(::Type{T}, r::Result{F,NTuple{N,F}}) where {T,F,N} =
    Result{T,NTuple{N,T}}(ntuple(k -> getfield(r, k), Val(fieldcount(typeof(r))))...)
_to(::Type{T}, r::InnerResult) where {T}    = InnerResult{T}(ntuple(k -> getfield(r, k), Val(fieldcount(typeof(r))))...)


# Batch buffers
# ======================================================================================================

# --- water_pt's type (the batch's per-slot P-T laws)
const _WPT = typeof(water_pt(1.0, 1600.0))

"""
    GPUBatch{T,F,RT,FX}

Host buffers of one batch of points (slots), point-major, in the kernel precision `T`: inputs, outputs (with the
solid's Fe³⁺/ΣFe at the root) and, host only, what the solid's solubility at a_H2O = 1 needs at that Fe³⁺/ΣFe (the
finish computes it there, as the CPU path does). `F` is the points' float type, `RT` the kernel Result type, `FX` the
slots' `Fix` type (the call's modes, values in `T`). Where the device builds the curves itself (gpu_prepare.jl), the
host fills only the points as given (`raw`), the seeds and `R`, and reads `flag` and `csat` back.
"""
struct GPUBatch{T,F,RT,FX}
    # Slots
    idx::Vector{Int}                        # point index of each slot
    ok::Vector{Bool}                        # staged (false: the host stage threw)
    R::Vector{Float64}                      # Fe³⁺/ΣFe the slot's water curve was built at [-]
    oog::Vector{Bool}                       # (P, T) outside the table grid (set in the results on the host)
    # Kernel inputs
    pts::Vector{Point{T}}
    pcs::Vector{PointConstants{T}}
    fix::Vector{FX}                         # imposed intensives
    seedr::Vector{RT}                       # warm start (NOT_SOLVED: cold)
    seedi::Vector{InnerResult{T}}
    W::Matrix{T}                            # Fe curve: load [g O / g solid] (slot × node)
    Fv::Matrix{T}                           # Fe curve: log10 fO2
    M::Matrix{T}                            # Fe curve: metal mass fraction
    wfl::Vector{T}                          # Fe curve: all-metal load
    qfm::Vector{T}                          # Fe curve: QFM of the sb24 runs
    emog::Vector{T}                         # Fe curve: carbonate-graphite buffer of the solid (NaN: P-T EMOG)
    LA::Matrix{T}                           # water curve: ln a_H2O (slot × node, first nw used)
    LC::Matrix{T}                           # water curve: ln capacity [wt% H2O]
    nw::Vector{Int32}                       # water curve nodes
    # Kernel outputs
    res::Vector{RT}
    inn::Vector{InnerResult{T}}
    Rs::Vector{T}                           # solid Fe³⁺/ΣFe at the root (NaN unless converged)
    # Solubility at the root (host only): the record's (P, T), database, sb24 records, buffered-grid cell, P-T laws
    cP::Vector{Float64}
    cT::Vector{Float64}
    db::Vector{Symbol}
    DR::Matrix{NAMRecord{Float64}}          # sb24 records on the spec's Rw nodes (slot × node)
    ump::Vector{UMPoint{Float64}}           # buffered-grid cell of (P, T, basalt fraction) (wd < 1)
    wp::Vector{_WPT}                        # water_pt at (P, T), its laws in wpm
    wpm::Vector{UInt32}
    st::Vector{ExoStencil{Float64}}         # exotic stencil of the record (NOSTENCIL: none)
    wde::Vector{Float64}                    # its sb24 weight (deep_weight of the record)
    # Cold seed (unsolved placeholder)
    coldr::RT
    coldi::InnerResult{T}
    # Curves built on the device (gpu_prepare.jl): the points as given, each slot's state, its solubility at the root
    raw::Vector{Point{F}}
    flag::Vector{Int8}
    csat::Vector{Float64}
end

function GPUBatch(::Type{T}, ::Type{F}, sT::Settings, sp::TableSpec, B::Integer,
                  ::Type{FX} = _fix_type(T, Fix())) where {T,F,FX}
    nfe, nwm, nrw = length(sp.R), 3length(sp.cs.la) - 2, length(sp.Rw)   # water: ≤ 2 DHMS nodes per interval
    cold = PointState{T}(sT)
    RT   = typeof(cold.result)
    v(E) = Vector{E}(undef, B)
    m(E, k) = Matrix{E}(undef, B, k)
    z    = zero(T)
    return GPUBatch{T,F,RT,FX}(zeros(Int, B), falses(B), v(Float64), falses(B), v(Point{T}), v(PointConstants{T}),
                               fill(FX(z, z, z, z), B), fill(cold.result, B), fill(cold.inner, B), m(T, nfe), m(T, nfe),
                               m(T, nfe), v(T), v(T), v(T), m(T, nwm), m(T, nwm), zeros(Int32, B),
                               fill(cold.result, B), fill(cold.inner, B), fill(convert(T, NaN), B),
                               v(Float64), v(Float64), fill(:ume, B), fill(_NAM_NONE, B, nrw), v(UMPoint{Float64}), v(_WPT),
                               zeros(UInt32, B), fill(NOSTENCIL, B), v(Float64), cold.result, cold.inner,
                               v(Point{F}), zeros(Int8, B), v(Float64))
end

# ======================================================================================================
# Host stage
# ======================================================================================================

# --- Slot k ← point i with its imposed intensives fix: constants, record, curves at the estimated Fe³⁺/ΣFe (cold:
#     _R_stage; seeded: the previous step's), what the solubility at the root needs (sb24 records, buffered-grid cell,
#     P-T laws), the seed (a fixed fO2 is never seeded: one inner solve, as solve_at_fO2)
function _stage!(b::GPUBatch{T,F,RT,FX}, k, ws, i, p::Point, src::TableSource, s::Settings, prev,
                 fix::Fix = Fix()) where {T,F,RT,FX}
    _check_point_fix(p, s, fix)
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    seeded = !fO2_fixed(fix) && prev !== nothing && prev.result.status == CONVERGED
    rec = _record(ws, p, src)
    fe  = _fe_curve(ws, rec.scan)
    R   = seeded ? Float64(prev.R) : _R_stage(p, pc, s, cs, rec, fe, fix)
    R == cs.Rsol || (rec = _refresh(ws, rec, p, R, src))
    wc  = _water_curve(ws, nothing, rec, R, cs)
    length(fe.w) == size(b.W, 2) || throw(DimensionMismatch("Fe curve of $(length(fe.w)) nodes for $(size(b.W, 2)) slots"))
    b.idx[k], b.R[k], b.oog[k] = i, R, _out_of_grid(src, rec) | low
    b.pts[k], b.pcs[k], b.fix[k] = _to(T, p), _to(T, pc), convert(FX, fix)
    for j in eachindex(fe.w)
        b.W[k, j], b.Fv[k, j], b.M[k, j] = fe.w[j], fe.f[j], fe.metal[j]
    end
    b.wfl[k], b.qfm[k], b.emog[k] = fe.w_floor, fe.qfm, fe.emog
    n = length(wc.la)
    n <= size(b.LA, 2) || throw(DimensionMismatch("water curve of $n nodes for $(size(b.LA, 2)) slots"))
    b.nw[k] = n
    for j in 1:n
        b.LA[k, j], b.LC[k, j] = wc.la[j], wc.lC[j]
    end
    sp = src.ts.spec
    rec.deepR == sp.Rw || throw(DimensionMismatch("sb24 records off the set's Rw nodes"))
    b.cP[k], b.cT[k], b.db[k] = rec.P, rec.T, rec.db
    for j in eachindex(rec.deep)
        b.DR[k, j] = rec.deep[j]
    end
    b.st[k], b.wde[k] = _exo_stencil(src.ts, rec.p, rec.y), deep_weight(rec, cs)
    b.wde[k] < 1 && (b.ump[k] = _um_point(sp, rec.P, rec.T, rec.db, rec.p))
    b.wp[k]  = _water_pt(ws, rec.P, rec.T, laws_needed(rec, cs))       # the curve's laws (cached)
    b.wpm[k] = ws.wpm[]
    b.seedr[k], b.seedi[k] = seeded ? (_to(T, prev.result), _to(T, prev.inner)) : (b.coldr, b.coldi)
    b.ok[k] = true
    return nothing
end

# --- Solid Fe³⁺/ΣFe where the water curve of a cold single pass is built (the modes are compile-time): at an imposed
#     fO2, there (exact; Rsol within R_tol, as solve_at_fO2); with fO2 from fluid saturation (O opened), at EMOG,
#     where its root search starts; else at the iron-only root
function _R_stage(p::Point, pc, s::Settings, cs, rec::SolidRecord, fe, fix::Fix)
    if fO2_fixed(fix)
        f  = convert(float_type(p.P, p.Oex, pc.lnK[1], fix.logfO2), fix.logfO2)
        Rn = solid_R(rec.scan, SolidIronTerm(p, pc, s, fe), f)
        return cs.R_consistent && abs(Rn - cs.Rsol) > cs.R_tol ? Rn : oftype(Rn, cs.Rsol)
    elseif opened_budget(fix) === :O
        return solid_R(rec.scan, SolidIronTerm(p, pc, s, fe), pc.logfO2_EMOG)
    end
    return _R_guess(p, pc, s, rec, fe)
end

# --- Solid Fe³⁺/ΣFe at the iron-only root
_R_guess(p::Point, pc, s::Settings, rec::SolidRecord, fe) =
    (si = SolidIronTerm(p, pc, s, fe); solid_R(rec.scan, si, iron_root(p, pc, s, si, MeltIronTerm(p, pc, s))))


# Kernel side (generic: runs in the kernel, and on the host in tests)
# ======================================================================================================

# --- Slot k: its curves as views of the batch rows, terms with the slot's Fix (fix: one per slot; nothing: closed),
#     warm-form solve (a NOT_SOLVED seed starts cold) or, at an imposed fO2, one inner solve; with the solid's
#     Fe³⁺/ΣFe at the root (Rax: Fe scan nodes; NaN unless converged), where the host takes the solubility. Always the
#     plain profile tag GPUDevice(): one compiled lean tree for every backend and seed, one per set of Fix modes.
#     jm: the joined melt's memory of the batch, one place per slot (nothing: none); new = false: a later
#     consistency pass of the same point (the memory is kept, as between the CPU's passes)
@inline function _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix = nothing,
                             jm = nothing, new::Bool = true)
    p, pc, fe, tm = _slot_terms(k, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, new)
    o  = _slot_root(p, pc, s, tm, _fix(tm), (result = seedr[k], inner = seedi[k]))
    r  = o.result
    Rs = r.status == CONVERGED ? solid_R(Rax, fe.w, tm.iron_solid, r.logfO2) : convert(typeof(r.logfO2), NaN)
    return r, o.inner, Rs
end

# --- Slot k: point, constants, Fe curve and terms on the batch rows (checked on the host, _stage!). new: a new point;
#     else the same point goes on in a later kernel and the joined melt's memory is kept
@inline function _slot_terms(k, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, new::Bool)
    p, pc = pts[k], pcs[k]
    fe = SolidFeCurve(view(W, k, :), view(Fv, k, :), view(M, k, :), wfl[k], qfm[k], emog[k])
    m  = Int(nw[k])
    wc = SolidWaterCurve(view(LA, k, 1:m), view(LC, k, 1:m))
    return p, pc, fe, _point_terms(p, pc, s, fe, wc, _slot_fix(fix, k), _slot_memory(jm, k), new)
end

@inline _slot_fix(::Nothing, _) = Fix()
@inline _slot_fix(fix::AbstractVector{<:Fix}, k) = fix[k]

@inline _slot_memory(::Nothing, _) = nothing
@inline _slot_memory(jm::MeltMemory, k) = MeltMemory(jm, k)

# --- The slot's root (the branch is on the Fix type: compile-time)
@inline function _slot_root(p::Point, pc, s::Settings, tm, fx::Fix, seed)
    if fO2_fixed(fx)
        f = convert(float_type(p.P, p.Oex, pc.lnK[1], fx.logfO2), fx.logfO2)
        return _at_fO2(p, pc, s, tm, f, GPUDevice())
    end
    return solve_fO2(p, pc, s, tm, GPUDevice(), seed)
end


# Closed system in stages (kernel side: one kernel per stage in the extension, the points regrouped between them)
# ======================================================================================================

# --- What a slot needs next: nothing (done, or left by the joint solve), a run on 4 unknowns, a run on 11 (non-ideal
#     fluid); READY: its curves are built or rebuilt on the device and its solve is due (gpu_prepare.jl)
const GROUP_NONE, GROUP_PLAIN, GROUP_FLUID, GROUP_READY = Int8(0), Int8(1), Int8(2), Int8(3)

@inline _slot_group(j::JointRun, p::Point, s::Settings) =
    j.state != _RUNNING ? GROUP_NONE : j.fluid && !(p.P > s.fluid_Pmax) ? GROUP_FLUID : GROUP_PLAIN

# --- Whether a call's Fix is solved in stages (the closed system: the joint solve); other modes: _slot_solve
@inline _staged(::Type{<:Fix{T,M}}) where {T,M} = M === (false, :free, false, :free, :none)

# --- Slot k, start: terms, the iron-only root (or the seed), the pre-step there: the first run and its group
#     (new: as _slot_solve)
@inline function _slot_first(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm,
                             new::Bool = true)
    p, pc, _, tm = _slot_terms(k, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, new)
    T = float_type(p.P, p.Oex, pc.lnK[1])
    si, mi = tm.iron_solid, tm.iron_melt
    atol, xtol, lo, hi, hstep = _outer_tols(p, s, si, mi, T)
    seed   = (result = seedr[k], inner = seedi[k])
    f0, st = _start(seed, si, mi, convert(T, p.Oex), pc, lo, hi, atol, xtol, s, hstep, T)
    j = _joint_first(p, pc, s, tm, f0, st, CPUDevice())            # full profile: each stage builds on a device
    return j, _slot_group(j, p, s)
end

# --- Slot k, one run of the joint solve from j with the check after it: its next state and group
@inline function _slot_run(k, j::JointRun{T}, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm) where {T}
    p, pc, _, tm = _slot_terms(k, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, false)
    atol, _, lo, hi, _ = _outer_tols(p, s, tm.iron_solid, tm.iron_melt, T)
    j = _joint_next(p, pc, s, tm, convert(T, p.Oex), atol, lo, hi, j, CPUDevice())
    return j, _slot_group(j, p, s)
end

# --- Slot k, result of the converged j, with the solid's Fe³⁺/ΣFe at the root (as _slot_solve). Left by the joint
#     solve (the nested solve's points): DEFERRED
@inline function _slot_result(k, j::JointRun{T}, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix,
                              jm) where {T}
    j.state == _CONVERGED || return _with_status(Result{T}(s), DEFERRED), _blank(T), convert(T, NaN)
    p, pc, fe, tm = _slot_terms(k, pts, pcs, s, W, Fv, M, wfl, qfm, emog, LA, LC, nw, fix, jm, false)
    a = _joint_result(p, pc, s, tm, j)
    o = _root_result(p, pc, s, tm, a.f, a.r, a.r.iters, a.it, CONVERGED, GPUDevice())     # kernel-safe extras
    r = o.result
    return r, o.inner, r.status == CONVERGED ? solid_R(Rax, fe.w, tm.iron_solid, r.logfO2) : convert(T, NaN)
end

@inline _with_status(r::Result{F,E}, st::Status) where {F,E} =
    Result{F,E}(st, ntuple(i -> getfield(r, i + 1), Val(fieldcount(Result{F,E}) - 1))...)

# --- Statuses re-solved on the CPU (full profile, Float64): handed back, or not converged in the kernel precision
@inline _cpu_redo(st::Status) = st == DEFERRED || st == CLOSURE_FAILED || st == MAXITER_REACHED || st == BRACKET_FAILED


# Slots on CPU threads
# ======================================================================================================

# --- f(ws, k) for k in 1:n on one task per workspace, chunks taken from a shared counter
function _threaded!(f::G, n::Integer, wss) where {G}
    n > 0 || return nothing
    nt   = min(length(wss), n)
    ch   = clamp(n ÷ (8nt), 1, 64)
    next = Threads.Atomic{Int}(1)
    tasks = [Threads.@spawn(_slot_chunks!(f, wss[t], n, next, ch)) for t in 1:nt]
    foreach(wait, tasks)
    return nothing
end

function _slot_chunks!(f::G, ws, n, next, ch) where {G}
    while true
        k0 = Threads.atomic_add!(next, ch)
        k0 > n && return nothing
        for k in k0:min(k0 + ch - 1, n)
            f(ws, k)
        end
    end
end

# --- Host stage of slot k (point i); a throw marks the point unsolved and is recorded
function _stage_slot!(b::GPUBatch, k, ws, i, out, state, pts, src, s, errs, fix = Fix())
    try
        _stage!(b, k, ws, i, pts[i], src, s, state === nothing ? nothing : state[i], _fix_at(fix, i))
    catch err
        err isa InterruptException && rethrow()
        b.ok[k] = false
        out[i]  = _unsolved(eltype(out), s)
        state === nothing || (state[i] = _unsolved(eltype(state), s))
        _bulk_error!(errs, i, err)
    end
    return nothing
end

# --- Results of slot k in the points' precision, with the host-side fields: the solid's solubility at the root (when
#     converged) and out_of_grid among the extras `tags` (CPU re-solved slots are written by the re-solve instead)
function _write_slot!(out, state, b::GPUBatch{T,F}, k, tags::Tuple, ts::TableSet) where {T,F}
    i = b.idx[k]
    r = _to(F, b.res[k])
    r.status == CONVERGED && (r = _with_csat(r, _slot_csat(b, k, ts)))
    r = _set_extra(r, tags, Extra{:out_of_grid}(), b.oog[k])
    out[i] = r
    state === nothing || (state[i] = PointState(r, _to(F, b.inn[k]), b.R[k]))
    return nothing
end

# --- Solid solubility at a_H2O = 1 [wt%] at the slot's root Fe³⁺/ΣFe: top_capacity on the slot's sb24 records and
#     the buffered record at the top node there (as _csat_at_root on the CPU); laws beyond the stored ones evaluated
function _slot_csat(b::GPUBatch, k, ts::TableSet)
    sp, cs = ts.spec, ts.spec.cs
    R  = Float64(b.Rs[k])
    P, T, wd = b.cP[k], b.cT[k], b.wde[k]
    deep = view(b.DR, k, :)
    um = wd < 1 ? _um_node(ts, length(sp.la), merge(b.ump[k], _um_Ru(sp, R)), b.st[k]) : deep[1]
    need, m = slot_mask(um), b.wpm[k]
    wp = need & ~m == 0 ? b.wp[k] : water_pt(P, T, need | m)
    return top_capacity(P, wd, sp.Rw, deep, um, R, cs, wp)
end
