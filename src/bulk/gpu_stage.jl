# GPU bulk solves, host side: records, curves and P-T constants built on CPU threads (Float64), packed per
# point for the kernel (precision T). One corrected pass: the water curve at an estimate of the solid's
# Fe³⁺/ΣFe at the root.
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
slots' `Fix` type (the call's modes, values in `T`).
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
                               zeros(UInt32, B), fill(NOSTENCIL, B), v(Float64), cold.result, cold.inner)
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
#     jm: the joined melt's memory of the batch, one place per slot (nothing: none)
@inline function _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, fix = nothing, jm = nothing)
    p, pc = pts[k], pcs[k]
    fe = SolidFeCurve(view(W, k, :), view(Fv, k, :), view(M, k, :), wfl[k], qfm[k], emog[k])
    m  = Int(nw[k])
    wc = SolidWaterCurve(view(LA, k, 1:m), view(LC, k, 1:m))
    fx = _slot_fix(fix, k)
    tm = _point_terms(p, pc, s, fe, wc, fx, _slot_memory(jm, k))    # checked on the host (_stage!)
    o  = _slot_root(p, pc, s, tm, fx, (result = seedr[k], inner = seedi[k]))
    r  = o.result
    Rs = r.status == CONVERGED ? solid_R(Rax, fe.w, tm.iron_solid, r.logfO2) : convert(typeof(r.logfO2), NaN)
    return r, o.inner, Rs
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
