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
_to(::Type{T}, c::PointConstants) where {T} = PointConstants{T}(c.lnK, c.logfO2_EMOG, c.logB_melt, c.lnphi_H2O, c.dlnφ, c.dV)
_to(::Type{T}, s::Settings) where {T}       = Settings{T,typeof(s.extras)}(ntuple(k -> getfield(s, k), Val(fieldcount(typeof(s))))...)
_to(::Type{T}, r::Result{F,NTuple{N,F}}) where {T,F,N} =
    Result{T,NTuple{N,T}}(ntuple(k -> getfield(r, k), Val(fieldcount(typeof(r))))...)
_to(::Type{T}, r::InnerResult) where {T}    = InnerResult{T}(ntuple(k -> getfield(r, k), Val(fieldcount(typeof(r))))...)


# Batch buffers
# ======================================================================================================

"""
    GPUBatch{T,F,RT}

Host buffers of one batch of points (slots), point-major, in the kernel precision `T`: inputs, the per-slot
solubility table over Fe³⁺/ΣFe and the outputs. `F` is the points' float type, `RT` the kernel Result type.
"""
struct GPUBatch{T,F,RT}
    # Slots
    idx::Vector{Int}                        # point index of each slot
    ok::Vector{Bool}                        # staged (false: the host stage threw)
    R::Vector{Float64}                      # Fe³⁺/ΣFe the slot's water curve was built at [-]
    oog::Vector{Bool}                       # (P, T) outside the table grid (set in the results on the host)
    # Kernel inputs
    pts::Vector{Point{T}}
    pcs::Vector{PointConstants{T}}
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
    CT::Matrix{T}                           # solubility at a_H2O = 1 on the Fe³⁺/ΣFe nodes [wt% H2O] (slot × node)
    # Kernel outputs
    res::Vector{RT}
    inn::Vector{InnerResult{T}}
    # Cold seed (unsolved placeholder)
    coldr::RT
    coldi::InnerResult{T}
end

function GPUBatch(::Type{T}, ::Type{F}, sT::Settings, sp::TableSpec, B::Integer) where {T,F}
    nfe, nwm, nc = length(sp.R), 3length(sp.cs.la) - 2, length(csat_nodes(sp))   # water: ≤ 2 DHMS nodes per interval
    cold = PointState{T}(sT)
    RT   = typeof(cold.result)
    v(E) = Vector{E}(undef, B)
    m(E, k) = Matrix{E}(undef, B, k)
    return GPUBatch{T,F,RT}(zeros(Int, B), falses(B), v(Float64), falses(B), v(Point{T}), v(PointConstants{T}),
                            fill(cold.result, B), fill(cold.inner, B), m(T, nfe), m(T, nfe), m(T, nfe), v(T), v(T), v(T),
                            m(T, nwm), m(T, nwm), zeros(Int32, B), m(T, nc), fill(cold.result, B), fill(cold.inner, B),
                            cold.result, cold.inner)
end

# --- Fe³⁺/ΣFe nodes of the solubility table: those of the sb24 and buffered records (exact there, and
#     linear in the buffered part between them; flat outside, where both records are clamped)
#     gaps over hmax subdivided (the sb24 capacity bends inside the wide metal-bearing interval)
function csat_nodes(sp::TableSpec; hmax = 0.2)
    R = sort!(vcat(sp.Rw, sp.Ru))
    out = [R[1]]
    for x in R[2:end]
        x0, gap = out[end], x - out[end]
        gap > 1e-9 || continue                                  # same node (e.g. Rmax in both)
        n = ceil(Int, gap / hmax)
        for q in 1:n-1
            push!(out, x0 + gap * q / n)
        end
        push!(out, x)                                           # the record node itself, exactly
    end
    return out
end


# Host stage
# ======================================================================================================

# --- Slot k ← point i: constants, record, curves at the estimated Fe³⁺/ΣFe (cold: iron-only root; seeded: the
#     previous step's), the solubility table, the seed
function _stage!(b::GPUBatch{T}, k, ws, i, p::Point, src::TableSource, s::Settings, prev, nodes) where {T}
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    seeded = prev !== nothing && prev.result.status == CONVERGED
    rec = _record(ws, p, src)
    fe  = _fe_curve(ws, rec.scan)
    R   = seeded ? Float64(prev.R) : _R_guess(p, pc, s, rec, fe)
    R == cs.Rsol || (rec = _refresh(ws, rec, p, R, src))
    wc  = _water_curve(ws, nothing, rec, R, cs)
    length(fe.w) == size(b.W, 2) || throw(DimensionMismatch("Fe curve of $(length(fe.w)) nodes for $(size(b.W, 2)) slots"))
    b.idx[k], b.R[k], b.oog[k] = i, R, _out_of_grid(src, rec)
    b.pts[k], b.pcs[k] = _to(T, p), _to(T, pc)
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
    wp = _water_pt(ws, rec.P, rec.T)
    for (j, Rj) in enumerate(nodes)
        b.CT[k, j] = top_capacity(rec, _um_top(ws, rec, p, Rj, src), Rj, cs, wp)
    end
    b.seedr[k], b.seedi[k] = seeded ? (_to(T, prev.result), _to(T, prev.inner)) : (b.coldr, b.coldi)
    b.ok[k] = true
    return nothing
end

# --- Solid Fe³⁺/ΣFe at the iron-only root: where the water curve of a cold single pass is built
_R_guess(p::Point, pc, s::Settings, rec::SolidRecord, fe) =
    (si = SolidIronTerm(p, pc, s, fe); solid_R(rec.scan, si, iron_root(p, pc, s, si, MeltIronTerm(p, pc, s))))


# Kernel side (generic: runs in the kernel, and on the host in tests)
# ======================================================================================================

# --- Slot k: its curves as views of the batch rows, terms, warm-form solve (a NOT_SOLVED seed starts cold), the
#     solubility at the solid's Fe³⁺/ΣFe at the root from the slot's table. Always the plain profile tag
#     GPUDevice(): one compiled lean tree for every backend and seed
@inline function _slot_solve(k, pts, pcs, s, seedr, seedi, W, Fv, M, wfl, qfm, emog, LA, LC, nw, Rax, RC, CT)
    p, pc = pts[k], pcs[k]
    fe = SolidFeCurve(view(W, k, :), view(Fv, k, :), view(M, k, :), wfl[k], qfm[k], emog[k])
    m  = Int(nw[k])
    wc = SolidWaterCurve(view(LA, k, 1:m), view(LC, k, 1:m))
    tm = point_terms(p, pc, s, fe, wc)
    o  = solve_fO2(p, pc, s, tm, GPUDevice(), (result = seedr[k], inner = seedi[k]))
    return _csat_lookup(o.result, Rax, fe.w, tm.iron_solid, RC, view(CT, k, :)), o.inner
end

# --- Result with the solubility at the solid's Fe³⁺/ΣFe at the root, from the slot's table (Rax: Fe scan nodes,
#     wn: its loads, RC/CT: the table's nodes and values)
@inline function _csat_lookup(r::Result, Rax, wn, si::SolidIronTerm, RC, CT)
    r.status == CONVERGED || return r
    return _with_csat(r, _interp(RC, CT, solid_R(Rax, wn, si, r.logfO2)))
end

# --- Piecewise linear, clamped to the end values
@inline function _interp(xs, ys, x)
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    k = searchsortedlast(xs, x)
    return ys[k] + (ys[k+1] - ys[k]) * (x - xs[k]) / (xs[k+1] - xs[k])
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
function _stage_slot!(b::GPUBatch, k, ws, i, out, state, pts, src, s, errs, nodes)
    try
        _stage!(b, k, ws, i, pts[i], src, s, state === nothing ? nothing : state[i], nodes)
    catch err
        err isa InterruptException && rethrow()
        b.ok[k] = false
        out[i]  = _unsolved(eltype(out), s)
        state === nothing || (state[i] = _unsolved(eltype(state), s))
        _bulk_error!(errs, i, err)
    end
    return nothing
end

# --- Results of slot k in the points' precision, with the host-side fields (out_of_grid) among the extras `tags`
#     (CPU re-solved slots are written by the re-solve instead)
function _write_slot!(out, state, b::GPUBatch{T,F}, k, tags::Tuple) where {T,F}
    i = b.idx[k]
    r = _set_extra(_to(F, b.res[k]), tags, Extra{:out_of_grid}(), b.oog[k])
    out[i] = r
    state === nothing || (state[i] = PointState(r, _to(F, b.inn[k]), b.R[k]))
    return nothing
end
