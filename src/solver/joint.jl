# Joint solver: log10 fO2 with the inner unknowns in one Newton (closed system, full profile).
#   Unknowns  w = (x − xcap, y − ycap, u, f), plus the ln φ with a non-ideal fluid   (x, y from their caps: a box free of f)
#   Residuals F_C, F_H, ln S (u without fluid), the oxygen misfit D_O − Oex (linear near the root, logarithmic far), ln φ − ZD09
#   Started from the pre-step at the iron-only fO2; what it does not close is left to the nested solve (outer_fO2.jl).
# ======================================================================================================
# ======================================================================================================

const PROBE_TOL  = 1e-3             # closure of the starting pre-step: a start and a fluid verdict, not an answer
const PROBE_PTOL = 1e-2             # its ln φ
const VANISH_DROP = 5.0             # ln n lost from the start by a fluid under saturation: taken as vanishing (first run)
const OXYGEN_LINEAR = 0.1           # share of the point's redox capacity (C + H + iron) up to which the oxygen row is linear
const NJ = 4 + N_SPECIES            # unknowns with a non-ideal fluid


# Residual
# ======================================================================================================

# --- Residual in w for one point; lnφ: the held ln φ (where they are not unknowns)
struct _ResJ{P,C,S,M,T,L,D}
    p::P
    pc::C
    s::S
    tm::M
    Oex::T
    ref::T                          # unit of the oxygen row: between the scale of its tolerance and lin (a row in units of
                                    #   its tolerance outweighs all others in the merit, and the run stalls on it)
    lin::T                          # oxygen misfit up to which its row is linear (a log row from the start overshoots)
    fluid::Bool
    lnφ::L
    d0::D                           # ZD09 root density guess (plain; warm volume root)
end

# --- The trial at w's fO2 with the rows both forms share: F_C, F_H, S and the fluid fractions, the oxygen row; after them
#     what the Jacobian by structure reads besides: D_C, D_H and the oxygen misfit q in units of lin
@inline function _joint_rows(R::_ResJ, w, n, lnφ)
    tr   = InnerTrial(R.p, R.pc, R.s, R.tm, w[4])
    x, y = w[1] + tr.hi[1], w[2] + tr.ycap
    DC, DH, S, X, m = _held(tr, R.tm, x, y, n, lnφ)
    FC, FH = _closures(tr, x, y, DC, DH)
    Ocb  = tr.hasC ? oxygen(R.tm.C_solid, x, tr.f) + zero(DC) : zero(DC)
    q    = (sum(values(_oxygen_hosts(tr, R.tm, x, y, n, X, m, Ocb))) - R.Oex) / R.lin
    return tr, FC, FH, S, X, R.lin / R.ref * asinh(q), DC, DH, q               # the row: (D_O − Oex) / ref where small
end

# --- w = (x − xcap, y − ycap, u, f) at the held ln φ: no fluid, or an ideal one
@inline function (R::_ResJ)(w::SVector{4})
    _, FC, FH, S, _, FO = _joint_rows(R, w, R.fluid ? exp(w[3]) : zero(w[3]), R.lnφ)
    return SVector(promote(FC, FH, R.fluid ? log(S) : w[3], FO)...)
end

# --- Split w = (x − xcap, y − ycap, u, f, ln φ₁…₇)
@inline _jhead(w) = SVector(w[1], w[2], w[3], w[4])
@inline _jφ(w)    = SVector(ntuple(i -> w[4+i], Val(N_SPECIES)))

# --- w = (x − xcap, y − ycap, u, f, ln φ₁…₇): a non-ideal fluid
@inline function (R::_ResJ)(w::SVector)
    lnφ = _jφ(w)
    tr, FC, FH, S, X, FO = _joint_rows(R, w, exp(w[3]), lnφ)
    lp  = _fluid_lnφ(tr, X ./ S, R.d0).lnφ
    Rφ  = ntuple(i -> tr.on[i] ? lnφ[i] - lp[i] : lnφ[i], Val(N_SPECIES))
    return SVector(promote(FC, FH, log(S), FO, Rφ...)...)
end

# --- Value and Jacobian of the non-ideal fluid's system by its structure: equal to one dual pass over its 11 unknowns,
#     cheaper. The ln φ enter through X_i = exp(… − ln φ_i) alone, so only (x, y, u, f) carry derivatives through the hosts;
#     the ln φ columns are closed forms, ∂/∂ln φ_j = −X_j ∂/∂X_j; ZD09's derivatives in the composition c = X / S, from a
#     pass of its own, are chained to both
function _valjac(R::_ResJ, w::SVector{NJ,T}) where {T}
    v   = ForwardDiff.value
    lnφ = _jφ(w)
    d   = _seed(_jhead(w))
    tr, FC, FH, S, X, FO, DC, DH, q = _joint_rows(R, d, exp(d[3]), lnφ)
    r   = SVector(FC, FH, log(S), FO)
    Xv  = map(v, X)
    c   = Xv ./ v(S)
    n   = exp(w[3])
    # F_C, F_H, ln S and the oxygen row against the ln φ
    kC  = tr.hasC ? -n / v(DC) : zero(T)
    kH  = tr.hasH ? -2n / v(DH) : zero(T)
    kO  = -convert(T, ATOMIC_MASS.O) * n / (R.ref * sqrt(1 + v(q)^2))
    ν(a) = SVector{N_SPECIES,T}(a) .* Xv
    B   = transpose(hcat(kC .* ν(NU_C), kH .* ν(NU_H2), -c, kO .* ν(NU_EXO)))
    # The fluid model's rows, ln φ_i − ZD09_i(c): c moves with (x, y, f) and with the ln φ
    G, Gc = _valjac(a -> zd09(a, v(tr.Pbar), v(tr.T), R.d0).lnφ, c)
    on  = SVector{N_SPECIES,Bool}(tr.on)
    I7  = one(SMatrix{N_SPECIES,N_SPECIES,T})
    dc  = (_jac(X, Val(4)) - c * _jac(SVector(S), Val(4))) / v(S)
    E   = I7 + (Gc .- Gc * c) .* transpose(c)                   # δ_ij + c_j (∂G_i/∂c_j − Σ_k c_k ∂G_i/∂c_k)
    Fφ  = ifelse.(on, lnφ .- G .- map(v, tr.dlnφ), lnφ)
    return vcat(map(v, r), Fφ), vcat(hcat(_jac(r, Val(4)), B), hcat(ifelse.(on, -(Gc * dc), zero(T)), ifelse.(on, E, I7)))
end

# --- Closures to tol, oxygen to otol, ln φ rows (if any) to ptol
@inline _joint_done(F, tol, otol, ptol) =
    max(abs(F[1]), abs(F[2]), abs(F[3])) <= tol && abs(F[4]) <= otol && all(i -> abs(F[i]) <= ptol, 5:length(F))


# Loop
# ======================================================================================================

# --- Trust-region Newton on R from w in its box. _VANISHED: the fluid is running out (S < 1 with u at its floor; early:
#     already VANISH_DROP below its start). A verdict to check, not an answer: the no-fluid run and its S follow (_joint)
function _joint_newton(R::_ResJ, w::SVector{N,T}, lo, hi, s::Settings, tol, otol, ptol, early::Bool) where {N,T}
    Δ    = convert(T, s.tr_radius)
    F, J = _valjac(R, w)
    it   = 0
    uv   = early ? max(lo[3], w[3] - convert(T, VANISH_DROP)) : lo[3]
    while it < 2s.inner_maxiter
        _joint_done(F, tol, otol, ptol) && return (w = w, it = it, state = _CONVERGED)
        R.fluid && w[3] <= uv && F[3] < 0 && return (w = w, it = it, state = _VANISHED)
        it += 1
        wt, st, pred, act, Ft, Jt = _tr_trial(R, F, J, w, lo, hi, Δ)
        if pred > 0 && act > pred / 10_000
            w, F, J, Δ = wt, Ft, Jt, _tr_radius(Δ, st, pred, act, 2s.tr_radius)
        else
            Δ = _norm(st) / 2                                  # halved: a quarter takes many steps to grow back
            Δ > eps(T) || break
        end
    end
    return (w = w, it = it, state = _FAILED)
end

# --- One run from w = (x − xcap, y − ycap, u, f) at lnφ in the box (lo, hi): the ln φ join the unknowns with a non-ideal fluid
@inline function _joint_run(p::Point, pc::PointConstants, s::Settings, tm, Oex::T, ref, lin, fluid::Bool, w::SVector{4,T}, lnφ,
                            lo, hi, tol, otol, ptol, early::Bool) where {T}
    tr = InnerTrial(p, pc, s, tm, w[4])
    if fluid && !tr.deep
        inf = SVector(ntuple(_ -> convert(T, Inf), Val(N_SPECIES)))
        R   = _ResJ(p, pc, s, tm, Oex, ref, lin, true, lnφ, _dstart(tr, SVector(w[1] + tr.hi[1], w[2] + tr.ycap, w[3]), lnφ))
        q   = _joint_newton(R, SVector(w..., lnφ...), SVector(lo..., (-inf)...), SVector(hi..., inf...), s, tol, otol, ptol, early)
        return (w = _jhead(q.w), lnφ = _jφ(q.w), it = q.it, state = q.state)
    end
    q = _joint_newton(_ResJ(p, pc, s, tm, Oex, ref, lin, fluid, lnφ, nothing), w, lo, hi, s, tol, otol, ptol, early)
    return (w = q.w, lnφ = lnφ, it = q.it, state = q.state)
end


# Driver
# ======================================================================================================

# --- The start at the trial: its pre-step, closed loosely; a fluid it expects starts one below its cap. A pre-step that
#     does not close leaves the cold start, without fluid
function _probe(tr::InnerTrial{F}, tm, s::Settings, dev::Device) where {F}
    x0, y0 = _cold_start(tr)
    φ0 = zero(SVector{N_SPECIES,F})
    p  = _prestep(tr, tm, s, x0, y0, φ0, 0, tol_for(PROBE_TOL, F), tol_for(PROBE_PTOL, F), dev, Val(true))
    p.done || return _assemble(tr, p.z, p.lnφ, true, p.it, _CONVERGED, false, false, false, false)
    (p.r.converged || p.r.hfloor || p.r.deferred) && return p.r
    return _assemble(tr, SVector(x0, y0, zero(F)), φ0, false, p.it, _CONVERGED, false, false, false, false)
end

# --- A point of the joint solve between its runs: where the next run starts (_RUNNING), the answer (_CONVERGED), or not
#     closed here (_FAILED). Plain data: a device keeps one per point between kernels
struct JointRun{T}
    w::SVector{4,T}                 # x − xcap, y − ycap, u, f
    lnφ::SVector{N_SPECIES,T}
    it::Int32                       # joint iterations so far
    it0::Int32                      # iterations of the start (the pre-step's, or the seed's)
    runs::Int8                      # runs done
    fluid::Bool                     # system of the next run (of the answer, once converged)
    state::Int8                     # _RUNNING, _CONVERGED or _FAILED
end

@inline _joint_left(::Type{T}) where {T} =
    JointRun{T}(zero(SVector{4,T}), zero(SVector{N_SPECIES,T}), Int32(0), Int32(0), Int8(0), false, _FAILED)

# --- Start of the first run at f0: the pre-step there (st: a previous solve of the point, if warm), which says whether
#     there is a fluid
function _joint_first(p::Point, pc::PointConstants, s::Settings, tm, f0::T, st, dev::Device) where {T}
    tr = InnerTrial(p, pc, s, tm, f0)
    (aC_fixed(tr) || fH2_fixed(tr) || n_fixed(tr) || fluid_off(tr) || !(tr.hasC || tr.hasH)) && return _joint_left(T)
    r  = st.warm ? st.r : _probe(tr, tm, s, dev)
    (r.converged && !r.hfloor && !r.deferred) || return _joint_left(T)
    nz    = zero(T)
    fluid = r.n > 0
    w     = SVector((tr.hasC ? r.x : nz) - tr.hi[1], (tr.hasH ? r.y : nz) - tr.ycap, fluid ? r.u : nz, f0)
    return JointRun{T}(w, r.lnφ, Int32(0), r.iters, Int8(0), fluid, _RUNNING)
end

# --- One run from j and the check after it: done, or a run in the other regime (the fluid vanished; no fluid but
#     supersaturated, or stopped at a_H2O = 1 with hydrogen in excess; three runs at most), or not closed here
function _joint_next(p::Point, pc::PointConstants, s::Settings, tm, Oex::T, atol, flo, fhi, j::JointRun{T},
                     dev::Device) where {T}
    tol, ptol = tol_for(s.inner_tol, T), tol_for(s.phi_tol, T)
    lin   = convert(T, OXYGEN_LINEAR) * (p.C + p.H + _iron_capacity(tm.iron_solid, tm.iron_melt))
    ref   = sqrt(lin * atol / tol_for(s.tol, T))             # geometric mean of the tolerance's scale and the linear range
    nz    = zero(T)
    fluid = j.fluid
    early = j.runs == 0                                      # a fluid may vanish early in the first run only
    tr = InnerTrial(p, pc, s, tm, j.w[4])
    lo = SVector{4,T}(tr.lo[1] - tr.hi[1], tr.lo[2] - tr.ycap, fluid ? tr.lo[3] : nz, flo)
    hi = SVector{4,T}(nz, (fluid ? tr.hi[2] : tr.ycap) - tr.ycap, fluid ? tr.hi[3] : nz, fhi)
    q  = _joint_run(p, pc, s, tm, Oex, ref, lin, fluid, j.w, j.lnφ, lo, hi, tol, atol / ref, ptol, early)
    w, lnφ   = q.w, q.lnφ
    it, runs = j.it + Int32(q.it), j.runs + Int8(1)
    left = JointRun{T}(w, lnφ, it, j.it0, runs, fluid, _FAILED)
    tr = InnerTrial(p, pc, s, tm, w[4])
    if fluid
        q.state == _CONVERGED && return JointRun{T}(w, lnφ, it, j.it0, runs, true, _CONVERGED)
        (q.state == _VANISHED && runs < 3) || return left
        return JointRun{T}(SVector(w[1], w[2], nz, w[4]), lnφ, it, j.it0, runs, false, _RUNNING)
    end
    capped = tr.hasH && w[2] >= -64eps(T) * (1 + abs(tr.ycap))
    q.state == _CONVERGED || capped || return left
    z = SVector(w[1] + tr.hi[1], w[2] + tr.ycap, w[3])
    φ = _phi_fixed(tr, z, lnφ, s, ptol, dev)
    q.state == _CONVERGED && sum(species(tr, z[1], z[2], φ.lnφ)) <= 1 &&
        return JointRun{T}(w, φ.lnφ, it, j.it0, runs, false, φ.ok ? _CONVERGED : _FAILED)
    runs < 3 || return left
    return JointRun{T}(SVector(w[1], w[2], tr.hi[3] - 1, w[4]), φ.lnφ, it, j.it0, runs, true, _RUNNING)
end

# --- The answer of a converged j: log10 fO2, the inner state there, the joint iterations
function _joint_result(p::Point, pc::PointConstants, s::Settings, tm, j::JointRun)
    w  = j.w
    tr = InnerTrial(p, pc, s, tm, w[4])
    z  = SVector(w[1] + tr.hi[1], w[2] + tr.ycap, w[3])
    r  = _finish(tr, tm, z, j.lnφ, j.fluid, Int(j.it0) + Int(j.it), _CONVERGED, j.fluid && !tr.deep, false, false)
    return (f = w[4], r = r, it = Int(j.it))
end

# --- log10 fO2 and the inner state of the point, from f0: the runs in turn. nothing: not closed here
function _joint(p::Point, pc::PointConstants, s::Settings, tm, Oex::T, atol, flo, fhi, f0::T, st, dev::Device) where {T}
    j = _joint_first(p, pc, s, tm, f0, st, dev)
    while j.state == _RUNNING
        j = _joint_next(p, pc, s, tm, Oex, atol, flo, fhi, j, dev)
    end
    return j.state == _CONVERGED ? _joint_result(p, pc, s, tm, j) : nothing
end
