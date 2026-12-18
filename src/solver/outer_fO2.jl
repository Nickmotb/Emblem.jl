# Outer solver: Retrieve the log10 fO2 to satisfy the demand in oxygen by all sink/source terms.
#   Joint Newton with the inner unknowns first (joint.jl); what it leaves, and open systems, differentiated inputs and the
#   lean profile: bracketed Newton(default)–Illinois(fallback) solve with inner warm start.
# ======================================================================================================
# ======================================================================================================

struct OuterTag end

# --- Nesting order of the solver's dual tags (OuterTag, InnerTag) against any other: ForwardDiff orders tags by a
#     counter assigned when each is first compiled, so a caller's tag compiled after the solver's would end up outside
#     the solver's duals. A solver tag is always built over the number type it differentiates, so its duals wrap any
#     tag in that type: a caller's (inputs) always, the other solver tag when built over it; else the counter
const _SolverTag = Union{OuterTag,InnerTag}

# --- Whether the dual type V carries tag type A at any depth
function _carries_tag(A, V)
    while V <: ForwardDiff.Dual
        V.parameters[1] === A && return true
        V = V.parameters[2]
    end
    return false
end

# --- A ≺ B (B's duals outside A's)
@generated function _solver_before(::Type{A}, ::Type{B}) where {A,B}
    _carries_tag(A, B.parameters[2]) && return :(true)
    _carries_tag(B, A.parameters[2]) && return :(false)
    A.parameters[1] <: _SolverTag && !(B.parameters[1] <: _SolverTag) && return :(false)
    B.parameters[1] <: _SolverTag && !(A.parameters[1] <: _SolverTag) && return :(true)
    return :(ForwardDiff.tagcount($A) < ForwardDiff.tagcount($B))
end

@inline ForwardDiff.:≺(A::Type{ForwardDiff.Tag{F1,V1}}, B::Type{ForwardDiff.Tag{F2,V2}}) where {F1,V1,F2<:_SolverTag,V2} =
    _solver_before(A, B)
@inline ForwardDiff.:≺(A::Type{ForwardDiff.Tag{F1,V1}}, B::Type{ForwardDiff.Tag{F2,V2}}) where {F1<:_SolverTag,V1,F2,V2} =
    _solver_before(A, B)
@inline ForwardDiff.:≺(A::Type{ForwardDiff.Tag{F1,V1}}, B::Type{ForwardDiff.Tag{F2,V2}}) where {F1<:_SolverTag,V1,F2<:_SolverTag,V2} =
    _solver_before(A, B)


# Bracketed Newton
# ======================================================================================================

# --- Root of an increasing g on [lo, hi]; g(x, st) -> (value, st), _slope(g, x, st) -> slope (on demand).
function _bnewton(g::G, st, lo::T, hi::T, x0::T, atol, xtol, maxit::Int, hstep, newton::Bool, ftol = zero(T)) where {G,T}
    x = clamp(x0, lo, hi)
    st0 = st
    Fx, st = g(x, st0)
    it    = 1
    # First trial failed (no closure there, e.g. a saturated fluid impossible at x0): step away from it on both
    # sides, widening (±hstep/4 … ±2hstep), before giving up. Closed system, 20 000 synthetic points: +62 converged,
    # all at the first pair; imposed a_C needs the wider steps (roots ~3 log units off the iron-only start)
    k = 0
    x1, F1, st1 = x, Fx, st
    while !isfinite(Fx) && k < 8 && it < maxit
        k += 1
        d  = hstep / 4 * 2^((k - 1) ÷ 2)
        x  = clamp(x0 + (isodd(k) ? -d : d), lo, hi)
        Fx, st = g(x, st0)
        it += 1
    end
    isfinite(Fx) || ((x, Fx, st) = (x1, F1, st1))                # none closed: report the first trial
    flo, fhi     = zero(Fx), zero(Fx)
    haslo, hashi = false, false
    side  = 0
    dx1   = hi - lo                                             # last step and the one before (rtsafe)
    dx2   = dx1
    xp, Fp = x, Fx
    conv  = false
    while isfinite(Fx)
        abs(Fx) <= atol && (conv = true; break)
        # Bracket update on the sign (Illinois: halve the end kept twice in a row)
        if Fx < 0
            lo, flo, haslo = x, Fx, true
            side == -1 && (fhi /= 2)
            side = -1
        else
            hi, fhi, hashi = x, Fx, true
            side == 1 && (flo /= 2)
            side = 1
        end
        (it >= maxit || hi - lo <= xtol * max(one(x), abs(x))) && break
        # Newton if inside, not too long, and under half the step before last (no ping-pong).
        # Slope: secant of the last two iterates once there are two (corrects an approximate slope); the analytic
        # one (an inner Jacobian solve) only without a usable secant
        sl = it > 1 ? (Fx - Fp) / (x - xp) : oftype(Fx, NaN)
        (isfinite(sl) && sl > 0) || (sl = _slope(g, x, st))
        xn = x - Fx / sl
        # Converged in x: the next Newton step is below ftol, in the fast regime (|F| fell 10x on the last step)
        newton && it > 1 && abs(xn - x) <= ftol && 10abs(Fx) < abs(Fp) && (conv = true; break)
        both = haslo && hashi
        # No bracket and the last step cut |F| by less than 4x (Newton creeping up an exponential-like demand):
        # double the step to reach the bracket sooner
        !both && newton && it > 1 && signbit(Fx) == signbit(Fp) && 4abs(Fx) > abs(Fp) && (xn = x + 2(xn - x))
        ok = newton && isfinite(xn) && lo < xn < hi && abs(xn - x) <= hstep && (!both || 2abs(xn - x) <= abs(dx2))
        if !ok
            if both                                             # Illinois; bisection if Newton stalled
                xn = newton ? (lo + hi) / 2 : (lo * fhi - hi * flo) / (fhi - flo)
                (isfinite(xn) && lo < xn < hi) || (xn = (lo + hi) / 2)
            elseif newton && isfinite(xn) && sl > 0             # no bracket yet: Newton, capped at hstep
                xn = clamp(x + clamp(xn - x, -hstep, hstep), lo, hi)
            elseif hashi                                        # lower end unevaluated: step down
                xn = hi - lo <= hstep ? lo : hi - hstep
            else                                                # upper end unevaluated: step up
                xn = hi - lo <= hstep ? hi : lo + hstep
            end
        end
        dx2, dx1 = dx1, xn - x
        xp, Fp, sp = x, Fx, st
        x = xn
        Fx, st = g(x, sp)
        it += 1
        # Trial failed (non-finite, e.g. deferred by the lean profile): back off halfway to the last good one
        nb = 0
        while !isfinite(Fx) && nb < 4 && it < maxit
            nb += 1
            x  = (x + xp) / 2
            dx1 = x - xp
            Fx, st = g(x, sp)
            it += 1
        end
    end
    return (x = x, F = Fx, st = st, it = it, converged = conv)
end

# --- Value and slope of h at f, one OuterTag dual pass
@inline function _valder(h::H, f::T) where {H,T}
    Tg = typeof(ForwardDiff.Tag(OuterTag(), T))
    v  = h(ForwardDiff.Dual{Tg}(f, one(T)))
    return ForwardDiff.value(v), ForwardDiff.partials(v, 1)
end


# Residuals
# ======================================================================================================

# --- Iron terms alone against the budget (closed form: the start of the outer solve)
struct _IronG{A,B,T}
    si::A
    mi::B
    Oex::T
end

@inline (g::_IronG)(f) = oxygen(g.si, f) + oxygen(g.mi, f) - g.Oex

@inline (g::_IronG)(f, st) = (first(_valder(g, f)), st)
@inline _slope(g::_IronG, f, st) = last(_valder(g, f))

# --- Full residual: inner solve at f (warm from the last trial) and the demand; its slope on demand
struct _OuterG{P,C,S,M,T,D<:Device}
    p::P
    pc::C
    s::S
    tm::M
    Oex::T
    warm::Bool
    dev::D
end

function (g::_OuterG)(f, st)
    tr = InnerTrial(g.p, g.pc, g.s, g.tm, f)
    r  = g.warm && st.warm ? solve_inner(tr, g.tm, g.s, _predicted(st, f), g.dev) : solve_inner(tr, g.tm, g.s, g.dev)
    st = (r = r, warm = true, iters = st.iters + r.iters, f = f, rprev = st.r, fprev = st.f)
    # Inner not closed (or deferred): NaN, _bnewton backs off towards the last good trial
    (r.deferred || !r.converged) && return oftype(f, NaN), st
    return oxygen_demand(tr, g.tm, r) - g.Oex, st
end

_slope(g::_OuterG, f, st) = last(_demand_slope(g, f, st.r))

# --- Warm start of the trial at f: the last inner result moved along the secant of the last two in f, when both
#     converged in the same regime (fluid or none, no hydrogen floor); the inner solve clamps it into its box
@inline function _predicted(st, f::T) where {T}
    a, b = st.rprev, st.r
    df   = st.f - st.fprev
    same = a.converged && b.converged && !a.hfloor && !b.hfloor && (a.n > 0) == (b.n > 0)
    (same && isfinite(df) && !iszero(df)) || return b
    t  = (f - st.f) / df
    ex(u, v) = isfinite(u) && isfinite(v) ? v + (v - u) * t : v
    return InnerResult{T}(ex(a.x, b.x), ex(a.y, b.y), ex(a.u, b.u), b.n, b.X, b.lnφ, b.iters, b.converged,
                          b.escalated, b.fallback, b.hfloor, b.deferred)
end

# --- D_O and dD_O/df at the inner result. dz/df = −J⁻¹ ∂F/∂f from the 3×3 lagged Jacobian. The outer secant corrects the slope.
function _demand_slope(g::_OuterG, f::T, r::InnerResult{T}, exact::Bool = false) where {T}
    Tg  = typeof(ForwardDiff.Tag(OuterTag(), T))
    fd  = ForwardDiff.Dual{Tg}(f, one(T))
    D   = typeof(fd)
    trd = InnerTrial(g.p, g.pc, g.s, g.tm, fd)
    fl  = r.n > 0
    z   = SVector{3,D}(trd.hasC ? r.x : zero(T), trd.hasH ? r.y : zero(T), fl ? r.u : zero(T))
    lnφ = SVector{N_SPECIES,D}(r.lnφ)
    if !exact && r.converged && (trd.hasC || trd.hasH)
        Fz, J = _valjac(_Res3(trd, g.tm, lnφ, fl, r.hfloor), z)
        z     = _keep_value(z, z - _linsolve(J, Fz))   # a non-root must not move D, only its slope
    end
    rd  = exact ? _finish(trd, g.tm, z, lnφ, fl, r.iters, r.converged ? _CONVERGED : _FAILED, r.escalated, r.fallback, r.hfloor) :
                  _assemble(trd, z, lnφ, fl, r.iters, _FAILED, r.escalated, r.fallback, r.hfloor, false)
    Dd  = oxygen_demand(trd, g.tm, rd)
    return ForwardDiff.value(Dd), ForwardDiff.partials(Dd, 1)
end

# --- Values of z with the partials of zs (helper: no closure over a reassigned variable)
@inline _keep_value(z::SVector{N,D}, zs::SVector{N,D}) where {N,D} =
    SVector(ntuple(i -> D(ForwardDiff.value(z[i]), ForwardDiff.partials(zs[i])), Val(N)))

# --- Excess oxygen the iron of the solid or of the melt can take up [g O / g point]
@inline _iron_capacity(si, mi) = max(si.stoich + si.floor, mi.cap)

# --- Outer tolerances and bracket: O residual (relative, with a floor), root position, bounds, longest step
function _outer_tols(p::Point, s::Settings, si, mi, ::Type{T}) where {T}
    cap  = _iron_capacity(si, mi)
    atol = _tmax(tol_for(s.tol, T) * _tmax(_tmax(abs(convert(T, p.Oex)), cap / 10^6), floatmin(T)),
                 tol_for(s.tol_floor, T) * (p.C + p.H + cap))
    return atol, tol_for(1e-14, T, 4), convert(T, s.logfO2_lo), convert(T, s.logfO2_hi), convert(T, s.outer_step)
end

# --- max through `<`: ForwardDiff's Dual max goes through isless (sign-magnitude integer compare), which GPUCompiler's
#     Metal lowering turns back into llvm.is.fpclass after lowering it (AIR has none: the fO2 kernel fails to link).
#     Same pick as max on Duals (ties to the first); a NaN is not propagated
@inline _tmax(a, b) = ((x, y) = promote(a, b); ifelse(x < y, y, x))

# --- Carbon too small for the outer O balance to resolve (its largest O demand, 2 O per C, under atol) --> solved as C = 0
@inline function carbon_negligible(p::Point, s::Settings, si, mi, ::Type{T}) where {T}
    atol = first(_outer_tols(p, s, si, mi, T))
    return 2convert(T, ATOMIC_MASS.O) / convert(T, ATOMIC_MASS.C) * convert(T, p.C) <= atol
end

# --- Hydrogen too small for the outer O balance to resolve (its largest O effect, 1 O per H2O-eq as H2 / CH4, under
#     atol) --> solved as H = 0, the H held as solid water (O-neutral against the H2O reference)
@inline function hydrogen_negligible(p::Point, s::Settings, si, mi, ::Type{T}) where {T}
    atol = first(_outer_tols(p, s, si, mi, T))
    return convert(T, ATOMIC_MASS.O) / convert(T, SPECIES_MASS.H2O) * convert(T, p.H) <= atol
end

# --- log10 fO2 at which the iron terms alone hold the budget (EMOG where they cannot): the cold start's point
function iron_root(p::Point, pc::PointConstants, s::Settings, si, mi)
    T = float_type(p.P, p.Oex, pc.lnK[1])
    atol, xtol, lo, hi, hstep = _outer_tols(p, s, si, mi, T)
    return first(_start(nothing, si, mi, convert(T, p.Oex), pc, lo, hi, atol, xtol, s, hstep, T))
end

# --- Where the search for the iron-only root starts: the lower of what the solid alone and the melt alone would need to
#     hold the budget (the root lies below both); EMOG where neither says
@inline function _iron_guess(si, mi, Oex, fE)
    fs = logfO2(si, Oex)
    f  = zero(Oex) < Oex < mi.cap ? min(fs, logfO2(mi, Oex)) : fs
    return isfinite(f) ? f : oftype(f, fE)
end

# --- Start of the outer solve: cold from the iron-only root, or warm from a previous converged solve
function _start(::Nothing, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, ::Type{T}) where {T}
    x0 = convert(T, _iron_guess(si, mi, Oex, pc.logfO2_EMOG))
    ri = _bnewton(_IronG(si, mi, Oex), nothing, lo, hi, x0, atol, xtol, s.maxiter, hstep, true)
    nan = convert(T, NaN)
    return ri.converged ? ri.x : convert(T, pc.logfO2_EMOG),
           (r = _blank(T), warm = false, iters = Int32(0), f = nan, rprev = _blank(T), fprev = nan)
end

function _start(from, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, ::Type{T}) where {T}
    ok = from.result.status == CONVERGED
    ok || return _start(nothing, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, T)
    f0 = convert(T, from.result.logfO2)
    return f0, (r = InnerResult{T}(from.inner), warm = true, iters = Int32(0), f = f0, rprev = _blank(T),
                fprev = convert(T, NaN))
end


# Driver
# ======================================================================================================

# --- Why the outer solve stopped short: Oex beyond the demand at a bound, iteration cap, no bracket, no closure
@inline function _stopped(o, lo, hi, maxiter)
    isfinite(o.F) || return o.it >= maxiter ? MAXITER_REACHED : CLOSURE_FAILED
    o.x == hi && o.F < 0 && return OVER_BUDGET
    o.x == lo && o.F > 0 && return UNDER_BUDGET
    return o.it >= maxiter ? MAXITER_REACHED : BRACKET_FAILED
end

"""
    solve_fO2(p::Point, pc::PointConstants, s::Settings, tm[, dev::Device]) -> (result::Result, inner::InnerResult, inner_iters)

log10 fO2 of the point `p` at which all terms `tm` (from `point_terms`) hold the excess-oxygen budget `p.Oex`.
`dev` selects the solver profile: `CPUDevice()` (default, full) or `GPUDevice()` (lean; hard points `DEFERRED`).
"""
solve_fO2(p::Point, pc::PointConstants, s::Settings, tm, dev::Device = CPUDevice()) =
    _solve_fO2(p, pc, s, tm, true, true, dev)

"""
    solve_fO2(p, pc, s, tm, dev, from)

As `solve_fO2(p, pc, s, tm, dev)`, restarted from `from`, a converged solve of the same point with other terms
(the R-consistency passes: same point, rebuilt water curve). Starts at its root with its inner state.
"""
solve_fO2(p::Point, pc::PointConstants, s::Settings, tm, dev::Device, from) =
    _solve_fO2(p, pc, s, tm, true, true, dev, from)

"""
    resolve_deferred(o, p::Point, pc::PointConstants, s::Settings, tm)

`o` (from `solve_fO2`), or the full CPU solve of the point if `o` was `DEFERRED` by the GPU profile.
"""
resolve_deferred(o, p::Point, pc::PointConstants, s::Settings, tm) =
    o.result.status == DEFERRED ? solve_fO2(p, pc, s, tm, CPUDevice()) : o

function _solve_fO2(p::Point, pc::PointConstants, s::Settings, tm, newton::Bool, warm::Bool, dev::Device = CPUDevice(),
                    from = nothing)
    opened_budget(_fix(tm)) === :O && return _solve_saturation(p, pc, s, tm, newton, warm, dev, from)
    T    = float_type(p.P, p.Oex, pc.lnK[1])
    Oex  = convert(T, p.Oex)
    si, mi = tm.iron_solid, tm.iron_melt
    atol, xtol, lo, hi, hstep = _outer_tols(p, s, si, mi, T)

    # Start: a previous solve of the point (warm), else the iron terms alone; EMOG when iron cannot hold the budget
    f0, st = _start(from, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, T)

    # Closed system, full profile: fO2 and the inner unknowns in one Newton (joint.jl); the nested solve takes what it leaves
    if newton && T <: AbstractFloat && _full(dev)
        j = _joint(p, pc, s, tm, Oex, atol, lo, hi, f0, st, dev)
        j === nothing || return _root_result(p, pc, s, tm, j.f, j.r, j.r.iters, j.it, CONVERGED, dev)
    end

    g  = _OuterG(p, pc, s, tm, Oex, warm, dev)
    o  = _bnewton(g, st, lo, hi, f0, atol, xtol, s.maxiter, hstep, newton, tol_for(s.f_tol, T))
    f, r, iters = o.x, o.st.r, o.st.iters

    # Dual inputs: one exact Newton step, df/dp = −∂F/∂p / F′ (exact F and F′), and the inner state there
    if !(T <: AbstractFloat) && o.converged
        D, dD = _demand_slope(g, f, r, true)
        f = f - (D - Oex) / dD
        _, sn = g(f, o.st)
        r, iters = sn.r, sn.iters
    end

    outer = o.converged ? CONVERGED : _stopped(o, lo, hi, s.maxiter)
    return _root_result(p, pc, s, tm, f, r, iters, o.it, outer, dev)
end

# --- Result at log10 fO2 f with the inner state r there (outer root or imposed fO2): status (deferred, the outer
#     stop reason unless CONVERGED, else whether C/H close at f), O / C / H by host, ceilings, extras
function _root_result(p::Point, pc::PointConstants, s::Settings, tm, f::T, r::InnerResult, iters, it, outer::Status,
                      dev::Device) where {T}
    tr  = InnerTrial(p, pc, s, tm, f)
    fl  = r.n > 0
    z   = SVector(tr.hasC ? r.x : zero(T), tr.hasH ? r.y : zero(T), fl ? r.u : zero(T))
    DC, DH, S, _, m = _held(tr, tm, z[1], z[2], r.n, r.lnφ)            # m: the melt at the root, called once
    FC, FH = _closures(tr, z[1], z[2], DC, DH)
    ctol = max(convert(T, s.closure_tol), 2tol_for(s.inner_tol, T))    # never tighter than the inner closure
    # The mode's rows (closed system: F_C, F_H, ln S with a fluid); a fixed fluid amount needs the fluid, and with O
    # opened its S = 1 is the outer root's. At the hydrogen floor the solid holds the H budget: F_H closed by it
    closed = r.converged && maximum(abs, _rows(tr, z, FC, r.hfloor ? zero(FH) : FH, S, fl)) <= ctol &&
             (!n_fixed(tr) || (fl && (opened_budget(tr) !== :O || abs(log(S)) <= ctol)))
    # Saturated a_C imposed, but melt and fluid hold more carbon than p.C
    under = aC_fixed(tr) && tr.hasC && primal(_solid_carbon(tr, tm, r).solid) < 0 &&
            primal(carbon_ramp(tm.C_solid, z[1], f)) > 1 / 2
    status = r.deferred          ? DEFERRED :
             outer != CONVERGED  ? outer :
             !closed             ? CLOSURE_FAILED :
             under               ? C_UNDERSATURATED : CONVERGED
    O   = oxygen_partition(tr, tm, r, m)
    V   = volatile_partition(tr, tm, r, m)
    Sm  = solubility(tm.water_melt, zero(T))
    res = Result{T,Tuple{}}(status, Int32(it), f, O.O_solid, O.O_melt, O.O_meltCO2, O.O_carbonate, O.O_fluid,
                            O.O_meltH2, V.C_graphite, V.C_carbonate, V.C_melt, V.C_fluid, V.H_solid, V.H_melt,
                            V.H_meltH2, V.H_fluid, convert(T, capacity(tm.water_solid, zero(T))),
                            convert(T, Sm.H2O + Sm.OH), ())
    # Consumer-selected outputs, on the same root state
    ex  = _extras(s.extras, (p = p, pc = pc, s = s, tm = tm, tr = tr, r = r, res = res, iters = iters), dev, T)
    return (result = _with_extras(res, ex), inner = r, inner_iters = iters)
end


# Fluid saturation (Fix: fluid amount imposed, O opened)
# ======================================================================================================

# --- ln S of the fluid at the inner result (S = Σ X_i; 1 for a stable fluid)
@inline _lnS(tr::InnerTrial, r::InnerResult) =
    log(sum(species(tr, tr.hasC ? r.x : zero(r.x), tr.hasH ? r.y : zero(r.y), r.lnφ)))

# --- Residual ln S at f (inner solve warm from the last trial), increasing in f at imposed a_C and fH2
struct _SatG{P,C,S,M,D<:Device}
    p::P
    pc::C
    s::S
    tm::M
    warm::Bool
    dev::D
end

function (g::_SatG)(f, st)
    tr = InnerTrial(g.p, g.pc, g.s, g.tm, f)
    r  = g.warm && st.warm ? solve_inner(tr, g.tm, g.s, _predicted(st, f), g.dev) : solve_inner(tr, g.tm, g.s, g.dev)
    st = (r = r, warm = true, iters = st.iters + r.iters, f = f, rprev = st.r, fprev = st.f)
    (r.deferred || !r.converged) && return oftype(f, NaN), st
    return _lnS(tr, r), st
end

_slope(g::_SatG, f, st) = last(_saturation_slope(g, f, st.r))

# --- ln S and d ln S / df at the inner result (one Newton correction at lagged φ; exact: the full final step)
function _saturation_slope(g::_SatG, f::T, r::InnerResult{T}, exact::Bool = false) where {T}
    Tg  = typeof(ForwardDiff.Tag(OuterTag(), T))
    fd  = ForwardDiff.Dual{Tg}(f, one(T))
    D   = typeof(fd)
    trd = InnerTrial(g.p, g.pc, g.s, g.tm, fd)
    z   = SVector{3,D}(trd.hasC ? r.x : zero(T), trd.hasH ? r.y : zero(T), r.u)
    lnφ = SVector{N_SPECIES,D}(r.lnφ)
    if exact
        rd = _finish(trd, g.tm, z, lnφ, true, r.iters, r.converged ? _CONVERGED : _FAILED, r.escalated, r.fallback,
                     r.hfloor)
        v  = _lnS(trd, rd)
    else
        Fz, J = _valjac(_Res3(trd, g.tm, lnφ, true), z)
        z  = _keep_value(z, z - _linsolve(J, Fz))
        v  = log(sum(species(trd, z[1], z[2], lnφ)))
    end
    return ForwardDiff.value(v), ForwardDiff.partials(v, 1)
end

# --- log10 fO2 at which the fluid of the imposed a_C, fH2 and amount saturates (ln S = 0); the O budget is an
#     output (the demand at the root, set on the point by the point solve)
function _solve_saturation(p::Point, pc::PointConstants, s::Settings, tm, newton::Bool, warm::Bool, dev::Device, from)
    T     = _with_fix_type(float_type(p.P, p.Oex, pc.lnK[1]), typeof(_fix(tm).lnfH2))
    lo, hi, hstep = convert(T, s.logfO2_lo), convert(T, s.logfO2_hi), convert(T, s.outer_step)
    # Converged in f (f_tol on the Newton step), not on |ln S|: ln S can be nearly flat in f (CH4-H2 fluids at fixed
    # a_C, fH2), where a residual tolerance leaves f, and the steep solid O at it, loose
    atol  = tol_for(1e-14, T, 4)
    xtol  = tol_for(1e-14, T, 4)
    nan   = convert(T, NaN)
    seed  = from !== nothing && from.result.status == CONVERGED
    f0    = seed ? convert(T, from.result.logfO2) : convert(T, pc.logfO2_EMOG)
    st    = seed ? (r = InnerResult{T}(from.inner), warm = true, iters = Int32(0), f = f0, rprev = _blank(T), fprev = nan) :
                   (r = _blank(T), warm = false, iters = Int32(0), f = nan, rprev = _blank(T), fprev = nan)
    g     = _SatG(p, pc, s, tm, warm, dev)
    o     = _bnewton(g, st, lo, hi, f0, atol, xtol, s.maxiter, hstep, newton, tol_for(s.f_tol, T))
    f, r, iters = o.x, o.st.r, o.st.iters
    # Dual inputs: one exact Newton step on ln S, and the inner state there
    if !(T <: AbstractFloat) && o.converged
        v, dv = _saturation_slope(g, f, r, true)
        f = f - v / dv
        _, sn = g(f, o.st)
        r, iters = sn.r, sn.iters
    end
    outer = o.converged ? CONVERGED : o.it >= s.maxiter ? MAXITER_REACHED : BRACKET_FAILED
    D     = oxygen_demand(InnerTrial(p, pc, s, tm, f), tm, r)
    q     = with_Oex(p, isfinite(D) ? D : oftype(D, p.Oex), dev)           # O shares are of the implied budget
    return merge(_root_result(q, pc, s, tm, f, r, iters, o.it, outer, dev), (point = q,))
end

# --- The point with the excess-oxygen budget Oex: the checked constructor (full profile, promoted types); the lean
#     (kernel) profile keeps the other fields of the already-checked p as they are (no throw in kernel code)
@inline with_Oex(p::Point, Oex, ::CPUDevice) = Point(P = p.P, T = p.T, phi = p.phi, Oex = Oex, C = p.C, H = p.H,
                                                     solid = p.solid, melt = p.melt)
@inline with_Oex(p::Point, Oex, ::GPUDevice) = _with_Oex_lean(p, Oex)
@inline _with_Oex_lean(p::Point{F}, Oex::F) where {F<:Real} =
    Point{F}(Val(:unchecked), p.P, p.T, p.phi, Oex, p.C, p.H, p.solid, p.melt)
@inline _with_Oex_lean(p::Point, Oex) = with_Oex(p, Oex, CPUDevice())    # promoted (Dual) budget: checked
