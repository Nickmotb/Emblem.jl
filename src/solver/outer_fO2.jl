# Outer solver: Retrieve the log10 fO2 to satisfy the demand in oxygen by all sink/source terms.
#   Bracketed Newton(default)–Illinois(fallback) solve with inner warm start.
# ======================================================================================================
# ======================================================================================================

struct OuterTag end


# Bracketed Newton
# ======================================================================================================

# --- Root of an increasing g on [lo, hi]; g(x, st) -> (value, st), _slope(g, x, st) -> slope (on demand).
function _bnewton(g::G, st, lo::T, hi::T, x0::T, atol, xtol, maxit::Int, hstep, newton::Bool, ftol = zero(T)) where {G,T}
    x = clamp(x0, lo, hi)
    Fx, st = g(x, st)
    it    = 1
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
    if !exact && r.converged && !r.hfloor && (trd.hasC || trd.hasH)
        Fz, J = _valjac(_Res3(trd, g.tm, lnφ, fl), z)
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

# --- Outer tolerances and bracket: O residual (relative, with a floor), root position, bounds, longest step
function _outer_tols(p::Point, s::Settings, si, mi, ::Type{T}) where {T}
    cap  = max(si.stoich + si.floor, mi.cap)
    atol = max(tol_for(s.tol, T) * max(abs(convert(T, p.Oex)), cap / 10^6, floatmin(T)),
               tol_for(s.tol_floor, T) * (p.C + p.H + cap))
    return atol, tol_for(1e-14, T, 4), convert(T, s.logfO2_lo), convert(T, s.logfO2_hi), convert(T, s.outer_step)
end

# --- log10 fO2 at which the iron terms alone hold the budget (EMOG where they cannot): the cold start's point
function iron_root(p::Point, pc::PointConstants, s::Settings, si, mi)
    T = float_type(p.P, p.Oex, pc.lnK[1])
    atol, xtol, lo, hi, hstep = _outer_tols(p, s, si, mi, T)
    return first(_start(nothing, si, mi, convert(T, p.Oex), pc, lo, hi, atol, xtol, s, hstep, T))
end

# --- Start of the outer solve: cold from the iron-only root, or warm from a previous converged solve
function _start(::Nothing, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, ::Type{T}) where {T}
    ri = _bnewton(_IronG(si, mi, Oex), nothing, lo, hi, convert(T, pc.logfO2_EMOG), atol, xtol, s.maxiter, hstep, true)
    nan = convert(T, NaN)
    return ri.converged ? ri.x : convert(T, pc.logfO2_EMOG),
           (r = _blank(T), warm = false, iters = Int32(0), f = nan, rprev = _blank(T), fprev = nan)
end

function _start(from, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, ::Type{T}) where {T}
    ok = from.result.status == CONVERGED
    ok || return _start(nothing, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, T)
    f0 = convert(T, from.result.logfO2)
    return f0, (r = from.inner, warm = true, iters = Int32(0), f = f0, rprev = _blank(T), fprev = convert(T, NaN))
end

# --- Placeholder inner result (no warm start yet)
function _blank(::Type{T}) where {T}
    z = zero(T)
    return InnerResult{T}(z, z, z, z, zero(SVector{N_SPECIES,T}), zero(SVector{N_SPECIES,T}), Int32(0),
                          false, false, false, false, false)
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
    T    = float_type(p.P, p.Oex, pc.lnK[1])
    Oex  = convert(T, p.Oex)
    si, mi = tm.iron_solid, tm.iron_melt
    atol, xtol, lo, hi, hstep = _outer_tols(p, s, si, mi, T)

    # Start: a previous solve of the point (warm), else the iron terms alone; EMOG when iron cannot hold the budget
    f0, st = _start(from, si, mi, Oex, pc, lo, hi, atol, xtol, s, hstep, T)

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

    # Status: root found and C/H closed at it
    tr  = InnerTrial(p, pc, s, tm, f)
    FC, FH, S, _ = _balances(tr, tm, tr.hasC ? r.x : zero(T), tr.hasH ? r.y : zero(T), r.n, r.lnφ)
    ctol = max(convert(T, s.closure_tol), 2tol_for(s.inner_tol, T))    # never tighter than the inner closure
    closed = r.converged && !r.hfloor && (!tr.hasC || abs(FC) <= ctol) && (!tr.hasH || abs(FH) <= ctol) &&
             (r.n == 0 || abs(log(S)) <= ctol)
    status = r.deferred   ? DEFERRED :
             !o.converged ? _stopped(o, lo, hi, s.maxiter) :
             closed       ? CONVERGED : CLOSURE_FAILED
    O = oxygen_partition(tr, tm, r)
    V   = volatile_partition(tr, tm, r)
    Sm  = solubility(tm.water_melt, zero(T))
    res = Result{T,Tuple{}}(status, Int32(o.it), f, O.O_solid, O.O_melt, O.O_meltCO2, O.O_carbonate, O.O_fluid,
                            O.O_meltH2, V.C_graphite, V.C_carbonate, V.C_melt, V.C_fluid, V.H_solid, V.H_melt,
                            V.H_meltH2, V.H_fluid, convert(T, capacity(tm.water_solid, zero(T))),
                            convert(T, Sm.H2O + Sm.OH), ())
    # Consumer-selected outputs, on the same root state
    ex  = _extras(s.extras, (p = p, pc = pc, s = s, tm = tm, tr = tr, r = r, res = res, iters = iters), dev, T)
    return (result = _with_extras(res, ex), inner = r, inner_iters = iters)
end
