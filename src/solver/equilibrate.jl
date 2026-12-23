# The point solve: Newton with a set of liquids, then the set revised (one vanishes, one forms, one has dissolved the rock) until none
# would form or leave.
# ======================================================================================================
# ======================================================================================================

const MAX_SETS = 10                                            # sets of liquids tried from one start
const FORMS    = 1e-9                                          # Σ shares − 1 above which a liquid forms
const TWINS    = 1e-3                                          # largest difference of ln shares between two liquids that are one

"""
    equilibrate(p::Point, s::Settings, tm[, from]) -> (state::Equilibrium, sys::System, status::Status)

State of the point `p` in which its hosts `tm` (`point_terms`) hold its budgets, with the liquids that are stable there. `from`: a
state to start from (a similar point's, or this one's with other curves).
"""
function equilibrate(p::Point, s::Settings, tm, from = nothing)
    sys = System(p, s, tm)
    F   = eltype(sys.N)
    lo, hi = convert(F, s.logfO2_lo), convert(F, s.logfO2_hi)
    it  = Int32(0)

    if from !== nothing && from.converged && from.melt == sys.melt
        e = _settle_liquids(sys, _reused(sys, Equilibrium{F}(from)), s)
        e.converged && lo <= e.f <= hi && return e, sys, _status(sys, e)
        it += e.iters
    end

    e   = _cold(sys, s)
    it += e.iters
    e.converged && lo <= e.f <= hi && return altered(e; iters = it), sys, _status(sys, e)

    e   = _grown(sys, s)
    it += e.iters
    e.converged && lo <= e.f <= hi && return altered(e; iters = it), sys, _status(sys, e)

    if sys.melt
        e   = _beside_rock(sys, s)
        it += e.iters
        e.converged && lo <= e.f <= hi && return altered(e; iters = it), sys, _status(sys, e)
    end

    if sys.rows[3] == CLOSED && !(AMOUNT in sys.rows)
        e, b, status = _along_fO2(sys, s, lo, hi)
        it += e.iters
        e.converged && return altered(e; iters = it), b, status
    end

    if !sys.fluid || IMPOSED in sys.rows || AMOUNT in sys.rows
        e   = _approached(sys, s)
        it += e.iters
    end

    e.converged && lo <= e.f <= hi && return altered(e; iters = it), sys, _status(sys, e)
    return altered(e; iters = it, converged = false), sys, CLOSURE_FAILED
end

# --- Status of a closed state. A saturated a_C imposed on liquids that hold more carbon than the budget; without a fluid (Fix) no
#     activity of water above 1
@inline function _status(sys::System, e::Equilibrium)
    sys.rows[1] == IMPOSED && first(carbon(sys.C_solid, e.h[1])) > sys.N[1] / 2 &&
        e.n[1] * _holds(sys, e.l[1])[1] + e.n[2] * _holds(sys, e.l[2])[1] > sys.N[1] && return C_UNDERSATURATED
    return !sys.fluid && sys.rows[2] == CLOSED && e.la > 0 ? CLOSURE_FAILED : CONVERGED
end


# Starts
# ======================================================================================================

# --- The state from the first start that leads to one
function _cold(sys::System{F}, s::Settings) where {F}
    σ, e, it = _start_position(sys, s), Equilibrium{F}(), Int32(0)
    for k in 1:3
        e   = _settle_liquids(sys, _start(sys, σ, k), s)
        it += e.iters
        e.converged && break
    end
    return altered(e; iters = it)
end

# --- The starts. Melt, or a rock that melts whole: the budgets in the melt, and in a fluid beside it (first where the melt cannot
#     take the hydrogen). Else the budgets in the solid, and in a gas. Then a nearly dry melt (without melt: of the whole rock)
@inline function _start(sys::System, σ, k)
    if !sys.melt && (sys.las < 0 && k < 3 || !(sys.fluid && sys.free[LQ.O]))
        return k == 2 && sys.fluid ? _gas_start(sys, σ) : _solid_start(sys, σ)
    end

    m = _molten(sys)
    sys.fluid && k < 3 || return _of(sys, _melt_start(m, σ, k == 1))

    rich = m.rows[2] == CLOSED && m.N[2] - first(hydrogen(m.water_solid, zero(σ))) > m.Nm * water_tie(m.law).n
    return _of(sys, (k == 1) == rich ? _fluid_start(m, σ) : _melt_start(m, σ, true))
end

# --- A trace of melt: the rock solved without it, then with it
function _beside_rock(sys::System{F}, s::Settings) where {F}
    gases = LiqVec{Bool}(ntuple(i -> sys.free[i] && i <= N_SPECIES, Val(N_LIQ)))
    rock  = _cold(altered(sys; melt = false, free = gases), s)
    rock.converged || return rock

    e = _settle_liquids(sys, _with_trace(sys, rock), s)
    return altered(e; iters = rock.iters + e.iters)
end

# --- For an oxygen budget far from where the starts look: carbon and hydrogen closed at an imposed fO2, which moves from EMOG's to where
#     the oxygen closes too, or to the bound that holds less than the budget (OVER_BUDGET) or more (UNDER_BUDGET)
const FO2_MOVES = 60
function _along_fO2(sys::System{F}, s::Settings, lo::F, hi::F) where {F}
    f  = clamp(sys.C_solid.fE, lo, hi)
    b  = _at_fO2(sys, f)
    e  = _cold(b, s)
    e.converged || (e = _grown(b, s))
    it = e.iters
    e.converged || return e, sys, CLOSURE_FAILED

    up = _held_oxygen(Hosts(b, e)) < sys.N[3]
    far, passed, df = up ? hi : lo, false, one(F)              # beyond the root once `passed`, else the bound
    for _ in 1:FO2_MOVES
        if passed
            n   = _settle_liquids(sys, e, s)
            it += n.iters
            n.converged && lo <= n.f <= hi && return altered(n; iters = it), sys, _status(sys, n)
        end
        f == far && return altered(e; iters = it), b, up ? OVER_BUDGET : UNDER_BUDGET

        v   = passed ? (f + far) / 2 : up ? min(f + df, far) : max(f - df, far)
        c   = _at_fO2(sys, v)
        n   = _settle_liquids(c, e, s)
        it += n.iters
        if !n.converged                                        # gas and graphite change places at one fO2: beyond it from the start
            n   = _cold(c, s)
            it += n.iters
        end

        if !n.converged
            df /= 4
            passed && break
        elseif (_held_oxygen(Hosts(c, n)) < sys.N[3]) == up
            f, e, b, df = v, n, c, 2df
        else
            far, passed = v, true
        end
    end
    return altered(e; iters = it, converged = false), sys, CLOSURE_FAILED
end
@inline _at_fO2(sys::System, f) = altered(sys; rows = (sys.rows[1], sys.rows[2], IMPOSED), set = setindex(sys.set, f, 3))

# --- The sure one: solved for a small share of the carbon and hydrogen, which grows to the whole from one state to the next (near the
#     critical point of two liquids no other start is close enough)
const LEAN = 1 / 32
function _grown(sys::System{F}, s::Settings) where {F}
    a = altered(sys; N = SVector(sys.N[1] * convert(F, LEAN), sys.N[2] * convert(F, LEAN), sys.N[3]))
    e = _settle_liquids(a, _start(a, _start_position(a, s), sys.melt || sys.las >= 0 ? 3 : 1), s)
    return e.converged ? _marched(a, sys, e, s) : e
end

# --- From the state e of the system a to the one of b (another budget, other imposed values), in steps that grow while they succeed
const LAST_STEP = 5e-4
function _marched(a::System{F}, b::System{F}, e::Equilibrium{F}, s::Settings) where {F}
    t, dt, it = zero(F), convert(F, 0.2), e.iters
    between(x, y, t) = x > 0 && y > 0 ? exp((1 - t) * log(x) + t * log(y)) : (1 - t) * x + t * y
    while t < 1 && dt > convert(F, LAST_STEP)
        v   = min(t + dt, one(F))
        c   = v < 1 ? altered(b; N = between.(a.N, b.N, v), set = (1 - v) .* a.set .+ v .* b.set) : b
        n   = _settle_liquids(c, e, s)
        it += n.iters
        n.converged ? ((t, e, dt) = (v, n, min(2dt, convert(F, 0.4)))) : (dt /= 2)
    end
    return altered(e; iters = it, converged = t >= 1)
end

# --- For imposed variables: the closed point's state, moved to the imposed values. Its opened budgets are the point's, at least OPENED
const OPENED = 1e-6                                            # [mol / g point]
function _approached(sys::System{F}, s::Settings) where {F}
    N = SVector(ntuple(i -> i < 3 && sys.rows[i] != ABSENT ? max(sys.N[i], convert(F, OPENED)) : sys.N[i], Val(3)))
    c = altered(sys; rows = map(r -> r == ABSENT ? r : CLOSED, sys.rows), fluid = true, N)
    e = _cold(c, s)
    e.converged || (e = _grown(c, s))
    AMOUNT in sys.rows && ((c, e) = _until_fluid(sys, c, e, s))
    e.converged || return e
    sys.fluid || ((c, e) = _drained(c, e))

    set  = _imposed_at(sys, e)
    mask = SVector(sys.rows[1] == IMPOSED, sys.rows[2] == IMPOSED, sys.rows[3] == IMPOSED, true)
    # The variables that are not imposed stay as they are; an a_C above saturation is held there
    goal = setindex(sys.set, min(sys.set[1], first(aCcap(sys.C_solid, e.f)) + 1), 1)
    e    = _marched(altered(c; set), altered(sys; set = ifelse.(mask, goal, set)), e, s)
    return e.converged ? _settle_liquids(sys, e, s) : e
end

# --- What a Fix would impose at the state e: ln a_C, ln fH2, log10 fO2, ln n of the fluid
@inline function _imposed_at(sys::System{F}, e::Equilibrium{F}) where {F}
    z   = shares(sys.law, e.l[_count(e) > 1 ? 2 : 1])[1]
    lnn = AMOUNT in sys.rows ? log(e.n[_count(e)] * (sum(z) - z[LQ.O])) : sys.set[4]
    return SVector{4,F}(e.x, e.la + sys.law.lnf_H2 - convert(F, LN10 / 2) * e.f, e.f, lnn)
end

# --- The closed point c and its state e without the free fluid and what it holds
@inline function _drained(c::System{F}, e::Equilibrium{F}) where {F}
    d = altered(e; n = SVector(c.melt ? e.n[1] : zero(F), zero(F)), whole = false)
    h = Hosts(c, d)
    m = _elements(h.melt)
    return altered(c; N = SVector(h.C_solid + m[1], h.H_solid + m[2], _held_oxygen(h))), d
end

# --- The closed point c with more of the opened element, or away from its fO2 on either side, until it has a fluid
function _until_fluid(sys::System{F}, c::System{F}, e::Equilibrium{F}, s::Settings) where {F}
    f0   = e.f
    more = SVector{3,F}(sys.rows[1] == AMOUNT ? 2 : 1, sys.rows[2] == AMOUNT ? 2 : 1, 1)
    for j in 1:40
        e.converged && _count(e) > Int(sys.melt) && break
        c = sys.rows[3] == AMOUNT ? _at_fO2(c, f0 + (isodd(j) ? 1 : -1) * convert(F, (j + 1) ÷ 2) / 2) : altered(c; N = c.N .* more)
        n = _settle_liquids(c, e, s)
        n.converged && (e = n)
    end
    return c, altered(e; converged = e.converged && _count(e) > Int(sys.melt))
end

# --- Another point's state as a start: its potentials on this one's carbon saturation and iron curve (its position kept where the curve
#     is the same: on a vertical stretch log10 fO2 does not give it)
@inline function _reused(sys::System{F}, e::Equilibrium{F}) where {F}
    X  = sys.rows[1] == ABSENT || !isfinite(e.x) ? zero(F) : min(e.x - first(aCcap(sys.C_solid, e.f)), zero(F))
    la = sys.rows[2] == ABSENT || !isfinite(e.la) ? zero(F) : e.la
    σ  = abs(first(along(sys.iron_solid, e.h[3])) - e.f) < convert(F, 1e-9) ? e.h[3] : position(sys.iron_solid, e.f)
    return altered(e; h = SVector{4,F}(X, la, σ, e.s), iters = Int32(0))
end


# Liquids
# ======================================================================================================

# --- Newton with the liquids of e, and with the ones it calls for
function _settle_liquids(sys::System{F}, e::Equilibrium{F}, s::Settings) where {F}
    it    = Int32(0)
    split = false
    asked = AMOUNT in sys.rows                                 # an imposed amount: the fluid is there
    if asked && _count(e) == Int(sys.melt)
        e = _beside(sys, e, first(_rival(sys, e)))
    end

    for _ in 1:MAX_SETS
        e, outcome, k = _newton(sys, e, s)
        it += e.iters
        K   = _count(e)

        if K == 2 && !asked && maximum(abs, e.l[1] .- e.l[2]) < convert(F, TWINS)
            e = _merged(e)
        elseif outcome == VANISHED && !asked
            e = _without(e, k)
        elseif outcome == STALLED && K == 2 && !sys.melt && !asked && !split
            e, split = _without(e, 1), true                    # the pair has no way down: the new liquid alone
        elseif outcome == STALLED
            K == 1 && (sys.melt || e.whole) && sys.fluid && !asked && !split || break
            e, split = _pair_at(_molten(sys), e.h)             # more than the melt can take: a fluid beside it
            e = _of(sys, e)
            split || break
        elseif outcome == VANISHED
            break
        elseif K > 0 && !sys.melt && (e.whole ? e.s > sys.las : _dissolved(sys, e) > sys.Nr)
            e = e.whole ? _unmelted(sys, e) : altered(e; whole = true)     # no more silicate than the rock has, no less than its solid lets go
        else
            (K == 2 || asked || !sys.fluid) && return altered(e; iters = it)
            l, S = _rival(sys, e)
            S > 1 + convert(F, FORMS) || return altered(e; iters = it)
            e = _beside(sys, e, l)
        end
    end
    return altered(e; iters = it, converged = false)
end
@inline _dissolved(sys::System, e::Equilibrium) = e.n[1] * _holds(sys, e.l[1])[4] + e.n[2] * _holds(sys, e.l[2])[4]

@inline function _newton(sys::System{F}, e::Equilibrium{F}, s::Settings) where {F}
    K, tol = _count(e), tol_for(s.closure_tol, typeof(primal(zero(F))))
    K == 0 && return _solved(sys, newton(sys, _unknowns(e, Val(0)), tol, s.maxiter))
    K == 1 && return _solved(sys, newton(sys, _unknowns(e, Val(1)), tol, s.maxiter))
    return _solved(sys, newton(sys, _unknowns(e, Val(2)), tol, s.maxiter))
end
@inline _solved(sys::System, r) = (_state(sys, r.z, r.outcome == SOLVED, r.it), r.outcome, r.k)
