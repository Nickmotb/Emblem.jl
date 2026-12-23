# The state of a point, and where Newton starts: the fO2 of its solids and iron alone, then the carbon and hydrogen budgets in the melt, in a gas
# beside it, or without melt in the solid.
# ======================================================================================================
# ======================================================================================================

"""
    Equilibrium{F}

Solved state of a point: its potentials and its liquids. With melt the first liquid is the melt and the second the free fluid; without
melt both are free. Also the start of the next solve.
"""
struct Equilibrium{F<:Real}
    x::F                            # ln a_C (−Inf: no carbon)
    la::F                           # ln a_H2O (−Inf: no hydrogen)
    f::F                            # log10 fO2
    s::F                            # ln a_s, the silicate activity
    h::SVector{4,F}                 # unknowns X, la, σ, s (system.jl)
    n::SVector{2,F}                 # amount of each liquid, its shares counted [mol / g point]; 0: not there
    l::NTuple{2,LiqVec{F}}          # their ln shares
    melt::Bool                      # the first liquid is the melt
    whole::Bool                     # the free liquid holds the whole rock
    hfloor::Bool                    # the solid could hold more than the hydrogen budget at any activity: it has it all
    converged::Bool
    iters::Int32                    # Newton steps
end

@inline _count(e::Equilibrium) = Int(e.n[1] > 0) + Int(e.n[2] > 0)
@inline _absent(::Type{F}) where {F} = fill(convert(F, LIQ_ABSENT), LiqVec{F})
function Equilibrium{F}() where {F}                            # unsolved
    n = convert(F, NaN)
    v = fill(n, LiqVec{F})
    return Equilibrium{F}(n, n, n, n, SVector(n, n, n, n), SVector(n, n), (v, v), false, false, false, false, Int32(0))
end
Equilibrium{F}(e::Equilibrium) where {F} =
    Equilibrium{F}(e.x, e.la, e.f, e.s, e.h, e.n, map(LiqVec{F}, e.l), e.melt, e.whole, e.hfloor, e.converged, e.iters)

# --- Between the solver's unknowns and the state
@inline _unknowns(e::Equilibrium{F}, ::Val{K}) where {F,K} =
    Unknowns{K,F}(e.h, SVector{K,F}(ntuple(k -> log(e.n[k]), Val(K))), ntuple(k -> e.l[k], Val(K)), e.whole)
@inline function _state(sys::System{F}, z::Unknowns{K,F}, converged::Bool, it) where {K,F}
    e  = _surroundings(sys, z.h)
    no = -convert(F, Inf)
    return Equilibrium{F}(sys.rows[1] == ABSENT ? no : e.x, sys.rows[2] == ABSENT ? no : z.h[2], e.f, z.h[4], z.h,
                          SVector{2,F}(ntuple(k -> k <= K ? exp(z.u[k]) : zero(F), Val(2))),
                          ntuple(k -> k <= K ? z.l[k] : _absent(F), Val(2)), sys.melt, z.whole,
                          sys.rows[2] == CLOSED && _floor(sys), converged, Int32(it))
end
@inline _started(sys::System{F}, h, n, l) where {F} =
    Equilibrium{F}(zero(F), h[2], h[3], h[4], h, n, l, sys.melt, false, false, false, Int32(0))


# Redox
# ======================================================================================================

# --- Position on the iron curve to start from: the imposed fO2's, EMOG's where the oxygen is open, else where the budget closes
@inline function _start_position(sys::System{F}, s::Settings) where {F}
    sys.rows[3] == IMPOSED && return position(sys.iron_solid, sys.set[3])
    sys.rows[3] == CLOSED || return position(sys.iron_solid, sys.C_solid.fE)
    return _start_position(sys.iron_solid, sys.iron_melt, sys.C_solid, sys.N[1], sys.N[3], sys.tol * sys.ref, s)
end

# --- Position at which iron, and carbon as graphite or carbonate, hold the oxygen `Oex` to `tol`; EMOG's where they cannot between the
#     bounds of fO2. Newton within a bracket
@inline function _start_position(si::SolidIronTerm, mi::MeltIronTerm, sc::SolidCarbonTerm{F}, NC, Oex, tol, s::Settings) where {F}
    emog = convert(F, position(si, sc.fE))
    a, b = convert(F, position(si, s.logfO2_lo)), convert(F, position(si, s.logfO2_hi))
    MC   = 2convert(F, ATOMIC_MASS.O) * NC
    σ    = emog

    for _ in 1:60
        f, df, O, dO = along(si, σ)
        Om, dOm = oxygen(mi, f)
        c, dc   = carbonate_share(sc, f)
        g, dg   = O + Om + MC * c - Oex, dO + (dOm + MC * dc) * df
        abs(g) <= tol && return σ

        g > 0 ? (b = σ) : (a = σ)
        t = convert(F, σ - g / dg)
        σ = a < t < b ? t : (a + b) / 2
        b - a < convert(F, 1e-6) && return σ
    end
    return emog
end


# Melt
# ======================================================================================================

const TIE_MARGIN = 1e-2                                        # ln a_H2O below that of melt beside water: the melt is the stable one
const MELT_TRIES = 12

# --- A rock without melt at its dry solidus or above melts whole with any volatile: the point with that melt, and a state of it as one of
#     the point
@inline _molten(sys::System) = sys.melt ? sys : altered(sys; melt = true, Nm = sys.Nr)
@inline _of(sys::System, e::Equilibrium) = sys.melt ? e : altered(e; melt = false, whole = true)

# --- The budgets in the melt at the position σ, each lowered to what the solid's saturation or a watery fluid leaves. `wet`: as much
#     water and carbonate as that; else a nearly dry melt
@inline function _melt_start(sys::System{F}, σ, wet::Bool) where {F}
    c(v) = convert(F, v)
    w    = sys.law
    e    = _surroundings(sys, SVector{4,F}(0, 0, σ, 0))
    tie  = water_tie(w)
    lcap = tie.la - c(TIE_MARGIN)

    if sys.rows[1] == IMPOSED || sys.rows[2] == IMPOSED
        X  = sys.rows[1] == IMPOSED ? min(sys.set[1] - e.x, zero(F)) : -one(F)
        la = sys.rows[2] == IMPOSED ? sys.set[2] - w.lnf_H2 + c(LN10 / 2) * e.f : min(lcap, -one(F))
        l, s = melt_beside(w, X + e.x, la, e.f)
        return _melt_state(sys, SVector{4,F}(X, la, σ, s), l)
    end

    W = w.on[LQ.H2O] ? min(c(0.9) * sys.N[2] / sys.Nm, wet ? tie.n : min(tie.n, one(F)) * exp(-c(2))) : zero(F)
    Y = w.on[LQ.CO3] ? min(c(0.9) * sys.N[1] / sys.Nm, wet ? c(0.3) : c(0.003)) : zero(F)
    m = _melt_with(sys, e, σ, W, Y, tie.la)
    for _ in 1:MELT_TRIES
        up = m.r > 0 && sys.rows[3] != IMPOSED                 # a free fluid would be mostly reduced: up in fO2
        m.X <= m.Xm && m.la <= lcap && !up && break

        if up
            σ += min(2m.r / c(LN10), c(2))
            e  = _surroundings(sys, SVector{4,F}(0, 0, σ, 0))
        end

        W *= m.la > lcap ? exp((lcap - m.la) / 2 - c(1e-3)) : one(F)
        Y *= min(exp(m.Xm - m.X), one(F))
        m  = _melt_with(sys, e, σ, W, Y, tie.la)
    end
    return _melt_state(sys, m.h, m.l)
end

# --- The melt with W of water and Y of carbonate per silicate oxygen: its potentials h, held below `lmax` in water and Xm in carbon (the
#     solid's saturation, what a free fluid of CO2 and CO allows), its ln shares l, how far (r) the reduced gases are from a free fluid
@inline function _melt_with(sys::System{F}, e, σ, W, Y, lmax) where {F}
    w  = sys.law
    z  = LiqVec{F}(ntuple(i -> i == LQ.H2O ? W : i == LQ.CO3 ? Y : i == LQ.O ? 1 - Y : zero(F), Val(N_LIQ))) ./ (1 + W)
    k  = contacts(w, z)[1]
    v  = unreacted(w, z)

    s  = v[LQ.O] + k[LQ.O]
    la = w.on[LQ.H2O] ? v[LQ.H2O] + k[LQ.H2O] - w.q0[LQ.H2O] : zero(F)
    X  = w.on[LQ.CO3] ? v[LQ.CO3] + k[LQ.CO3] - w.q0[LQ.CO3] - s - convert(F, LN10) * e.f - e.x : zero(F)

    q  = _offers(sys, SVector{4,F}(0, min(la, lmax), σ, s), e, 1)
    Xm = min(zero(F), -1 - max(q[SP.CO2], q[SP.CO]))
    h  = SVector{4,F}(min(X, Xm), min(la, lmax), σ, s)
    p  = _offers(sys, h, e, 1)
    l  = LiqVec{F}(ntuple(i -> i == LQ.H2O || i >= LQ.CO3 ? v[i] : min(p[i] - k[i], -one(F)), Val(N_LIQ)))
    return (h = h, l = l, la = la, X = X, Xm = Xm, r = max(p[SP.H2], p[SP.CH4], p[SP.C2H6]) + 1)
end
@inline _melt_state(sys::System{F}, h, l) where {F} =
    _started(sys, h, SVector{2,F}(sys.Nm / _holds(sys, l)[4], 0), (l, _absent(F)))


# Fluid
# ======================================================================================================

const GAS_TOL   = 1e-3
const GAS_STEPS = 40

# --- The budgets, less the `water` the melt takes, in a gas of molecules that cost each other nothing (one liquid, no gap) beside the
#     solid and the melt's iron: (h, solved)
@inline function _gas(sys::System{F}, σ, water) where {F}
    w   = sys.law
    law = altered(w; B = zero(w.B))
    on  = LiqVec{Bool}(ntuple(i -> w.on[i] && i <= N_SPECIES, Val(N_LIQ)))
    N   = SVector{3,F}(sys.N[1], max(sys.N[2] - water, sys.N[2] / 10), sys.N[3])
    tol = convert(F, GAS_TOL)
    gas = altered(sys; law, free = on, N, las = zero(F), melt = false, tol)
    h   = SVector{4,F}(-1, -0.5, σ, 0)
    l   = _offers(gas, h, _surroundings(gas, h), 1)
    u   = SVector{1,F}(log(N[1] + N[2]) - log(sum(exp, l)))
    r   = newton(gas, Unknowns{1,F}(h, u, (l,), false), tol, GAS_STEPS)
    return r.z.h, r.outcome == SOLVED
end

# --- The melt and the fluid at the potentials of that gas
@inline function _fluid_start(sys::System{F}, σ) where {F}
    h, ok = _gas(sys, σ, sys.Nm * min(water_tie(sys.law).n, one(F)))
    return ok ? first(_pair_at(sys, h)) : _melt_start(sys, σ, true)
end

# --- The melt and the fluid at the potentials h, the melt alone where they are one: (state, are they two)
@inline function _pair_at(sys::System{F}, h) where {F}
    w    = sys.law
    e    = _surroundings(sys, h)
    X    = min(h[1], zero(F))
    la   = min(h[2], water_tie(w).la - convert(F, TIE_MARGIN))
    l, s = melt_beside(w, X + e.x, la, e.f)
    g    = SVector{4,F}(X, la, h[3], s)
    m    = _melt_state(sys, g, l)
    q    = _offers(sys, g, e, 2)
    v, a, ok = settle(w, _seed(w, q, Val(:molecules)), q)
    two  = ok && _apart(a, liquid(w, l, q))
    return (two ? _beside(sys, m, v) : m), two
end


# No melt
# ======================================================================================================

# --- Carbon at its saturation, the hydrogen in the solid
@inline function _solid_start(sys::System{F}, σ) where {F}
    e  = _surroundings(sys, SVector{4,F}(0, 0, σ, 0))
    X  = sys.rows[1] == IMPOSED ? min(sys.set[1] - e.x, zero(F)) : zero(F)
    la = sys.rows[2] == IMPOSED ? sys.set[2] - sys.law.lnf_H2 + convert(F, LN10 / 2) * e.f :
         sys.rows[2] == CLOSED  ? max(hydrogen_la(sys.water_solid, sys.N[2]), convert(F, LA_FLOOR)) : zero(F)
    return _started(sys, SVector{4,F}(X, la, σ, sys.las), zero(SVector{2,F}), (_absent(F), _absent(F)))
end

# --- The gas beside the solid
@inline function _gas_start(sys::System{F}, σ) where {F}
    g, ok = _gas(sys, σ, zero(F))
    ok || return _solid_start(sys, σ)
    e = _started(sys, SVector{4,F}(min(g[1], zero(F)), g[2], g[3], sys.las), zero(SVector{2,F}), (_absent(F), _absent(F)))
    return _beside(sys, e, first(_rival(sys, e)))
end


# A liquid more or less
# ======================================================================================================

# --- The free liquid that would grow most beside the state, and Σ of its shares (> 1: it forms)
@inline function _rival(sys::System{F}, e::Equilibrium{F}) where {F}
    q = _offers(sys, e.h, _surroundings(sys, e.h), 2)
    return e.n[1] > 0 ? rival(sys.law, q, liquid(sys.law, e.l[1], q)) : rival(sys.law, q)
end

# --- What a liquid of ln shares l holds per mole (carbon, hydrogen, oxygen, silicate)
@inline _holds(sys::System{F}, l) where {F} = transpose(SMatrix{N_LIQ,4,F}(LIQ_ALL)) * shares(sys.law, l)[1]

# --- The state with a liquid of ln shares l added: the imposed amount, or what the hosts leave of the carbon or the hydrogen, a third
#     of the budget where they leave nothing, with at most the melt's silicate
@inline function _beside(sys::System{F}, e::Equilibrium{F}, l) where {F}
    K = _count(e)
    m = _holds(sys, l)
    a = K == 0 ? zero(m) : e.n[1] * _holds(sys, e.l[1])

    held = (_solid_carbon(sys, e.h[1], a[1])[1] + a[1], hydrogen(sys.water_solid, e.h[2])[1] + a[2])
    n = convert(F, 1e-2)
    for i in 1:2
        sys.rows[i] == CLOSED && m[i] > 0 || continue
        left = sys.N[i] - held[i]
        n = min(n, (left > sys.N[i] / 100 ? left : sys.N[i] / 3) / m[i])
    end
    sys.melt && m[4] > 0 && (n = min(n, sys.Nm / m[4]))

    z = shares(sys.law, l)[1]
    AMOUNT in sys.rows && (n = exp(sys.set[4]) / (sum(z) - z[LQ.O]))

    return altered(e; n = K == 0 ? SVector(n, zero(F)) : SVector(e.n[1], n), l = K == 0 ? (l, e.l[2]) : (e.l[1], l))
end

# --- The state of a rock without melt with the melt of `sys` added, too little to change it: beside its gas, or dissolved in it where the
#     two are one liquid
@inline function _with_trace(sys::System{F}, rock::Equilibrium{F}) where {F}
    w    = sys.law
    g, u = rock.l[1], rock.n[1]

    e    = _surroundings(sys, rock.h)
    l, s = melt_beside(w, e.x, rock.h[2], e.f)
    n    = sys.Nm / _holds(sys, l)[4]

    q = offers(w, e.x, rock.h[2], e.f, s)
    if u > 0 && !_apart(liquid(w, l, q), liquid(w, g, q))
        d    = log(n / u)                                      # from the silicate it holds at s to all of the melt's
        l, s = l + d * LiqVec{F}(LIQ_S), s + d
        n, u = u, zero(F)
    end

    h = SVector{4,F}(rock.h[1], rock.h[2], rock.h[3], s)
    return _started(sys, h, SVector{2,F}(n, u), (l, u > 0 ? g : _absent(F)))
end

# --- The state of a rock that melted whole with part of it solid again: the liquid at the solid's ln a_s. That grows with what is
#     dissolved, so the liquid shrinks by the ratio of the two and its carbon and gases are concentrated by it
@inline function _unmelted(sys::System{F}, e::Equilibrium{F}) where {F}
    sys.las < e.s < 0 || return altered(e; whole = false)

    d  = log(sys.las / e.s)
    up = LiqVec{F}(ntuple(i -> i == LQ.O || i == LQ.H2O ? zero(F) : d, Val(N_LIQ)))
    h  = SVector{4,F}(min(e.h[1] + d, zero(F)), e.h[2], e.h[3], sys.las)
    return altered(e; h, n = SVector(e.n[1] * exp(-d), zero(F)), l = (min.(e.l[1] .+ up, zero(F)), e.l[2]), whole = false)
end

# --- The state without liquid k, and with its two liquids, found to be the same one, as one
@inline _without(e::Equilibrium{F}, k) where {F} =
    altered(e; n = SVector(e.n[3-k], zero(F)), l = (e.l[3-k], _absent(F)), whole = e.whole && e.n[3-k] > 0)
@inline _merged(e::Equilibrium{F}) where {F} = altered(e; n = SVector(e.n[1] + e.n[2], zero(F)), l = (e.l[1], _absent(F)))
