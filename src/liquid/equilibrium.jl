# Liquids at given activities: water and silicate alone, does another liquid form, which melt goes with a set of activities.
# ======================================================================================================
# ======================================================================================================

# --- Longest change of a species that counts (below TRACE all shares are alike)
const TRACE    = -7.0
const LIQ_STEP = 2.0                                           # longest step in ln y
@inline _stride(l::LiqVec{T}, δ) where {T} = maximum(abs, max.(l .+ δ, T(TRACE)) .- max.(l, T(TRACE)))

# --- Tolerance in the precision of T
@inline _tol(::Type{T}, v) where {T} = tol_for(v, typeof(primal(zero(T))))


# Water and silicate alone
# ======================================================================================================

# --- ln a_w, ln a_s and d ln a_w/dn at the water fraction n = 1 − m (water + silicate oxygen = 1)
@inline function _binary(n, m, L, K2, A)
    D = sqrt((K2 * (n - m) / 2)^2 + 4K2 * n * m)
    y = 4K2 * n * m / (K2 + 2D)                                # OH
    u, v = n > m ? (n - y / 2, y^2 / (K2 * (n - y / 2))) : (y^2 / (K2 * (m - y / 2)), m - y / 2)
    R = n + A * m
    φ = A * m / R
    h = y / 4                                                  # the matrix of energy.jl, two species: dz = Z dl
    G = L * A^2 / R^3                                          # ∂c/∂z along dn = −dm
    s = 1 / ((u + h) * (v + h) - h^2) * (u + v + 4h) * m - 2G * m
    return log(u) + L * φ^2, log(v) + L * A * (n / R)^2, s
end

"""
    water_tie(w::LiquidLaw) -> (n, la, las)

Silicate melt and watery liquid in equilibrium, without other species: the melt's water [mol H2O per mol of silicate oxygen], and the
ln a_H2O and ln a_s they share. `n = Inf` where melt and water mix in any proportion.
"""
function water_tie(w::LiquidLaw{F}) where {F}
    L, K2, A = w.B[LQ.H2O, LQ.O], w.rK2^2, w.A[LQ.O]
    none = (n = convert(F, Inf), la = zero(F), las = zero(F))
    q    = exp(-L)
    u, v = log(min(q + sqrt(K2 * q), convert(F, 0.3))), convert(F, -4)           # ln n of the melt, ln(1 − n) of the watery liquid
    for _ in 1:60
        n, m = exp(u), exp(v)
        a1, s1, d1 = _binary(n, 1 - n, L, K2, A)
        a2, s2, d2 = _binary(1 - m, m, L, K2, A)
        (d1 > 0 && d2 > 0) || return none

        # Equal ln a_w, equal ln a_s (Gibbs-Duhem: d ln a_s = −n/(1 − n) d ln a_w)
        J = SMatrix{2,2,F}(d1 * n, -d1 * n^2 / (1 - n), d2 * m, -d2 * (1 - m))
        δ = J \ SVector(a2 - a1, s2 - s1)
        max(abs(a2 - a1), abs(s2 - s1)) < _tol(F, 1e-11) &&
            return n < convert(F, 0.98) * (1 - m) ? (n = n / (1 - n), la = a1, las = s1) : none

        k = min(one(F), convert(F, 0.5) / max(abs(δ[1]), abs(δ[2])))
        u, v = u + k * δ[1], v + k * δ[2]
        (isfinite(u) && isfinite(v) && u < 0 && v < 0) || return none
    end
    return none
end

# --- Water per silicate oxygen as wt% of the melt with it (Og: oxygens per g of silicate)
@inline water_wt(n::F, Og) where {F} = isfinite(n) ? (g = n * Og * convert(F, SPECIES_MASS.H2O); 100g / (1 + g)) : convert(F, 100)

"""
    liquid_aH2O(P, T) -> a_H2O

Water activity of the liquid beside a peridotite with excess water at `P` [GPa], `T` [K]: water with the silicate the solid imposes
below its default dry solidus (1 at and above it), above the wet solidus the liquid beside a melt. What a water-saturated
experiment had (calibrations).
"""
function liquid_aH2O(P::Float64, T::Float64)
    Td = dry_solidus(P, false)
    T < Td || return 1.0

    on  = LiqVec{Bool}(ntuple(i -> i == LQ.H2O || i == LQ.O, Val(N_LIQ)))
    w   = LiquidLaw(P, T, Composition(HARZBURGITE), lnK_formation(P * GPA_TO_BAR, T), on)
    las = ln_as_solid(T, Td)
    tie = water_tie(w)
    isfinite(tie.n) && las >= tie.las && return exp(tie.la)

    # The silicate m of the liquid with that ln a_s: it falls as m does
    lo, hi = -80.0, 0.0
    m = log(-expm1(las)) + las
    for _ in 1:200
        a, s, d = _binary(-expm1(m), exp(m), w.B[LQ.H2O, LQ.O], w.rK2^2, w.A[LQ.O])
        abs(s - las) < 1e-12 && return exp(a)
        s > las ? (hi = m) : (lo = m)
        mn = m - (s - las) / (d * (1 - exp(m)))
        m  = d > 0 && lo < mn < hi ? mn : (lo + hi) / 2
    end
    return exp(first(_binary(-expm1(m), exp(m), w.B[LQ.H2O, LQ.O], w.rK2^2, w.A[LQ.O])))
end


# Any species
# ======================================================================================================

"""
    settle(w::LiquidLaw, l, q) -> (l, liquid, ok)

Newton from `l` to the liquid that takes what is offered, ln y + c = q. Its shares need not add up to 1: with S > 1 it would grow.
"""
function settle(w::LiquidLaw, l::LiqVec{T}, q) where {T}
    tol = _tol(T, 1e-11)^2
    a   = liquid(w, l, q)
    for _ in 1:40
        a.stable && a.misfit <= tol * max(a.S, one(T)) && return l, a, true

        δ = a.stable ? _response(a, zero(SVector{4,T})) : q .- contacts(w, a.z)[1] .- l
        t = min(one(T), T(LIQ_STEP) / _stride(l, δ))
        b = liquid(w, l .+ t .* δ, q)
        while !(b.G < a.G || a.stable && b.misfit < a.misfit / 4)
            t /= 2
            t > T(1e-4) || return l, a, false                  # also where t is NaN
            b = liquid(w, l .+ t .* δ, q)
        end
        l, a = l .+ t .* δ, b
    end
    return l, a, false
end

# --- A first liquid among the molecules offered, in carbonate, in silicate: each species at the cost it has there
@inline function _medium(q::LiqVec{T}, ::Val{P}) where {T,P}
    P === :carbonate && return LiqVec{T}(ntuple(i -> T(i == LQ.CO3), Val(N_LIQ)))
    P === :silicate  && return LiqVec{T}(ntuple(i -> T(i == LQ.O), Val(N_LIQ)))
    qm = maximum(q[SVector{N_SPECIES}(1:N_SPECIES)])
    return LiqVec{T}(ntuple(i -> i <= N_SPECIES ? exp(q[i] - qm) : zero(T), Val(N_LIQ)))
end
@inline function _seed(w::LiquidLaw, q::LiqVec{T}, medium::Val) where {T}
    c = contacts(w, _medium(q, medium))[1]
    return LiqVec{T}(ntuple(i -> clamp(q[i] - c[i], T(LIQ_ABSENT), one(T)), Val(N_LIQ)))
end

"""
    rival(w::LiquidLaw, q[, here]) -> (l, S)

The liquid other than `here` that would grow most from the offers `q`: its ln shares and their sum. `S > 1`: it forms.
"""
function rival(w::LiquidLaw, q::LiqVec{T}, here = nothing) where {T}
    best = (q, zero(T))
    best = _rival(w, q, Val(:molecules), here, best)
    w.on[LQ.CO3] && (best = _rival(w, q, Val(:carbonate), here, best))
    w.on[LQ.O]   && (best = _rival(w, q, Val(:silicate), here, best))
    return best
end
@inline function _rival(w, q::LiqVec{T}, medium, here, best) where {T}
    l, a, ok = settle(w, _seed(w, q, medium), q)
    return ok && (here === nothing || _apart(a, here)) && a.S > best[2] ? (l, a.S) : best
end

# --- Two different liquids
@inline _apart(a::Liquid{T}, b::Liquid) where {T} = maximum(abs, a.z ./ a.S .- b.z ./ b.S) > T(1e-3)

"""
    melt_beside(w::LiquidLaw, x, la, f) -> (l, ln a_s)

The melt at ln a_C = `x`, ln a_H2O = `la`, log10 fO2 = `f`, whatever its amount: of the liquids whose shares add up to 1 at some
silicate activity the one with the lowest.
"""
function melt_beside(w::LiquidLaw{F}, x, la, f) where {F}
    T = promote_type(F, typeof(x), typeof(la), typeof(f))
    q = offers(w, x, la, f, zero(T))

    best = (_seed(w, q, Val(:silicate)), zero(T))              # the dry silicate's, with what it takes of each species
    best = _melt_beside(w, q, Val(:silicate), best)
    w.on[LQ.H2O] && (best = _melt_beside(w, q, Val(:molecules), best))
    w.on[LQ.CO3] && (best = _melt_beside(w, q, Val(:carbonate), best))
    return best
end

# --- Newton in (l, ln a_s) on Σ z = 1; q: the offers at a_s = 1
function _melt_beside(w::LiquidLaw, q::LiqVec{T}, medium, best) where {T}
    l, s, tol = _seed(w, q, medium), zero(T), _tol(T, 1e-11)
    for _ in 1:60
        a = liquid(w, l, q .+ s .* LiqVec{T}(LIQ_S))
        a.stable || return best
        abs(a.S - 1) < tol && a.misfit < tol^2 && return s < best[2] ? (l, s) : best
        δ  = (1 - a.S + a.Γ[5, 6]) / a.Γ[5, 4]
        δl = _response(a, SVector(zero(T), zero(T), zero(T), δ))
        t  = min(one(T), T(LIQ_STEP) / max(abs(δ), _stride(l, δl)))
        s += t * δ
        l  = l .+ t .* δl
    end
    return best
end
