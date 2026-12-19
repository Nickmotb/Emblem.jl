# Melt water: water and the melt's oxygens mixing in one liquid, per single oxygen.
#   n: water in the melt, mol H2O / (mol H2O + mol O of the dry melt);  Xm, XOH, XO: molecular water, hydroxyl, dry oxygen
#   H2O + O = 2 OH:   XOH² = K2 Xm XO
#   water:            ln a = ln Xm + L φ²,      φ = A (1 − n)/(n + A (1 − n))      (van Laar; A: size of the silicate unit)
#   silicate:         ln a_s = ln XO + L A (1 − φ)²
#   L = −ln(K1 f°) ≥ 0: the cost of one H2O in a dry melt against free water, f°: fugacity of pure water at (P, T)
# The melt is full where the water-poor and the water-rich liquid have equal ln a and ln a_s (it holds the water-poor one,
# the rest is fluid); past the merging (L below its critical Lc(K2)) melt and water mix at any ratio.
# ======================================================================================================
# ======================================================================================================

# --- Constants of the law: ΔH [J/mol], ΔS [J/mol/K] of H2O(fluid) = H2O(melt) (1) and of H2O + O = 2 OH (2); A; the volume
#     of water in the melt at 1 bar [cm³/mol] (Ochs & Lange 1999), its Murnaghan K0 [GPa] and K′
const MELT_WATER      = (dH1 = -4.2e4, dS1 = -118.0, dH2 = 5.7e4, dS2 = 30.0, A = exp(0.95), V0 = 22.9, K0 = 0.49, Kp = 8.0)
const MELT_WATER_PMAX = 25.0                                     # GPa: L held above (EMBLEM's fluid is ideal pure water there)
const MW_NMAX         = 1 - 1e-6                                 # n of nearly pure water

# --- A tolerance of the size v in the precision of x: never below a few ulps (v itself in Float64). Constants enter as
#     oftype(x, v): a Float32 solve holds no Float64
@inline mw_tol(x, v) = tol_for(v, typeof(x), 4)

# --- A table of Float64 rows, and the same in Float32 (picked by the precision of the lookup)
_rows32(t) = map(r -> map(Float32, r), t)


# The liquid at total water n
# ======================================================================================================

# --- XOH = y from (1 − K2/4) y² + (K2/2) y − K2 n (1 − n) = 0; of Xm = n − y/2 and XO = 1 − n − y/2 the small one from XOH² = K2 Xm XO
@inline function mw_species(n, K2)
    c = K2 * n * (1 - n); b = K2 / 2; D = sqrt(b^2 + (4 - K2) * c); y = 2c / (b + D)
    if 2n < 1
        XO = 1 - n - y / 2; Xm = y^2 / (K2 * XO)
    else
        Xm = n - y / 2; XO = y^2 / (K2 * Xm)
    end
    return (Xm = Xm, XOH = y, XO = XO, D = D)
end

# --- ln a of water and d ln a/d ln n
@inline function mw_water(n, L, K2, A)
    x   = mw_species(n, K2)
    yp  = K2 * (1 - 2n) / x.D
    q   = n + A * (1 - n)
    φ   = A * (1 - n) / q
    dXm = 2n < 1 ? 2yp / x.XOH + (1 + yp / 2) / x.XO : (1 - yp / 2) / x.Xm
    return log(x.Xm) + L * φ^2, n * (dXm - 2L * φ * A / q^2)
end

# --- ln a of the silicate
@inline mw_lnas(n, L, K2, A) = log(mw_species(n, K2).XO) + L * A * (n / (n + A * (1 - n)))^2


# Roots at ln a
# ======================================================================================================

# --- Newton in ln n from below: ln a is concave in ln n on the water-poor limb, so it climbs to the root without passing it.
#     (n, iterations); n = NaN if ln a does not reach la on that limb
@inline function mw_poor_root(la, L, K2, A; itmax = 50)
    q = exp(min(la - L, zero(la)))
    n = min((q + sqrt(K2 * q) / 2) / (1 + q + sqrt(K2 * q) / 2), oftype(la, 0.2))
    for _ in 1:30
        v, _ = mw_water(n, L, K2, A); v <= la && break; n *= exp(min(la - v, -oftype(la, 0.05)))
    end
    for it in 1:itmax
        v, s = mw_water(n, L, K2, A); s <= oftype(s, 1e-4) && return oftype(n, NaN), it
        u = (la - v) / s; n *= exp(min(u, oftype(n, 0.7))); n >= 1 && return oftype(n, NaN), it
        abs(u) < 4eps(typeof(n)) * 64 && return n, it
    end
    return n, itmax
end

# --- The same from n0 on the water-poor limb (one step from above lands below, then it climbs). NaN off the limb
@inline function mw_poor_warm(la, L, K2, A, n0)
    n = n0
    for _ in 1:30
        v, s = mw_water(n, L, K2, A); s <= oftype(s, 1e-4) && return oftype(n, NaN)
        u = (la - v) / s; n *= exp(min(u, oftype(n, 0.7))); n >= 1 && return oftype(n, NaN)
        abs(u) < 4eps(typeof(n)) * 64 && return n
    end
    return oftype(n, NaN)
end

# --- The one liquid past the merging (ln a rises all the way): bracketed Newton in n, from n0 or from the water-poor guess
@inline function mw_mixed_root(la, L, K2, A, n0 = oftype(la, NaN))
    lo, hi = oftype(la, 1e-14), 1 - mw_tol(la, 1e-12)
    q = exp(min(la - L, zero(la)))
    n = isnan(n0) ? (q + sqrt(K2 * q) / 2) / (1 + q + sqrt(K2 * q) / 2) : clamp(n0, lo, hi)
    for it in 1:100
        v, s = mw_water(n, L, K2, A); g = v - la
        abs(g) < mw_tol(g, 1e-13) && return n, it
        g < 0 ? (lo = n) : (hi = n)
        m = n - g * n / s; n = (s > 0 && lo < m < hi) ? m : (lo + hi) / 2
        hi - lo < max(oftype(hi, 1e-14), 4eps(hi)) && return n, it
    end
    return n, 100
end


# The two liquids
# ======================================================================================================

# --- Newton for the two coexisting liquids from (u, v) = (ln poor, ln(1 − rich)): steps cut back so both stay on their stable
#     limbs; stops on the residuals (near the merging the steps cannot get small). (ok, u, v, ln a)
@inline function mw_coex_newton(L, K2, A, nc, u, v)
    a = exp(u); b = 1 - exp(v); la, sa = mw_water(a, L, K2, A); lb, sb = mw_water(b, L, K2, A)
    (sa > 0 && sb > 0) || return (false, u, v, la)
    for _ in 1:40
        m  = exp(v)
        f1 = la - lb
        f2 = mw_lnas(a, L, K2, A) - mw_lnas(b, L, K2, A)
        max(abs(f1), abs(f2)) < mw_tol(f1, 1e-11) && return (true, u, v, la)   # far from the merging the residual floor is ~1e-12
        j11, j12, j21, j22 = sa, m / b * sb, -a / (1 - a) * sa, -sb
        D  = j11 * j22 - j12 * j21
        du = -(f1 * j22 - j12 * f2) / D; dv = -(j11 * f2 - j21 * f1) / D
        k  = min(one(du), oftype(du, 0.5) / max(abs(du), abs(dv), oftype(du, 1e-300))); ok = false
        for _ in 1:40
            u2 = u + k * du; v2 = v + k * dv; a2 = exp(u2); b2 = 1 - exp(v2)
            if isfinite(u2 + v2) && a2 < nc && b2 > nc
                la2, sa2 = mw_water(a2, L, K2, A); lb2, sb2 = mw_water(b2, L, K2, A)
                if sa2 > 0 && sb2 > 0
                    u, v, a, b, la, sa, lb, sb = u2, v2, a2, b2, la2, sa2, lb2, sb2; ok = true; break
                end
            end
            k /= 2
        end
        ok || return (false, u, v, la)
        max(abs(k * du), abs(k * dv)) < mw_tol(du, 1e-10) && return (true, u, v, la)
    end
    return (false, u, v, la)
end

# --- Water contents at which the unmixed range is looked for: even to 0.95, then closing on pure water
const MW_SCAN   = Tuple(vcat(range(0.005, 0.95; length = 95), 1 .- exp10.(range(-1.35, -7; length = 30))))
const MW_SCAN32 = map(Float32, MW_SCAN)
@inline mw_scan(::Type{Float32}) = MW_SCAN32
@inline mw_scan(::Type) = MW_SCAN

# --- Where ln a stops rising: the two ends of the unmixed range (nothing: mixed at any water content). Table and last resort
function mw_spinodal(L, K2, A)
    s(n) = mw_water(n, L, K2, A)[2]
    ns = mw_scan(typeof(primal(L))); N = length(ns)
    i  = j = 0                                                            # first and last node where ln a falls
    for k in 1:N
        s(ns[k]) < 0 && (i == 0 && (i = k); j = k)
    end
    i == 0 && return nothing
    bis(a, b) = (for _ in 1:50; m = (a + b) / 2; (s(m) > 0) == (s(a) > 0) ? (a = m) : (b = m); end; (a + b) / 2)
    return i == 1 ? oftype(L, 1e-3) : bis(ns[i-1], ns[i]), j == N ? 1 - oftype(L, 1e-7) : bis(ns[j+1], ns[j])
end

# --- The two liquids by search (grid, bisection, then Newton): (poor, rich, ln a), nothing past the merging. Table and last resort
function mw_coexist(L, K2, A)
    sp = mw_spinodal(L, K2, A); sp === nothing && return nothing
    n1, n2 = sp; hi = mw_water(n1, L, K2, A)[1]; lo = mw_water(n2, L, K2, A)[1]
    poor(la) = (a = oftype(n1, 1e-14); b = n1; for _ in 1:50; m = (a + b) / 2; mw_water(m, L, K2, A)[1] < la ? (a = m) : (b = m); end; (a + b) / 2)
    rich(la) = (a = zero(n2); b = 1 - n2; for _ in 1:80; m = (a + b) / 2; mw_water(1 - m, L, K2, A)[1] > la ? (a = m) : (b = m); end; 1 - (a + b) / 2)
    hi = min(hi, zero(hi))
    for k in 1:60
        m = (lo + hi) / 2; a = poor(m); b = rich(m); mw_lnas(a, L, K2, A) < mw_lnas(b, L, K2, A) ? (lo = m) : (hi = m)
        if k == 8                                                         # then Newton in (ln n, ln(1 − n)); bisection goes on if it leaves the limbs
            u, v = log(a), log(1 - b)
            for _ in 1:30
                x = exp(u); z = exp(v); y = 1 - z; la, sa = mw_water(x, L, K2, A); lb, sb = mw_water(y, L, K2, A)
                (sa <= 0 || sb <= 0) && break
                f1 = la - lb; f2 = mw_lnas(x, L, K2, A) - mw_lnas(y, L, K2, A); j12 = z / y * sb; j21 = -x / (1 - x) * sa; D = -sa * sb - j12 * j21
                du = -(-f1 * sb - j12 * f2) / D; dv = -(sa * f2 - j21 * f1) / D
                q  = min(one(du), oftype(du, 0.4) / max(abs(du), abs(dv), oftype(du, 1e-300)))
                u += q * du; v += q * dv
                (isfinite(u + v) && exp(u) < n1 && exp(v) < 1 - n2) || break
                max(abs(du), abs(dv)) < mw_tol(du, 1e-12) && return (poor = exp(u), rich = 1 - exp(v), la = mw_water(exp(u), L, K2, A)[1])
            end
        end
    end
    la = (lo + hi) / 2
    return (poor = poor(la), rich = rich(la), la = la)
end

# --- The same, fast: Newton from the merging's expansion at this K2 (Lc, nc, a1, a2, b1, b2 of mw_crit_at),
#     ln poor = ln nc − a1 e − a2 e², ln(1 − rich) = ln(1 − nc) − b1 e − b2 e², e = √(L/Lc − 1). Close to the merging (e < 0.01) a
#     failure gives the guess (O(e³)); further out, a continuation from there
@inline function mw_coexist_fast(L, K2, A, Lc, nc, a1, a2, b1, b2)
    L <= Lc * (1 + oftype(Lc, 1e-9)) && return nothing
    e = sqrt(L / Lc - 1); u = log(nc) - a1 * e - a2 * e^2; v = log(1 - nc) - b1 * e - b2 * e^2; a = exp(u); b = 1 - exp(v)
    e < oftype(e, 1e-4) && return (poor = a, rich = b, la = mw_water(a, L, K2, A)[1])
    ok, u1, v1, la1 = mw_coex_newton(L, K2, A, nc, u, v)
    ok && return (poor = exp(u1), rich = 1 - exp(v1), la = la1)
    e < oftype(e, 0.01) && return (poor = a, rich = b, la = mw_water(a, L, K2, A)[1])
    return mw_coexist_cont(L, K2, A, Lc, nc, a1, a2, b1, b2)
end

# --- Continuation from the merging: L stepped out from Lc (1 + 0.01²), where the guess is good, to L, Newton at each step from
#     the last solution, a failed step halved; the search (mw_coexist) only if that fails
@noinline function mw_coexist_cont(L, K2, A, Lc, nc, a1, a2, b1, b2)
    et = sqrt(L / Lc - 1); e1 = oftype(et, 0.01)
    u = log(nc) - a1 * e1 - a2 * e1^2; v = log(1 - nc) - b1 * e1 - b2 * e1^2
    ok, u, v, _ = mw_coex_newton(Lc * (1 + e1^2), K2, A, nc, u, v)
    ok || return mw_coexist(L, K2, A)
    e = e1; h = (et - e1) / 8
    for _ in 1:200
        en = min(e + h, et); ok2, un, vn, la = mw_coex_newton(Lc * (1 + en^2), K2, A, nc, u, v)
        if ok2
            e, u, v = en, un, vn; e >= et && return (poor = exp(u), rich = 1 - exp(v), la = la); h += h / 2
        else
            h /= 2; h < oftype(h, 1e-6) && break
        end
    end
    return mw_coexist(L, K2, A)
end


# The merging
# ======================================================================================================

# --- The merging at K2 exactly: Newton in (n, L) on d ln a/d ln n = 0 and its n-derivative = 0, from (L, n) near it
function mw_crit_exact(K2, A, L, n)
    s(n, L) = mw_water(n, L, K2, A)[2]
    for _ in 1:50
        g(v) = [s(v[1], v[2]), ForwardDiff.derivative(m -> s(m, v[2]), v[1])]
        d = ForwardDiff.jacobian(g, [n, L]) \ g([n, L]); n -= d[1]; L -= d[2]
        maximum(abs, d) < 1e-14 && break
    end
    return L, n
end

# --- The merging at K2 by bisection on the unmixed range: (Lc, nc)
function mw_critical(K2, A)
    lo, hi = 0.05, 8.0
    for _ in 1:50; m = (lo + hi) / 2; mw_spinodal(m, K2, A) === nothing ? (lo = m) : (hi = m); end
    x = mw_spinodal(hi * (1 + 1e-7), K2, A)
    x === nothing && error("mw_critical: no unmixed range just above the merging found at K2 = $K2, A = $A")
    return hi, sum(x) / 2
end

# --- (Lc, nc, a1, a2, b1, b2) at K2: the merging and the expansion of the two liquids near it, fitted at e = 0.1 and 0.3
function mw_merging_expansion(K2, A, Lg, ng)
    Lc, nc = mw_crit_exact(K2, A, Lg, ng)
    q = map((0.1, 0.3)) do e
        c = mw_coexist(Lc * (1 + e^2), K2, A)
        c === nothing && error("mw_merging_expansion: no two liquids at e = $e above the merging at K2 = $K2, A = $A")
        (log(c.poor) - log(nc), log(1 - c.rich) - log(1 - nc))
    end
    M = [0.1 0.1^2; 0.3 0.3^2]; a = -(M \ [q[1][1], q[2][1]]); b = -(M \ [q[1][2], q[2][2]])
    return (Lc, nc, a[1], a[2], b[1], b[2])
end

# --- Table of the merging against ln K2 (400 nodes, 1e-3 to 20), by continuation in K2; built at precompile. Lc good to ~1e-5
const MW_LNK2 = range(log(1e-3), log(20.0); length = 400)
const MW_MERGING = let t = NTuple{6,Float64}[], g = mw_critical(exp(first(MW_LNK2)), MELT_WATER.A)
    for k in MW_LNK2
        push!(t, mw_merging_expansion(exp(k), MELT_WATER.A, g...)); g = t[end][1:2]
    end
    Tuple(t)
end
const MW_MERGING32 = _rows32(MW_MERGING)
@inline mw_merging(::Type{Float32}) = MW_MERGING32
@inline mw_merging(::Type) = MW_MERGING
const MW_LNK2_AXIS = (first = Float64(first(MW_LNK2)), step = Float64(step(MW_LNK2)), last = length(MW_LNK2) - 1.001)

# --- (Lc, nc, a1, a2, b1, b2) at K2: linear in ln K2 between the nodes, held at the ends (a NaN K2 gives NaN, never a throw)
@inline function mw_crit_at(K2)
    ax = to_type(typeof(K2), MW_LNK2_AXIS)
    x  = clamp((log(K2) - ax.first) / ax.step, 0, ax.last)
    isnan(x) && return ntuple(_ -> x, Val(6))
    t = mw_merging(typeof(primal(K2)))
    i = unsafe_trunc(Int, primal(x)); f = x - i                           # x is finite and within the axis: no check, no throw
    a, b = @inbounds t[i+1], t[i+2]
    return ntuple(k -> a[k] + f * (b[k] - a[k]), Val(6))
end


# Constants at (P, T)
# ======================================================================================================

# --- ln φ of pure water at (Pbar, T), as point_constants' reference (ZD09 + Δ_H2O)
@inline function _lnphi_water(Pbar, T)
    d  = _pure_shift(Pbar, T)
    lz = d.lnφ_H2O_zd09
    lp = d.held ? lnphi_H2O_pure(Pbar, T) : (isfinite(lz) ? lz : zero(lz))
    return lp + d.dlnφ[SP.H2O]
end

# --- (L, K2) at (P [GPa], T): L from ΔG1 + ∫V dP − ln f° (held above MELT_WATER_PMAX, and from 1 bar down), lnphi: ln φ of
#     pure water at min(P, MELT_WATER_PMAX)
@inline function melt_water_constants(P, T, lnphi)
    F  = float_type(P, T)
    d  = MELT_WATER
    q  = clamp(P, convert(F, 1 / GPA_TO_BAR), convert(F, MELT_WATER_PMAX))
    lf = log(q * convert(F, GPA_TO_BAR)) + lnphi
    k  = convert(F, d.Kp); K0 = convert(F, d.K0)
    iV = 1000 * convert(F, d.V0) * K0 / (k - 1) * ((1 + k * q / K0)^(1 - 1 / k) - 1)       # ∫V dP [J/mol]
    RT = convert(F, R_GAS) * T
    L  = max(zero(F), (convert(F, d.dH1) - T * convert(F, d.dS1) + iV) / RT - lf)
    K2 = exp(-(convert(F, d.dH2) - T * convert(F, d.dS2)) / RT)
    return L, K2
end


# Melt water term (the water law alone: the melt's water capacity; with carbon the joined melt, melt_joined.jl)
# ======================================================================================================

struct MeltWaterTerm{F<:Real}
    phi::F          # melt fraction (silicate)
    Og::F           # oxygens of the dry melt [mol O / g dry melt]
    L::F            # cost of water in the dry melt [RT]
    K2::F           # H2O + O = 2 OH
    A::F            # size of the silicate unit
    nfull::F        # n of the full melt (NaN past the merging)
    lafull::F       # ln a where the melt is full (NaN past the merging)
end

# --- Oxygens of the dry melt [mol O / g]
@inline melt_oxygens(n) = 2n[OX.SiO2] + 3n[OX.Al2O3] + n[OX.FeO] + n[OX.MgO] + n[OX.CaO] + n[OX.Na2O] + 3n[OX.Cr2O3]

# --- Pure water's ln φ at min(P, MELT_WATER_PMAX). Above it: ZD09 there plus the point's shift (the shift is held from
#     PURE_PCAP up, so it is the point's own)
MeltWaterTerm(p::Point, pc::PointConstants, ::Settings) = _melt_water_term(p, p.P > convert(float_type(p.P), MELT_WATER_PMAX) ?
    lnphi_H2O_pure(convert(float_type(p.P), MELT_WATER_PMAX * GPA_TO_BAR), p.T) + pc.dlnφ[SP.H2O] : pc.lnphi_H2O)
MeltWaterTerm(p::Point) = _melt_water_term(p,
    _lnphi_water(min(p.P, convert(float_type(p.P), MELT_WATER_PMAX)) * convert(float_type(p.P), GPA_TO_BAR), p.T))

function _melt_water_term(p::Point, lnphi)
    L, K2 = melt_water_constants(p.P, p.T, lnphi)
    F  = promote_type(typeof(L), typeof(p.phi))
    A  = convert(F, MELT_WATER.A)
    cx = mw_coexist_fast(L, K2, A, mw_crit_at(K2)...)
    nf = cx === nothing ? convert(F, NaN) : convert(F, cx.poor)
    lf = cx === nothing ? convert(F, NaN) : convert(F, cx.la)
    return MeltWaterTerm{F}(p.phi, melt_oxygens(oxide_moles(p.melt)), L, K2, A, nf, lf)
end

# --- n at ln a (primal): the full melt's at and above its ln a, the water-poor root below; past the merging the one root
@inline function _mw_n(t::MeltWaterTerm{F}, l) where {F}
    isnan(t.lafull) || return l >= t.lafull ? t.nfull : mw_poor_root(l, t.L, t.K2, t.A)[1]
    return l > -oftype(l, 1e-9) ? convert(F, MW_NMAX) : min(mw_mixed_root(l, t.L, t.K2, t.A)[1], convert(F, MW_NMAX))
end

# --- First-order slope of a quantity Q(n) in ln a (dual la), through d ln n/d ln a: none where the melt is full
@inline _mw_tangent(t::MeltWaterTerm, Q, dlnQ, n, la, l) =
    la === l || (!isnan(t.lafull) && l >= t.lafull) ? Q * one(la) : Q * (1 + (la - l) * dlnQ / mw_water(n, t.L, t.K2, t.A)[2])

# --- Dissolved water at ln a_H2O = la: molecular H2O and OH [wt% H2O]
@inline function solubility(t::MeltWaterTerm{F}, la) where {F}
    l = min(primal(la), zero(F)); n = _mw_n(t, l); x = mw_species(n, t.K2)
    g = n / (1 - n) * t.Og * convert(F, SPECIES_MASS.H2O); W = 100g / (1 + g)
    W = _mw_tangent(t, W, 1 / (1 - n) / (1 + g), n, la, l)                    # d ln W/d ln n = 1/((1 − n)(1 + g))
    h = x.Xm / (x.Xm + x.XOH / 2)
    return (H2O = W * h, OH = W * (1 - h))
end

# --- Hydrogen dissolved as water [mol H / g point], per gram of silicate melt (phi), so a melt past the merging takes any amount
@inline function hydrogen(t::MeltWaterTerm{F}, la) where {F}
    l = min(primal(la), zero(F)); n = _mw_n(t, l)
    return _mw_tangent(t, 2t.phi * t.Og * n / (1 - n), 1 / (1 - n), n, la, l)
end
