# Iron terms of the oxygen balance: excess oxygen [g O / g point] held by the iron of both phases, with its slope.
#   Solid: signed, [all metal] (-) <- [all ferrous] (0) -> [all ferric] (+), along its curve of log10 fO2 and load.
#   Melt:  a sink, thus positive.
# ==============================================================================================================
# ==============================================================================================================

# --- Hirschmann (2022) melt oxybarometer (eq. 21)
const HIRSCHMANN22 = (a = 0.1917, b = -1.961, c = 4158.1, ΔCp = 33.25, T0 = 1673.15,
                      y1 = -520.46, y3 = 494.39, y4 = 1838.34, y5 = 2888.48, y8 = -1245.09, y9 = -1156.86)

# --- log10(R/(1−R)) of the solid per log10 fO2 above its curve's last node (the melt's law)
const SOLID_EXTRAP_SLOPE = HIRSCHMANN22.a


# Melt
# ======================================================================================================

# --- No melt in the point
@inline no_melt(p::Point) = iszero(primal(p.phi))

struct MeltIronTerm{F<:Real}
    cap::F      # all Fe ferric: ½ nFe M_O [g O / g point]
    logK::F     # log10(Fe³⁺/Fe²⁺) = a f − logK
end

function MeltIronTerm(p::Point)
    T, phi, melt = p.T, p.phi, p.melt
    F   = float_type(p.P, T, phi, melt[1])
    no_melt(p) && return MeltIronTerm{F}(zero(F), zero(F))
    Pbar = p.P * convert(F, GPA_TO_BAR)
    h   = to_type(F, HIRSCHMANN22)
    n   = oxide_moles(melt)
    N   = sum(SVector{N_OXIDES,F}(OX_CATIONS) .* n)             # single-cation basis
    XSi, XMg, XCa = n[OX.SiO2] / N, n[OX.MgO] / N, n[OX.CaO] / N
    XAl, XNa      = 2n[OX.Al2O3] / N, 2n[OX.Na2O] / N
    Y    = h.y1 * XSi + h.y3 * XMg + h.y4 * XCa + h.y5 * XNa + h.y8 * XSi * XAl + h.y9 * XSi * XMg
    RL   = convert(F, R_GAS) * convert(F, LN10)
    logK = -h.b - h.c / T + h.ΔCp / RL * (1 - h.T0 / T - log(T / h.T0)) +
           melt_iron_dV_integral(Pbar, T) / (RL * T) - Y / T
    return MeltIronTerm{F}(phi * iron_moles(melt) * convert(F, ATOMIC_MASS.O) / 2, logK)
end

# --- Excess O held at log10 fO2 = f, and its slope:   cap·ρ/(1+ρ) with ρ = 10^(a f − logK)
@inline function oxygen(t::MeltIronTerm{F}, f) where {F}
    a = convert(F, HIRSCHMANN22.a)
    r = logistic(convert(F, LN10) * (a * f - t.logK))
    return t.cap * r, t.cap * r * (1 - r) * a * convert(F, LN10)
end


# Solid
# ======================================================================================================

# The curve has nearly vertical stretches (iron–wüstite, reactions at one fO2: the load changes, log10 fO2 does not). A position
# σ = f + w/ω along it gives both, the slopes of neither above 1: the solver moves in σ.
struct SolidIronTerm{F<:Real,C<:SolidFeCurve}
    curve::C
    Ms::F           # solid mass fraction of the point
    stoich::F       # all Fe ferric: ½ nFe M_O [g O / g point]
    floor::F        # all Fe metal: |w_floor|·Ms [g O / g point], held as −floor
    ω::F            # load per log10 fO2 along the curve [g O / g solid]
    lnN::F          # ln(R/(1−R)) at the curve's last node (Inf: no iron left to oxidise)
end

function SolidIronTerm(p::Point, curve::SolidFeCurve)
    Ms     = 1 - p.phi
    F      = promote_type(typeof(Ms), eltype(curve.w), float_type(p.solid[1]))
    stoich = Ms * iron_moles(p.solid) * convert(float_type(Ms), ATOMIC_MASS.O) / 2
    w, f   = curve.w, curve.f
    R      = Ms > 0 ? w[end] * Ms / stoich : zero(F)
    lnN    = R >= 1 - convert(F, 1e-9) || !(Ms > 0) ? convert(F, Inf) : R > 0 ? log(R / (1 - R)) : zero(F)
    ω      = max(w[end] - w[1], floatmin(F)) / max(f[end] - f[1], one(F))
    return SolidIronTerm{F,typeof(curve)}(curve, Ms, stoich, -curve.w_floor * Ms, ω, lnN)
end

# --- Position of node k, and of log10 fO2 = f
@inline _node(t::SolidIronTerm, k) = t.curve.f[k] + t.curve.w[k] / t.ω
@inline position(t::SolidIronTerm, f) =
    t.Ms > 0 ? f + (f < t.curve.f[1] ? min(t.curve.w[1], t.curve.w_floor) : _lin(t.curve.f, t.curve.w, f)) / t.ω : f

"""
    along(t::SolidIronTerm, σ) -> (f, df, O, dO)

log10 fO2 and excess oxygen of the solid's iron at the position `σ` on its curve, with their slopes in `σ`.
"""
@inline function along(t::SolidIronTerm{F}, σ) where {F}
    G = promote_type(F, typeof(σ))
    t.Ms > 0 || return convert(G, σ), one(G), zero(G), zero(G)
    f, w = t.curve.f, t.curve.w
    n    = length(w)
    if σ >= _node(t, n)                                         # above the scan: Fe³⁺/Fe²⁺ as in a melt
        f1 = f[n] + (σ - _node(t, n))
        isfinite(t.lnN) || return f1, one(G), convert(G, min(w[n] * t.Ms, t.stoich)), zero(G)
        k  = convert(F, LN10 * SOLID_EXTRAP_SLOPE)
        r  = logistic(t.lnN + k * (f1 - f[n]))
        return f1, one(G), t.stoich * r, t.stoich * k * r * (1 - r)
    elseif σ <= _node(t, 1)                                     # below: the rest of the iron to metal at the first node's fO2
        v = w[1] + t.ω * (σ - _node(t, 1))
        w0 = min(w[1], t.curve.w_floor)
        v > w0 && return convert(G, f[1]), zero(G), v * t.Ms, convert(G, t.ω * t.Ms)
        return σ - w0 / t.ω, one(G), convert(G, w0 * t.Ms), zero(G)
    end
    a, b = 1, n
    while b - a > 1
        m = (a + b) ÷ 2
        _node(t, m) <= σ ? (a = m) : (b = m)
    end
    h  = 1 / (_node(t, b) - _node(t, a))
    x  = (σ - _node(t, a)) * h
    df, dw = f[b] - f[a], w[b] - w[a]
    O  = (w[a] + x * dw) * t.Ms
    O >= t.stoich && return f[a] + x * df, df * h, convert(G, t.stoich), zero(G)
    return f[a] + x * df, df * h, O, dw * h * t.Ms
end

# --- Linear interpolation on ascending knots
@inline function _lin(xs, ys, x)
    n = length(xs)
    x <= xs[1] && return oftype(x * ys[1], ys[1])
    x >= xs[n] && return oftype(x * ys[n], ys[n])
    k = searchsortedlast(xs, x)
    return ys[k] + (ys[k+1] - ys[k]) * (x - xs[k]) / (xs[k+1] - xs[k])
end
