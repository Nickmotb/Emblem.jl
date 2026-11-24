# Iron terms of the oxygen balance. Returns the O-excess demand of both phases at given P, T, and log10 fO2.
#   Solid: signed, [all metal] (-) <- [all ferrous] (0) -> [all ferric] (+)
#   Melt:  Only a sink, thus positive demand.
# ==============================================================================================================
# ==============================================================================================================

# --- Hirschmann (2022) melt oxybarometer (eq. 21)
const HIRSCHMANN22 = (a = 0.1917, b = -1.961, c = 4158.1, ΔCp = 33.25, T0 = 1673.15,
                      y1 = -520.46, y3 = 494.39, y4 = 1838.34, y5 = 2888.48, y8 = -1245.09, y9 = -1156.86)

# --- Cations per oxide formula, OX order (SiO2, MgO, FeO, CaO, Al2O3, Na2O, Cr2O3)
const OX_CATIONS = SVector(1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)

# --- Molar masses of the oxides in OX order [g/mol]
const OX_MASS = SVector(ntuple(i -> getfield(OXIDE_MASS, keys(OX)[i]), N_OXIDES))

# --- Slope of the solid curve's artifact edge in log10(R/(1−R)) (follows the melt's law 1/a)
const SOLID_EXTRAP_SLOPE = 1 / HIRSCHMANN22.a


# Composition helpers
# ======================================================================================================

# --- Oxide moles per gram of phase, OX order
@inline oxide_moles(c::Composition) = c.w ./ OX_MASS

# --- Fe moles per gram of phase
@inline iron_moles(c::Composition) = c[OX.FeO] / OX_MASS[OX.FeO]

# --- Molar Fe/(Fe+Mg)
@inline function FeMg(c::Composition)
    n = oxide_moles(c)
    return n[OX.FeO] / (n[OX.FeO] + n[OX.MgO])
end


# Melt
# ======================================================================================================

struct MeltIronTerm{F<:Real}
    cap::F      # all Fe ferric: ½ nFe M_O [g O / g point]
    logK::F     # log10(Fe³⁺/Fe²⁺) = a f − logK
end

function MeltIronTerm(Pbar, T, phi, melt::Composition, model::MeltVolumeModel)
    h   = HIRSCHMANN22
    n   = oxide_moles(melt)
    N   = sum(OX_CATIONS .* n)                                  # single-cation basis
    XSi, XMg, XCa = n[OX.SiO2] / N, n[OX.MgO] / N, n[OX.CaO] / N
    XAl, XNa      = 2n[OX.Al2O3] / N, 2n[OX.Na2O] / N
    Y   = h.y1 * XSi + h.y3 * XMg + h.y4 * XCa + h.y5 * XNa + h.y8 * XSi * XAl + h.y9 * XSi * XMg
    IDV = melt_iron_dV_integral(Pbar, T, FeMg(melt), model)    # J/mol Fe
    logK = -h.b - h.c / T + h.ΔCp / (R_GAS * LN10) * (1 - h.T0 / T - log(T / h.T0)) +
           IDV / (R_GAS * T * LN10) - Y / T
    cap  = phi * iron_moles(melt) * ATOMIC_MASS.O / 2
    F    = promote_type(typeof(cap), typeof(logK))
    return MeltIronTerm{F}(cap, logK)
end

# --- Excess O held at log10 fO2 = f:   cap·ρ/(1+ρ) with ρ = 10^(a f − logK)
#     (logistic form avoids overflow towards the edges)
@inline function oxygen(t::MeltIronTerm, f)
    z = HIRSCHMANN22.a * f - t.logK
    return z >= 0 ? t.cap / (1 + exp10(-z)) : t.cap * exp10(z) / (1 + exp10(z))
end

# --- Forward law: log10 fO2 of the melt holding `load` (−Inf at 0, Inf at cap)
@inline logfO2(t::MeltIronTerm, load) = (log10(load / (t.cap - load)) + t.logK) / HIRSCHMANN22.a


# Solid
# ======================================================================================================

struct SolidIronTerm{F<:Real,C<:SolidCurve}
    curve::C
    Ms::F           # solid mass fraction of the point
    stoich::F       # all Fe ferric: ½ nFe M_O [g O / g point]
    floor::F        # all Fe metal: |w_floor|·Ms [g O / g point], held as −floor
    upper::Bool     # room left between the scan top and the stoichiometric limit
    lnN::F          # log10(R/(1−R)) at the scan top
end

function SolidIronTerm(phi, solid::Composition, curve::SolidCurve)
    Ms     = 1 - phi
    stoich = Ms * iron_moles(solid) * ATOMIC_MASS.O / 2
    floor  = -curve.w_floor * Ms
    RN     = Ms > 0 ? curve.w[end] * Ms / stoich : zero(Ms)
    upper  = RN < 1 - 1e-9
    lnN    = upper && RN > 0 ? log10(RN / (1 - RN)) : zero(RN)
    F      = promote_type(typeof(Ms), typeof(stoich), typeof(floor), typeof(lnN))
    return SolidIronTerm{F,typeof(curve)}(curve, Ms, stoich, floor, upper, lnN)
end

# --- Linear interpolation on ascending knots
@inline function _lin(xs, ys, x)
    n = length(xs)
    x <= xs[1] && return oftype(x * ys[1], ys[1])
    x >= xs[n] && return oftype(x * ys[n], ys[n])
    k = searchsortedlast(xs, x)
    return ys[k] + (ys[k+1] - ys[k]) * (x - xs[k]) / (xs[k+1] - xs[k])
end

# --- Forward: log10 fO2 of the solid holding load s [g O / g point]
@inline function logfO2(t::SolidIronTerm, s)
    c = t.curve
    w = s / t.Ms
    w <= c.w[end] && return _lin(c.w, c.f, w)
    t.upper || return oftype(w * c.f[end], c.f[end])
    R = min(s / t.stoich, 1 - 1e-12)
    return c.f[end] + SOLID_EXTRAP_SLOPE * (log10(R / (1 - R)) - t.lnN)
end

# --- Excess O held at log10 fO2 = f
function oxygen(t::SolidIronTerm, f)
    c  = t.curve
    lo = -t.floor
    hi = t.stoich
    T  = typeof(f * t.Ms * c.w[1])
    (t.Ms > 0 && hi > lo) || return zero(T)
    logfO2(t, lo) >= f && return convert(T, lo)
    logfO2(t, hi) <= f && return convert(T, hi)
    if f <= c.f[end]                                   # Within the MAGEMin scan range
        k = searchsortedfirst(c.f, f)
        k == 1 && return convert(T, clamp(c.w[1] * t.Ms, lo, hi))
        w = c.w[k-1] + (c.w[k] - c.w[k-1]) * (f - c.f[k-1]) / (c.f[k] - c.f[k-1])
        return convert(T, clamp(w * t.Ms, lo, hi))
    end
    L = t.lnN + (f - c.f[end]) / SOLID_EXTRAP_SLOPE    # Within the extrapolated upper section
    return convert(T, clamp(t.stoich / (1 + exp10(-L)), lo, hi))
end
