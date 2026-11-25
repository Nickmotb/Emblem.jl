# At a trial f = log10 fO2 and y = ln fH2 each returns the hydrogen it demands [mol H / g point].
#   Water activity: a_H2O = K_H2O fH2 √fO2 / (φ°_H2O P), capped at 1 (pure water).
#   Melt H2:        Henry's law of Hirschmann et al. (2012), an O-source (H2O − O).
#   Melt water:     molecular H2O + OH of Sun & Yao (2026) at P_H2O = a_H2O P.
#   Solid water:    capacity curve C(a_H2O), power law between nodes.
# ======================================================================================================
# ======================================================================================================

# --- ln(X_H2/f_H2) at 1 bar, ΔV [cm³/mol] (Table 2 / Fig. 4)
const HIRSCHMANN12_H2 = (basalt     = (lnK0 = -11.403, ΔV = 10.6),
                         andesite   = (lnK0 = -10.591, ΔV = 11.3),
                         peridotite = (lnK0 = -12.5,   ΔV = 10.6))

# --- Sun & Yao parameters: a1-a5 molecular H2O, a6-a10 OH; P clamp [bar], T clamp [K] (eq. 7 and Table 1)
const SUNYAO26 = (a = (0.807805, -0.700336, 2.949559e-6, -74.546597, 7146.275452,
                       0.449387, -0.360194, -0.308259,   2.984703,  -1.693710),
                  Pmax = 2.0e4, Tmin = 933.15)

# --- wt% H2O → mol H per g: 2 H per H2O
@inline _wt_to_molH(::Type{F}) where {F} = 2 / (100 * convert(F, SPECIES_MASS.H2O))


# Water activity
# ======================================================================================================

struct WaterActivity{F<:Real}
    c::F            #  aH2O = fH2O / phi / P --> ln aH2O = ln K_H2O − ln φ°_H2O − ln P_bar + ln fH2 + 0.5 ln fO2
                    #                                                                           |             |
                    #                                                     iterating variable:   y             f
end

WaterActivity(p::Point, pc::PointConstants, ::Settings) =
    WaterActivity(pc.lnK[SP.H2O] - pc.lnphi_H2O - log(p.P * convert(float_type(p.P), GPA_TO_BAR)))

# --- ln a_H2O at (y, f), at most 0
@inline function ln_aw(t::WaterActivity{F}, y, f) where {F}
    v = t.c + y + convert(F, LN10) * f / 2
    # at the cap: slope from below, also within rounding of it
    pv = primal(v)
    pv > 8eps(F) * (1 + abs(t.c)) && return zero(v)
    return pv > 0 ? v - pv : v
end


# Melt
# ======================================================================================================

# --- Melt H2
struct MeltH2Term{F<:Real}
    n_ox::F         # melt oxide moles [mol / g point]
    lnK::F          # ln(X_H2/f_H2) at (P, T)
    Xmax::F         # melt H2 mole-fraction ceiling
end

function MeltH2Term(p::Point, ::PointConstants, s::Settings)
    F    = float_type(p.P, p.T)
    d    = s.melt_H2 == H2_ANDESITE   ? to_type(F, HIRSCHMANN12_H2.andesite)   :
           s.melt_H2 == H2_PERIDOTITE ? to_type(F, HIRSCHMANN12_H2.peridotite) :
                                        to_type(F, HIRSCHMANN12_H2.basalt)
    Pbar = p.P * convert(F, GPA_TO_BAR)
    lnK  = d.lnK0 - d.ΔV * (Pbar - 1) / (10 * convert(F, R_GAS) * p.T)      # ΔV·P in cm³ bar = 0.1 J
    n_ox = p.phi * sum(oxide_moles(p.melt))
    G    = promote_type(typeof(n_ox), typeof(lnK), typeof(s.XH2_max))
    return MeltH2Term{G}(n_ox, lnK, s.XH2_max)
end

# --- Melt H2 mole fraction
@inline XH2(t::MeltH2Term, y) = softcap(exp(min(t.lnK + y, oftype(y, 50))), t.Xmax)

# --- Hydrogen dissolved as H2 [mol H / g point]
@inline function hydrogen(t::MeltH2Term, y)
    X = XH2(t, y)
    return 2t.n_ox * X / (1 - X)
end

# --- Excess oxygen, −1 O per H2 [g O / g point]
@inline oxygen(t::MeltH2Term{F}, y) where {F} = -convert(F, ATOMIC_MASS.O) * hydrogen(t, y) / 2


# --- Melt water (Sun & Yao 2026)
struct MeltWaterTerm{F<:Real}
    scale::F        # wt% → mol H / g point
    kSm::F          # ln S_H2O at a_H2O = 1
    kSo::F          # ln S_OH  at a_H2O = 1
end

function MeltWaterTerm(p::Point, ::PointConstants, ::Settings)
    F   = float_type(p.P, p.T)
    sy  = SUNYAO26
    a   = map(v -> convert(F, v), sy.a)
    Pc  = min(p.P * convert(F, GPA_TO_BAR), convert(F, sy.Pmax))
    Tc  = max(p.T, convert(F, sy.Tmin))
    X   = oxide_fractions(p.melt)
    XNa, XAl = X[OX.Na2O], X[OX.Al2O3]
    kSm = a[1] * log(Pc) + a[2] * log(Tc) + a[3] * Pc^2 / Tc + (a[4] * sqrt(Pc) + a[5]) * XNa / Tc
    kSo = a[6] * log(Pc) + a[7] * log(Tc) + (a[8] + a[9] * XAl + a[10] * XNa) * Pc / Tc
    scale = p.phi * _wt_to_molH(F)
    G = promote_type(typeof(scale), typeof(kSm), typeof(kSo))
    return MeltWaterTerm{G}(scale, kSm, kSo)
end

# --- Dissolved water at ln a_H2O = la: molecular H2O and OH [wt% H2O]
@inline function solubility(t::MeltWaterTerm{F}, la) where {F}
    a = SUNYAO26.a
    return (H2O = exp(convert(F, a[1]) * la + t.kSm), OH = exp(convert(F, a[6]) * la + t.kSo))
end

# --- Hydrogen dissolved as water [mol H / g point]
@inline function hydrogen(t::MeltWaterTerm, la)
    S = solubility(t, la)
    return t.scale * (S.H2O + S.OH)
end


# Solid
# ======================================================================================================

struct SolidWaterTerm{F<:Real,C<:SolidWaterCurve}
    curve::C
    scale::F        # wt% → mol H / g point
end

function SolidWaterTerm(p::Point, ::PointConstants, ::Settings, curve::SolidWaterCurve)
    scale = (1 - p.phi) * _wt_to_molH(float_type(p.phi))
    return SolidWaterTerm{typeof(scale),typeof(curve)}(curve, scale)
end

# --- Water capacity at ln a_H2O = la in [wt%]. Interpolation between nodes is a power law
@inline function capacity(t::SolidWaterTerm, la)
    xs, ys = t.curve.la, t.curve.lC
    n = length(xs)
    l = primal(la)                                             # at a node: slope from below
    l > xs[n] && return oftype(la * ys[n], exp(ys[n]))
    k = l <= xs[2] ? 1 : min(searchsortedlast(xs, l), n - 1)
    return exp(ys[k] + (ys[k+1] - ys[k]) * (la - xs[k]) / (xs[k+1] - xs[k]))
end

# --- Hydrogen held as solid water [mol H / g point]
@inline hydrogen(t::SolidWaterTerm, la) = t.scale * capacity(t, la)
