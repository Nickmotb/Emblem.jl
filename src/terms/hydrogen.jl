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


# --- Melt water: three models, ln S blended across smoothstep windows in P (all evaluated per point, any melt):
#     - Sun & Yao (2026) below MELT_SY_P[1]: H2O data to P_H2O 2 GPa (their calibration edge), P clamped there;
#     - Burnham (1994; a = k X_w^2 on the 8-oxygen basis, eqs. 5-8, a against pure-water fugacity) from MELT_SY_P[2] to
#       MELT_GERYA_P[1], extrapolated above its 1 GPa calibration as in Hirschmann et al. (2009);
#     - Gerya et al. (2026, arXiv 2602.13820; transition-zone melting, 10-25 GPa) above MELT_GERYA_P[2]: ideal mixing,
#       a = X_H on a single-oxide-mole basis.
#     The windows are where the segments meet with S still rising with P (at a = 0.1 in a MORB, the lower window dips by
#     < 0.3 % per 0.01 GPa). The H2O/OH split keeps Sun & Yao's speciation.
const MELT_SY_P    = (0.1, 0.4)                              # GPa: Sun & Yao -> Burnham
const MELT_GERYA_P = (6.0, 10.0)                             # GPa: Burnham -> Gerya et al.
const BURNHAM_TMIN = 973.15                                  # K, low end of Burnham's calibration (700 C); held below

struct MeltWaterTerm{F<:Real}
    scale::F        # wt% → mol H / g point
    kSm::F          # ln S_H2O at a_H2O = 1 (Sun & Yao)
    kSo::F          # ln S_OH  at a_H2O = 1 (Sun & Yao)
    lnk::F          # Burnham ln k_w (eqs. 7-8)
    nuM::F          # 8-oxygen units per g anhydrous melt × M_H2O (Burnham)
    cB::F           # 6.52 - 2667/T (Burnham eq. 6)
    w::F            # Burnham weight against Sun & Yao
    noM::F          # oxide moles per g anhydrous melt × M_H2O (Gerya et al.)
    wG::F           # Gerya et al. weight against Burnham
end

# --- Burnham eq. 7 (albite melts), P [bar], T [K], in the working precision
@inline function _burnham_lnk_ab(P::F, T::F) where {F}
    c(x) = convert(F, x); L = log(P)
    return c(5.00) + L * (c(4.481e-8) * T^2 - c(1.51e-4) * T - c(1.137)) +
           L^2 * (c(1.831e-8) * T^2 - c(4.882e-5) * T + c(4.656e-2)) + c(7.80e-3) * L^3 - c(5.012e-4) * L^4 +
           T * (c(4.754e-3) - c(1.621e-6) * T)
end

@inline _smoothstep(x, (lo, hi)) = (u = clamp((x - lo) / (hi - lo), zero(x), one(x)); u^2 * (3 - 2u))

MeltWaterTerm(p::Point, ::PointConstants, ::Settings) = MeltWaterTerm(p)

# --- From the point alone (P, T, melt composition, phi in the scale only)
function MeltWaterTerm(p::Point)
    F   = float_type(p.P, p.T)
    sy  = SUNYAO26
    a   = map(v -> convert(F, v), sy.a)
    Pc  = min(p.P * convert(F, GPA_TO_BAR), convert(F, sy.Pmax))
    Tc  = max(p.T, convert(F, sy.Tmin))
    X   = oxide_fractions(p.melt)
    XNa, XAl = X[OX.Na2O], X[OX.Al2O3]
    kSm = a[1] * log(Pc) + a[2] * log(Tc) + a[3] * Pc^2 / Tc + (a[4] * sqrt(Pc) + a[5]) * XNa / Tc
    kSo = a[6] * log(Pc) + a[7] * log(Tc) + (a[8] + a[9] * XAl + a[10] * XNa) * Pc / Tc
    # Burnham: 8-oxygen units and hydroxy-aluminate complexes ((Na)AlSi3O8, CaAl2Si2O8) per unit (eq. 8)
    n   = oxide_moles(p.melt)
    nO  = 2n[OX.SiO2] + n[OX.MgO] + n[OX.FeO] + n[OX.CaO] + 3n[OX.Al2O3] + n[OX.Na2O] + 3n[OX.Cr2O3]
    nu  = nO / 8
    nAl, nNa = 2n[OX.Al2O3], 2n[OX.Na2O]
    alk = min(nNa, nAl); an = min(n[OX.CaO], max(nAl - alk, zero(nAl)) / 2)
    Tb  = max(p.T, convert(F, BURNHAM_TMIN))
    lnk = _burnham_lnk_ab(max(p.P * convert(F, GPA_TO_BAR), one(F)), Tb) + convert(F, 0.47) * (1 - (alk + an) / nu)
    nuM = nu * convert(F, SPECIES_MASS.H2O)
    cB  = convert(F, 6.52) - convert(F, 2667) / Tb
    noM = sum(n) * convert(F, SPECIES_MASS.H2O)
    w   = _smoothstep(p.P, map(v -> convert(F, v), MELT_SY_P))
    wG  = _smoothstep(p.P, map(v -> convert(F, v), MELT_GERYA_P))
    scale = p.phi * _wt_to_molH(F)
    G = promote_type(typeof(scale), typeof(kSm), typeof(kSo), typeof(lnk), typeof(w), typeof(noM))
    return MeltWaterTerm{G}(scale, kSm, kSo, lnk, nuM, cB, w, noM, wG)
end

# --- Burnham dissolved water [wt%] at ln a: X_w from a = k X^2 (X <= 1/2) or a = k/4 exp(cB (X - 1/2))
@inline function _burnham_wt(t::MeltWaterTerm{F}, la) where {F}
    lr = la - t.lnk                                                   # ln(a/k)
    X  = lr <= log(convert(F, 0.25)) ? exp(lr / 2) : convert(F, 0.5) + (lr - log(convert(F, 0.25))) / t.cB
    r  = min(X, convert(F, 0.999)) / (1 - min(X, convert(F, 0.999))) * t.nuM   # g H2O per g anhydrous melt
    return 100 * r / (1 + r)
end

# --- Gerya et al. (2026) dissolved water [wt%] at ln a: ideal mixing, X_H = a on a single-oxide-mole basis
@inline function _gerya_wt(t::MeltWaterTerm{F}, la) where {F}
    X = min(exp(la), convert(F, 0.999))
    r = X / (1 - X) * t.noM                                           # g H2O per g anhydrous melt
    return 100 * r / (1 + r)
end

# --- Dissolved water at ln a_H2O = la: molecular H2O and OH [wt% H2O]
@inline function solubility(t::MeltWaterTerm{F}, la) where {F}
    a  = SUNYAO26.a
    Sm = exp(convert(F, a[1]) * la + t.kSm); So = exp(convert(F, a[6]) * la + t.kSo)
    iszero(t.w) && return (H2O = Sm, OH = So)
    lB = iszero(t.wG) ? log(_burnham_wt(t, la)) :
         isone(t.wG)  ? log(_gerya_wt(t, la)) : (1 - t.wG) * log(_burnham_wt(t, la)) + t.wG * log(_gerya_wt(t, la))
    S  = exp((1 - t.w) * log(Sm + So) + t.w * lB)
    f  = Sm / (Sm + So)
    return (H2O = S * f, OH = S * (1 - f))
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
