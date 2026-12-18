# Volatiles dissolved in melts. r: mol dissolved per mol of melt oxides, f: the species' fugacity [bar].
#
#   Every species:  ln K = −ΔG°/RT,  ΔG° = ΔH − T ΔS + ΔCp [(T − T0) − T ln(T/T0)] + ΔV exp(α (T − T0)) w(P)
#
#   CO:   r = K f
#   CO2:  CO2 + 2 O⁻ = CO3²⁻ + O⁰, two non-bridging oxygens give a carbonate and a bridging one:
#             r O⁰ / (O⁻)² = K′ f,   K′ = K exp(c_Ca X_Ca),   O⁻ = 2 (M − r),   O⁰ = 2N − M + r
#         N: tetrahedra (Si + Al), M: modifier oxides (less the Al2O3 they charge-balance), X_Ca: CaO + Na2O in the modifiers.
#         Melt alone (experiments): M and N are the glass', a quadratic in r (carbonate_closed).
#         Melt with its solid (mantle): each CO2 brings an MgO or CaO, olivine + CO2 = orthopyroxene + MgCO3(melt), so
#         M → M (1 − r) + r, N → N (1 − r) and the same equation gives
#             r/(1 − r) = K′ f G / (1 − a),   G = 4 M²/(2N − M),   a = f / f(carbonate liquid)
#         a: the carbonate's activity, its units mixing ideally with the silicate's polymers. At a = 1 the melt is all
#         carbonate, r = 1 (X_CO2 = 0.5).
#
# w(P) = ∫ΔV dP / ΔV(1 bar) [bar]: the compression of the volume CO2 takes in the solid, MgCO3 + ½ Mg2Si2O6 = Mg2SiO4 + CO2,
# from the solids' equations of state (15.7 cm³/mol at 1 bar, 10.3 at 135 GPa). Melt data stop at 6 GPa. CO2 takes the
# reaction's volume as its ΔV; for the other species its shape is an analogy, with a ΔV of their own.
# ======================================================================================================
# ======================================================================================================

const MELT_T0 = 1700.0                                       # K, reference of ΔCp and α
const CARB_DV = MAG_DATA.V0 + EN_DATA.V0 / 2 - FO_DATA.V0    # J/bar, ΔV of the carbonate reaction at 1 bar


# Incorporation constant
# ======================================================================================================

# --- ΔV shape at T_REF, normalised to its 1-bar volume [bar]
@inline function melt_compression(Pbar, ::Type{F} = float_type(Pbar)) where {F}
    T  = convert(F, T_REF)
    V0 = convert(F, CARB_DV)
    return (gibbs_volume(Pbar, T, MAG_DATA) + gibbs_volume(Pbar, T, EN_DATA) / 2 - gibbs_volume(Pbar, T, FO_DATA)) / V0
end

# --- A law's constant in the working type (kept as it is when differentiated: the fit)
@inline _law(::Type{F}, v::AbstractFloat) where {F} = convert(F, v)
@inline _law(::Type, v::ForwardDiff.Dual) = v

# --- −ΔG°/RT of a law d = (ΔH [J/mol], ΔS [J/mol/K], ΔCp [J/mol/K], ΔV [J/bar], α [1/K], cCa [-])
@inline function lnK_melt(Pbar, T, d)
    F  = float_type(Pbar, T)
    T0 = convert(F, MELT_T0)
    ΔT = T - T0
    ΔG = _law(F, d.ΔH) - T * _law(F, d.ΔS) + _law(F, d.ΔCp) * (ΔT - T * log(T / T0)) +
         _law(F, d.ΔV) * exp(_law(F, d.α) * ΔT) * melt_compression(Pbar)
    return -ΔG / (convert(F, R_GAS) * T)
end


# CO2: melt structure
# ======================================================================================================

# --- δ ln(1 + exp(v/δ)): v where positive, smoothly to 0
@inline _softplus(v, δ) = (z = v / δ; δ * (z > 0 ? z + log(1 + exp(-z)) : log(1 + exp(z))))

# --- (N, M, X_Ca) of a melt from its oxide moles (OX order); Cr2O3 as Al2O3
@inline function melt_network(n::SVector{N_OXIDES,F}) where {F}
    R3  = n[OX.Al2O3] + n[OX.Cr2O3]
    Ca  = n[OX.CaO] + n[OX.Na2O]
    mod = Ca + n[OX.MgO] + n[OX.FeO]
    s   = sum(n)
    return (N = (n[OX.SiO2] + 2R3) / s, M = (mod - R3) / s, Ca = Ca / max(mod, floatmin(F)))
end

# --- r of a melt without solid, l = ln(K′ f): (1 − q) r² + (2N − M + 2qM) r − q M² = 0, q = 4 K′ f
@inline function carbonate_closed(N, M, l)
    q = 4exp(l)
    b = 2N - M + 2q * M
    D = sqrt(b^2 + 4 * (1 - q) * q * M^2)
    return b >= 0 ? 2q * M^2 / (b + D) : (D - b) / (2 * (1 - q))
end

# --- ln G of a melt with its solid. 2N − M → 0 at olivine's composition, which a melt with olivine does not pass, and
#     M → 0 in melts whose Al takes every modifier: both kept positive
@inline function ln_carbonate_sites(N::F, M::F) where {F}
    return log(convert(F, 4)) + 2log(_softplus(M, convert(F, 0.02))) - log(_softplus(2N - M, convert(F, 0.05)))
end

# --- ln r of a melt with its solid: lx = ln(K′ f G), la = ln a. 1 − a goes smoothly to 0 (width 0.02): r → 1, never above
@inline function ln_carbonate_open(lx::F, la::F) where {F}
    δ  = convert(F, 0.02)
    s  = 1 - exp(min(la, convert(F, 5)))                                                          # 1 − a
    z  = s / δ
    ls = z > 37 ? log(s) : log(δ) + (z > 0 ? log(z + log(1 + exp(-z))) : z > -20 ? log(log(1 + exp(z))) : z)
    u  = ls - lx                                                                                  # ln((1 − r)/r)
    return u > 37 ? -u : u > 0 ? -u - log(1 + exp(-u)) : -log(1 + exp(u))                         # 37: below rounding
end


# CO2: the carbonate liquid
# ======================================================================================================

# --- Solidus of carbonated peridotite [K] (Dasgupta & Hirschmann 2010, piecewise linear; held below 3 GPa, extrapolated
#     above 20): where carbonate liquid and solid carbonate are equally stable
@inline function carbonate_solidus(Pbar)
    F = float_type(Pbar)
    P = Pbar / convert(F, GPA_TO_BAR)
    t = P <= 3  ? convert(F, 973) :
        P <= 5  ? 973 + convert(F, 71.5) * (P - 3) :
        P <= 7  ? 1116 + convert(F, 40.5) * (P - 5) :
        P <= 10 ? 1197 + convert(F, 25.67) * (P - 7) :
        P <= 15 ? 1274 + convert(F, 23.8) * (P - 10) :
        P <= 20 ? 1393 + convert(F, 16.8) * (P - 15) : 1477 + convert(F, 14.6) * (P - 20)
    return t + convert(F, T_ZERO_C)
end

# --- ln a at a_C = fO2 = 1: f_CO2 over that of the carbonate liquid, which is the solid carbonate's (EMOG) shifted by its
#     melting, (ΔHf/R)(1/T − 1/T_solidus)
@inline function lnB_carbonate_liquid(Pbar, T, logfO2_emog, ΔHf)
    F = float_type(Pbar, T)
    return -convert(F, LN10) * logfO2_emog - _law(F, ΔHf) / convert(F, R_GAS) * (1 / T - 1 / carbonate_solidus(Pbar))
end
