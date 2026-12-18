# Deng et al. (2020, Nat. Commun. 11:2007) EoS of Fe-bearing silicate melt, and its Zhang et al. (2024) refit.
# Computes the pressure extension of the volume term in the melt oxybarometer, 
# ∫ΔV dP with ΔV = V(FeO1.5) − V(FeO) per mole of Fe.
# ======================================================================================================
# ======================================================================================================

# --- Two melt iron amounts [Fe/(Fe+Mg) = 12.5 % and 25 %]  for two oxidation states reduced (R) and oxidized (O)
#     V0 [Å³/cell], K0 [GPa], Kp, Kpp [GPa⁻¹], nFe = Fe atoms per cell
#     Full precision, from Deng's fit as used by Hirschmann (2022, supplement mmc2: Deng20EOSparams.xlsx). ΔV is a
#     small difference of two cell volumes far below the 3000 K reference: rounding R12 (a 35.70, K0 26.76) moved
#     the 3 GPa / 1573 K pressure term by +0.12 log units.
const DENG20_R12 = (V0 = 1180.11401, K0 = 26.9471386, Kp = 2.80253187, Kpp = 0.0123134724,  a = 35.7939748, b = 71.1031367, c = 36.5954523)   # Mg14Fe2Si16O48
const DENG20_O12 = (V0 = 1204.76365, K0 = 23.1953006, Kp = 3.21608936, Kpp = 0.0093401831,  a = 34.5261639, b = 68.6442962, c = 35.2706912)   # Mg14Fe2Si16O49
const DENG20_R25 = (V0 = 1192.01107, K0 = 23.9543576, Kp = 3.32104996, Kpp = -0.0089124970, a = 31.3471268, b = 62.4852001, c = 32.4675829)   # Mg12Fe4Si16O48
const DENG20_O25 = (V0 = 1256.72718, K0 = 16.1261390, Kp = 4.58401190, Kpp = -0.1771529539, a = 30.3841426, b = 59.1095015, c = 29.6497139)   # Mg12Fe4Si16O50

# --- Zhang et al. (2024, Sci. Adv. 10:eadp1752) 'fit 1' (Table S4): K0, K' of both oxidation states refit to glasses
#     quenched from 1 bar to 71 GPa, on the Deng 12.5 % EoS. V0, K'' and the thermal pressure are Deng's, at full
#     precision: Table S4 prints them rounded, which takes the 1-bar ΔV at 1773 K from 6.7 to 5.2 cm³/mol (paper ~7.0).
const ZHANG24_R12 = merge(DENG20_R12, (K0 = 24.22, Kp = 3.382))
const ZHANG24_O12 = merge(DENG20_O12, (K0 = 21.35, Kp = 3.626))

# --- Reference temperature, lower integration limit (1 bar), volume bracket, root iterations
const DENG20_T0    = 3000.0
const DENG20_P1    = 1.0e-4                # GPa
const DENG20_VLO   = 400.0                 # Å³
const DENG20_VHI   = 1400.0                # Å³
const DENG20_MAXIT = 100
const DENG20_XTOL  = 1e-4                  # relative step before the final Newton step (which squares what is left)

# --- Split path above TC: the fit has no 1-bar liquid above ~4040-4290 K (thermal pressure > 1 bar at every volume).
#     1 bar → PR is integrated at TC, PR → P at T. Exact at T ≤ TC; ≤ 0.02 log units in the 3600-3900 K overlap;
#     finite to ~7700 K (root at PR).
const DENG20_TC    = 3500.0                # K
const DENG20_PR    = 10.0                  # GPa

# --- Å³ GPa per cell → J per mole of cells
const DENG20_TO_J = 1e-24 * N_A * 1e3


# Equation of state
# ======================================================================================================

# --- BM4 coefficients: A, B
@inline _deng_AB(d) = (3(d.Kp - 4) / 2, 3(d.K0 * d.Kpp + (d.Kp - 4) * (d.Kp - 3) + 35 / oftype(d.K0, 9)) / 2)

# --- Thermal-pressure temperature factor (T − T0)·1e-3
@inline _deng_dT(T) = (T - convert(typeof(T), DENG20_T0)) / 1000


# --- Pressure [GPa] and its volume derivative at volume v [Å³], temperature T [K]
@inline function _deng_pressure(v, T, d)
    A, B = _deng_AB(d)
    x  = v / d.V0
    u  = 1 / cbrt(x)^2                  # x^(−2/3) = 1 + 2f (cbrt/sqrt: no Float64 exponents)
    u3 = u * sqrt(u)                    # u^(3/2)
    u5 = u * u3                         # u^(5/2)
    f  = (u - 1) / 2
    g  = 1 + A * f + B * f^2
    # Cold pressure [ 3 * K0 * f * (1+2f)^(5/2) * (1 + A f + B f²) ]
    Pc = 3d.K0 * f * u5 * g
    # Thermal pressure
    dT = _deng_dT(T)
    Pt = (d.a - d.b * x + d.c * x^2) * dT
    # dP/dv: dP/df · df/dv with df/dv = −u/(3v)
    dPdf = 3d.K0 * (u5 * g + 5f * u3 * g + f * u5 * (A + 2B * f))
    dPdv = -dPdf * u / (3v) + (-d.b + 2d.c * x) / d.V0 * dT
    return Pc + Pt, dPdv
end

# --- ∫P dv [GPa Å³]
@inline function _deng_work(v, T, d)
    A, B = _deng_AB(d)
    x = v / d.V0
    f = (1 / cbrt(x)^2 - 1) / 2
    Wc = -9d.K0 * d.V0 * (f^2 / 2 + A * f^3 / 3 + B * f^4 / 4)
    Wt = _deng_dT(T) * (d.a * v - d.b * v^2 / (2d.V0) + d.c * v^3 / (3d.V0^2))
    return Wc + Wt
end

# --- Volume [Å³] at pressure P [GPa]: Newton from the Murnaghan volume inside [VLO, VHI], the bracket filled by its own
#     iterates (pressure above P: the root is at a larger volume); NaN where it does not settle on a root
function _deng_volume(P, T, d)
    F  = float_type(P, T)
    vl = convert(F, DENG20_VLO)
    vh = convert(F, DENG20_VHI)
    xtol = max(convert(F, DENG20_XTOL), 4eps(F))
    # start: the Murnaghan volume at the thermal pressure of V0
    v = clamp(d.V0 / max(1 + d.Kp * (P - (d.a - d.b + d.c) * _deng_dT(T)) / d.K0, convert(F, 0.05))^(1 / d.Kp), vl, vh)
    for _ in 1:DENG20_MAXIT
        Pv, dP = _deng_pressure(v, T, d)
        r = Pv - P
        r > 0 ? (vl = v) : (vh = v)
        vn = v - r / dP
        (isfinite(vn) && vl < vn < vh) || (vn = (vl + vh) / 2)
        conv = abs(vn - v) <= xtol * vn
        v = vn
        conv && break
    end
    # Final Newton step: exact implicit derivative for AD; a step that is not small means no root was found
    Pv, dP = _deng_pressure(v, T, d)
    dv = (Pv - P) / dP
    return abs(dv) <= xtol * v ? v - dv : convert(F, NaN)
end

# --- ∫V dP from Pa to Pb along the isotherm T [GPa Å³]
@inline function _deng_VdP_iso(Pa, Pb, T, d)
    va = _deng_volume(Pa, T, d)
    vb = _deng_volume(Pb, T, d)
    return Pb * vb - Pa * va - (_deng_work(vb, T, d) - _deng_work(va, T, d))
end

# --- Integrate from 1 bar to desired pressure [GPa Å³]; split path above TC, its first leg (1 bar → PR at TC) held in d
@inline function _deng_VdP(P, T, d)
    F  = float_type(P, T)
    P1 = convert(F, DENG20_P1)
    Tc = convert(F, DENG20_TC)
    Pr = convert(F, DENG20_PR)
    T <= Tc && return _deng_VdP_iso(P1, P, T, d)
    P <= Pr && return _deng_VdP_iso(P1, P, Tc, d)
    return d.leg + _deng_VdP_iso(Pr, P, T, d)
end

# --- An EoS with the first leg of its split path, a constant of the fit
_deng_with_leg(d) = merge(d, (leg = _deng_VdP_iso(DENG20_P1, DENG20_PR, DENG20_TC, d),))


# Volume term of the melt oxybarometer
# ======================================================================================================

# --- The fits: both oxidation states, Fe atoms per cell, Fe/(Fe+Mg)
const DENG20_FE12_FIT = (red = _deng_with_leg(DENG20_R12),  ox = _deng_with_leg(DENG20_O12),  nFe = 2, FeMg = 0.125)
const DENG20_FE25_FIT = (red = _deng_with_leg(DENG20_R25),  ox = _deng_with_leg(DENG20_O25),  nFe = 4, FeMg = 0.25)
const ZHANG24_FIT     = (red = _deng_with_leg(ZHANG24_R12), ox = _deng_with_leg(ZHANG24_O12), nFe = 2, FeMg = 0.125)

# --- ∫ bar ΔV dP of one fit [J per mole Fe]
@inline function deng20_dV_integral(Pbar, T, fit)
    F   = float_type(Pbar, T)
    P   = Pbar * convert(F, BAR_TO_GPA)
    Tf  = convert(F, T)
    ox  = to_type(F, fit.ox)
    red = to_type(F, fit.red)
    return (_deng_VdP(P, Tf, ox) - _deng_VdP(P, Tf, red)) * convert(F, DENG20_TO_J) / fit.nFe
end

# --- J per mole Fe of a melt with Fe/(Fe+Mg) = FeMg. ZHANG24 (default) and the single Deng fits ignore FeMg;
#     DENG20_INTERP interpolates linearly between the two Deng fits.
function melt_iron_dV_integral(Pbar, T, FeMg, model::MeltVolumeModel)
    # One result type for every branch
    F = float_type(Pbar, T, FeMg)
    model == ZHANG24     && return convert(F, deng20_dV_integral(Pbar, T, ZHANG24_FIT))
    model == DENG20_FE12 && return convert(F, deng20_dV_integral(Pbar, T, DENG20_FE12_FIT))
    model == DENG20_FE25 && return convert(F, deng20_dV_integral(Pbar, T, DENG20_FE25_FIT))
    lo, hi = convert(F, DENG20_FE12_FIT.FeMg), convert(F, DENG20_FE25_FIT.FeMg)
    w = clamp((FeMg - lo) / (hi - lo), 0, 1)
    return convert(F, (1 - w) * deng20_dV_integral(Pbar, T, DENG20_FE12_FIT) + w * deng20_dV_integral(Pbar, T, DENG20_FE25_FIT))
end
