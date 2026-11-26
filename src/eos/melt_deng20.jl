# Deng et al. (2020, Nat. Commun. 11:2007) EoS of Fe-bearing silicate melt.
# Computes the pressure extension of the volume term in the melt oxybarometer, 
# ∫ΔV dP with ΔV = V(FeO1.5) − V(FeO) per mole of Fe.
# ======================================================================================================
# ======================================================================================================

# --- Two melt iron amounts [Fe/(Fe+Mg) = 12.5 % and 25 %]  for two oxidation states reduced (R) and oxidized (O)
#     V0 [Å³/cell], K0 [GPa], Kp, Kpp [GPa⁻¹], nFe = Fe atoms per cell
const DENG20_R12 = (V0 = 1180.10, K0 = 26.76, Kp = 2.80, Kpp = 0.01,  a = 35.70, b = 71.10, c = 36.60)   # Mg14Fe2Si16O48
const DENG20_O12 = (V0 = 1204.69, K0 = 23.18, Kp = 3.22, Kpp = 0.01,  a = 34.53, b = 68.64, c = 35.27)   # Mg14Fe2Si16O49
const DENG20_R25 = (V0 = 1192.01, K0 = 23.95, Kp = 3.32, Kpp = -0.01, a = 31.35, b = 62.49, c = 32.47)   # Mg12Fe4Si16O48
const DENG20_O25 = (V0 = 1256.73, K0 = 16.13, Kp = 4.58, Kpp = -0.18, a = 30.38, b = 59.11, c = 29.65)   # Mg12Fe4Si16O50
const DENG20_FE12_FIT = (red = DENG20_R12, ox = DENG20_O12, nFe = 2, FeMg = 0.125)
const DENG20_FE25_FIT = (red = DENG20_R25, ox = DENG20_O25, nFe = 4, FeMg = 0.25)

# --- Reference temperature, lower integration limit (1 bar), volume bracket, root iterations
const DENG20_T0    = 3000.0
const DENG20_P1    = 1.0e-4                # GPa
const DENG20_VLO   = 400.0                 # Å³
const DENG20_VHI   = 1400.0                # Å³
const DENG20_MAXIT = 100
const DENG20_XTOL  = 1e-13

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

# --- Volume [Å³] at pressure P [GPa]: bracketed Newton on [VLO, VHI]; NaN if no root
function _deng_volume(P, T, d)
    F  = float_type(P, T)
    vl = convert(F, DENG20_VLO)
    vh = convert(F, DENG20_VHI)
    rl = first(_deng_pressure(vl, T, d)) - P
    rl * (first(_deng_pressure(vh, T, d)) - P) > 0 && return convert(F, NaN)
    xtol = max(convert(F, DENG20_XTOL), 4eps(F))
    v = (vl + vh) / 2
    for _ in 1:DENG20_MAXIT
        Pv, dP = _deng_pressure(v, T, d)
        r = Pv - P
        if sign(r) == sign(rl)
            vl, rl = v, r
        else
            vh = v
        end
        vn = v - r / dP
        (isfinite(vn) && min(vl, vh) < vn < max(vl, vh)) || (vn = (vl + vh) / 2)
        conv = abs(vn - v) <= xtol * vn
        v = vn
        conv && break
    end
    # Final Newton step: exact implicit derivative for AD
    Pv, dP = _deng_pressure(v, T, d)
    return v - (Pv - P) / dP
end

# --- Integrate to desired pressure [GPa Å³]
@inline function _deng_VdP(P, T, d)
    P1 = convert(float_type(P), DENG20_P1)
    v1 = _deng_volume(P1, T, d)
    v  = _deng_volume(P, T, d)
    return P * v - P1 * v1 - (_deng_work(v, T, d) - _deng_work(v1, T, d))
end


# Volume term of the melt oxybarometer
# ======================================================================================================

# --- ∫ bar ΔV dP of one fit [J per mole Fe]
@inline function deng20_dV_integral(Pbar, T, fit)
    F   = float_type(Pbar, T)
    P   = Pbar * convert(F, BAR_TO_GPA)
    Tf  = convert(F, T)
    ox  = to_type(F, fit.ox)
    red = to_type(F, fit.red)
    return (_deng_VdP(P, Tf, ox) - _deng_VdP(P, Tf, red)) * convert(F, DENG20_TO_J) / fit.nFe
end

# --- J per mole Fe of a melt with Fe/(Fe+Mg) = FeMg. Interpolates linearly between the two model volume fits.
function melt_iron_dV_integral(Pbar, T, FeMg, model::MeltVolumeModel)
    # One result type for every branch
    F = float_type(Pbar, T, FeMg)
    model == DENG20_FE12 && return convert(F, deng20_dV_integral(Pbar, T, DENG20_FE12_FIT))
    model == DENG20_FE25 && return convert(F, deng20_dV_integral(Pbar, T, DENG20_FE25_FIT))
    lo, hi = convert(F, DENG20_FE12_FIT.FeMg), convert(F, DENG20_FE25_FIT.FeMg)
    w = clamp((FeMg - lo) / (hi - lo), 0, 1)
    return convert(F, (1 - w) * deng20_dV_integral(Pbar, T, DENG20_FE12_FIT) + w * deng20_dV_integral(Pbar, T, DENG20_FE25_FIT))
end
