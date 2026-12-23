# Pure-fluid equations of state: Pitzer & Sterner (1994) for H2O and CO2 (ln φ, volume) and Brodholt & Wood (1993)
# water volume. PS94 water gives f_H2O to the solid water laws; PS94 H2O and CO2 are the fluid's pure-species
# references (pure_fluids.jl).
# ======================================================================================================
# ======================================================================================================


# Pitzer & Sterner (1994), J. Chem. Phys. 101, 3111, Table I
# ======================================================================================================

# --- c_i(T) = Σ_j C[i][j] T^(-4, -2, -1, 0, 1, 2)[j]; H2O
const PS94_H2O = (
    (0.0,               0.0,             0.24657688e+6,   0.51359951e+2,   0.0,             0.0),
    (0.0,               0.0,             0.58638965e+0,  -0.28646939e-2,   0.31375577e-4,   0.0),
    (0.0,               0.0,            -0.62783840e+1,   0.14791599e-1,   0.35779579e-3,   0.15432925e-7),
    (0.0,               0.0,             0.0,            -0.42719875e+0,  -0.16325155e-4,   0.0),
    (0.0,               0.0,             0.56654978e+4,  -0.16580167e+2,   0.76560762e-1,   0.0),
    (0.0,               0.0,             0.0,             0.10917883e+0,   0.0,             0.0),
    (0.38878656e+13,   -0.13494878e+9,   0.30916564e+6,   0.75591105e+1,   0.0,             0.0),
    (0.0,               0.0,            -0.65537898e+5,   0.18810675e+3,   0.0,             0.0),
    (-0.14182435e+14,   0.18165390e+9,  -0.19769068e+6,  -0.23530318e+2,   0.0,             0.0),
    (0.0,               0.0,             0.92093375e+5,   0.12246777e+3,   0.0,             0.0),
)

# --- CO2
const PS94_CO2 = (
    (0.0,               0.0,             0.18261340e+7,   0.79224365e+2,   0.0,             0.0),
    (0.0,               0.0,             0.0,             0.66560660e-4,   0.57152798e-5,   0.30222363e-9),
    (0.0,               0.0,             0.0,             0.59957845e-2,   0.71669631e-4,   0.62416103e-8),
    (0.0,               0.0,            -0.13270279e+1,  -0.15210731e+0,   0.53654244e-3,  -0.71115142e-7),
    (0.0,               0.0,             0.12456776e+0,   0.49045367e+1,   0.98220560e-2,   0.55962121e-5),
    (0.0,               0.0,             0.0,             0.75522299e+0,   0.0,             0.0),
    (-0.39344644e+12,   0.90918237e+8,   0.42776716e+6,  -0.22347856e+2,   0.0,             0.0),
    (0.0,               0.0,             0.40282608e+3,   0.11971627e+3,   0.0,             0.0),
    (0.0,               0.22995650e+8,  -0.78971817e+5,  -0.63376456e+2,   0.0,             0.0),
    (0.0,               0.0,             0.95029765e+5,   0.18038071e+2,   0.0,             0.0),
)

@inline function _ps94_coeffs(C, T::F) where {F}
    t = (T^-4, T^-2, inv(T), one(F), T, T^2)
    return ntuple(i -> sum(ntuple(j -> convert(F, C[i][j]) * t[j], Val(6))), Val(10))
end

# --- Pressure [Pa] and dP/dρ at molar density ρ [mol cm⁻³]; RT in cm³ Pa mol⁻¹
@inline function _ps94_P(ρ, c, RT)
    D  = c[2] + c[3]ρ + c[4]ρ^2 + c[5]ρ^3 + c[6]ρ^4
    N  = c[3] + 2c[4]ρ + 3c[5]ρ^2 + 4c[6]ρ^3                        # dD/dρ
    N1 = 2c[4] + 6c[5]ρ + 12c[6]ρ^2
    e7, e9 = exp(-c[8]ρ), exp(-c[10]ρ)
    P  = (ρ + c[1]ρ^2 - ρ^2 * N / D^2 + c[7]ρ^2 * e7 + c[9]ρ^2 * e9) * RT
    dP = (1 + 2c[1]ρ - (2ρ * N / D^2 + ρ^2 * N1 / D^2 - 2ρ^2 * N^2 / D^3) +
          c[7] * e7 * (2ρ - c[8]ρ^2) + c[9] * e9 * (2ρ - c[10]ρ^2)) * RT
    return P, dP
end

# --- ln f [ln Pa] at density ρ and pressure P [Pa]: ln(ρRT) + A_res/RT + Z − 1 (eq. 1)
@inline function _ps94_lnf(ρ, c, RT, P)
    D = c[2] + c[3]ρ + c[4]ρ^2 + c[5]ρ^3 + c[6]ρ^4
    return log(ρ) + c[1]ρ + (inv(D) - inv(c[2])) - c[7] / c[8] * (exp(-c[8]ρ) - 1) -
           c[9] / c[10] * (exp(-c[10]ρ) - 1) + P / (ρ * RT) + log(RT) - 1
end

# --- Critical temperature of each EoS [K]: above it P(ρ) rises strictly (one root; checked numerically: H2O 647.193 K,
#     CO2 304.143 K, to 4500 K and ρ = 0.4 mol cm⁻³)
@inline _ps94_tc(C) = C === PS94_H2O ? 647.2 : C === PS94_CO2 ? 304.2 : Inf

# --- Pressure [Pa] and its first two ρ-derivatives (the terms of _ps94_P, the same two exponentials)
@inline function _ps94_P3(ρ, c, RT)
    D  = c[2] + c[3]ρ + c[4]ρ^2 + c[5]ρ^3 + c[6]ρ^4
    N  = c[3] + 2c[4]ρ + 3c[5]ρ^2 + 4c[6]ρ^3                        # dD/dρ
    N1 = 2c[4] + 6c[5]ρ + 12c[6]ρ^2
    N2 = 6c[5] + 24c[6]ρ
    e7, e9 = exp(-c[8]ρ), exp(-c[10]ρ)
    P  = (ρ + c[1]ρ^2 - ρ^2 * N / D^2 + c[7]ρ^2 * e7 + c[9]ρ^2 * e9) * RT
    dP = (1 + 2c[1]ρ - (2ρ * N / D^2 + ρ^2 * N1 / D^2 - 2ρ^2 * N^2 / D^3) +
          c[7] * e7 * (2ρ - c[8]ρ^2) + c[9] * e9 * (2ρ - c[10]ρ^2)) * RT
    h2 = 2N / D^2 + 4ρ * N1 / D^2 - 8ρ * N^2 / D^3 + ρ^2 * N2 / D^2 - 6ρ^2 * N * N1 / D^3 + 6ρ^2 * N^3 / D^4
    d2 = (2c[1] - h2 + c[7] * e7 * (2 - 4c[8]ρ + c[8]^2 * ρ^2) + c[9] * e9 * (2 - 4c[10]ρ + c[10]^2 * ρ^2)) * RT
    return P, dP, d2
end

# --- Relative tolerance on P of the density roots: 1e-12, in Float32 32 eps (above the rounding noise of P(ρ))
@inline _ps94_tol(::Type{F}) where {F} = max(convert(F, 1e-12), 32eps(F))

# --- The one root above the critical T: Halley from min(ideal-gas density, 0.1) (gas-like at low P, liquid-like at
#     high P), safeguarded by the bracket (0, 10³) as _ps94_root; same tolerance. No convergence: NaN
function _ps94_root1(c, RT, P::F) where {F}
    tol = _ps94_tol(F)
    ρ, lb, ub = min(P / RT, convert(F, 0.1)), zero(F), convert(F, 1e3)
    for _ in 1:200
        Pg, dP, d2 = _ps94_P3(ρ, c, RT)
        r = Pg - P
        abs(r) <= tol * P && return dP > 0 ? ρ : convert(F, NaN)
        r > 0 ? (ub = ρ) : (lb = ρ)
        ρn = ρ - 2r * dP / (2dP^2 - r * d2)
        ρ  = (isfinite(ρn) && lb < ρn < ub) ? ρn : (lb + ub) / 2
    end
    return convert(F, NaN)
end

# --- Root density [mol cm⁻³] at P [Pa] from ρ0: Newton safeguarded by the bracket (0, 10³), where P(0) = 0 < P and
#     P(10³) > P keep a root inside. Mechanically unstable root (dP/dρ ≤ 0) or no convergence: NaN
function _ps94_root(c, RT, P::F, ρ0) where {F}
    tol = _ps94_tol(F)
    ρ, lb, ub = ρ0, zero(F), convert(F, 1e3)
    for _ in 1:200
        Pg, dP = _ps94_P(ρ, c, RT)
        abs(Pg - P) <= tol * P && return dP > 0 ? ρ : convert(F, NaN)
        Pg > P ? (ub = ρ) : (lb = ρ)
        ρn = ρ - (Pg - P) / dP
        ρ  = (isfinite(ρn) && lb < ρn < ub) ? ρn : (lb + ub) / 2
    end
    return convert(F, NaN)
end

"""
    ps94(C, Pbar, T) -> (lnφ, V)

ln φ and molar volume V [cm³ mol⁻¹] of a pure fluid (Pitzer & Sterner 1994; `C` = `PS94_H2O` or `PS94_CO2`) at
`Pbar` [bar] and `T` [K]. Above the critical temperature the one root (Halley); below it, of a gas-like and a dense
start, the lower fugacity (two roots near saturation). Root on plain values, then one Newton step in the working type
(derivatives for Dual P, T).
"""
function ps94(C, Pbar, T)
    F  = float_type(Pbar, T)
    Tp = float(primal(T))                                            # integer T: coefficients in floating point
    cp = _ps94_coeffs(C, Tp)
    RTp = convert(typeof(Tp), 1e6R_GAS) * Tp                         # cm³ Pa mol⁻¹
    Pp = convert(typeof(Tp), 1e5) * primal(Pbar)                     # Pa
    if Tp > _ps94_tc(C)
        ρ = _ps94_root1(cp, RTp, Pp)
    else
        ρg = _ps94_root(cp, RTp, Pp, Pp / RTp)                       # gas-like start: ideal-gas density
        ρl = _ps94_root(cp, RTp, Pp, convert(typeof(Pp), 0.1))       # dense start
        ρ  = !isfinite(ρl) ? ρg : !isfinite(ρg) ? ρl :
             _ps94_lnf(ρg, cp, RTp, Pp) <= _ps94_lnf(ρl, cp, RTp, Pp) ? ρg : ρl
    end
    # One Newton step in F: the value is unchanged at the root, the derivative part becomes the implicit one
    c  = F === typeof(Tp) ? cp : _ps94_coeffs(C, convert(F, T))
    RT = convert(F, 1e6R_GAS) * convert(F, T)
    P  = convert(F, 1e5) * convert(F, Pbar)
    Pg, dP = _ps94_P(convert(F, ρ), c, RT)
    ρF = ρ - (Pg - P) / dP
    return (lnφ = _ps94_lnf(ρF, c, RT, P) - log(P), V = inv(ρF))
end

"""
    fh2o_ps94(P, T) -> f_H2O [GPa]

Pure-water fugacity (Pitzer & Sterner 1994) at `P` [GPa] (capped at 100 GPa) and `T` [K].
"""
function fh2o_ps94(PGPa, T)
    P = min(PGPa, oftype(PGPa, 100))
    return exp(ps94(PS94_H2O, 1e4P, T).lnφ) * P
end


# Brodholt & Wood (1993)
# ======================================================================================================

const BW93 = (b0 = -3.90463e-2, b1 = -0.991078, c = 3.64905e4, d = -1.02451e7, e = -1.79681e8, f = 2.18437e9,
              R = 83.1446)                                           # R in cm³ bar mol⁻¹ K⁻¹

@inline _bw93_a(T) = -582468 - 3038.79T - 9.24574e-3T^2 + 3.02674e9 / T^2

# --- Pressure [bar] and dP/dV at molar volume V [cm³ mol⁻¹]
@inline function _bw93_P(V, T)
    q  = BW93
    a  = _bw93_a(T) / sqrt(T)
    u  = (1 - q.b1)V - q.b0
    g  = V * ((1 + q.b1)V + q.b0)
    P  = q.R * T / u - a / g + q.c / V + q.d / V^2 + q.e / V^3 + q.f / V^4
    dP = -q.R * T * (1 - q.b1) / u^2 + a * (2(1 + q.b1)V + q.b0) / g^2 -
         q.c / V^2 - 2q.d / V^3 - 3q.e / V^4 - 4q.f / V^5
    return P, dP
end

# --- Helmholtz-type primitive: ∫P dV, closed form (b is linear in V)
@inline function _bw93_F(V, T)
    q = BW93
    return q.R * T / (1 - q.b1) * log((1 - q.b1)V - q.b0) - _bw93_a(T) / (sqrt(T) * q.b0) * log(V / ((1 + q.b1)V + q.b0)) +
           q.c * log(V) - q.d / V - q.e / (2V^2) - q.f / (3V^3)
end

# --- Molar volume [cm³ mol⁻¹] at P [bar], T [K]: safeguarded Newton in V
function bw93_V(P, T)
    F = float_type(P, T)
    tol = max(convert(F, 1e-12), 4eps(F))
    V, lb, ub = convert(F, 12), convert(F, 4.5), convert(F, 80)
    for _ in 1:100
        Pg, dP = _bw93_P(V, T)
        abs(Pg - P) <= tol * P && break
        Pg > P ? (lb = V) : (ub = V)
        Vn = V - (Pg - P) / dP
        V  = (isfinite(Vn) && lb < Vn < ub) ? Vn : (lb + ub) / 2
    end
    return V
end
