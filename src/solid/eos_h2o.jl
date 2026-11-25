# Pure-water equations of state used by the solid water laws: Pitzer & Sterner (1994) fugacity and Brodholt & Wood (1993) volume.
# ======================================================================================================
# ======================================================================================================


# Pitzer & Sterner (1994)
# ======================================================================================================

# --- c_i(T) = Σ_j C[i, j] T^(-4, -2, -1, 0, 1, 2)[j]
const PS94_C = (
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

@inline function _ps94_coeffs(T::F) where {F}
    t = (T^-4, T^-2, inv(T), one(F), T, T^2)
    return ntuple(i -> sum(ntuple(j -> convert(F, PS94_C[i][j]) * t[j], Val(6))), Val(10))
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

"""
    fh2o_ps94(P, T) -> f_H2O [GPa]

Pure-water fugacity (Pitzer & Sterner 1994) at `P` [GPa] (capped at 100 GPa) and `T` [K].
"""
function fh2o_ps94(PGPa, T)
    F  = float_type(PGPa, T)
    Tf = convert(F, T)
    c  = _ps94_coeffs(Tf)
    RT = convert(F, 1e6R_GAS) * Tf
    P  = convert(F, 1e9) * min(convert(F, PGPa), convert(F, 100))
    tol = max(convert(F, 1e-12), 4eps(F))
    ρ, lb, ub = convert(F, 0.1), convert(F, 1e-3), convert(F, 1e3)
    for _ in 1:100                                                  # safeguarded Newton on ρ
        Pg, dP = _ps94_P(ρ, c, RT)
        abs(Pg - P) <= tol * P && break
        Pg > P ? (ub = ρ) : (lb = ρ)
        ρn = ρ - (Pg - P) / dP
        ρ  = (isfinite(ρn) && lb < ρn < ub) ? ρn : (lb + ub) / 2
    end
    D  = c[2] + c[3]ρ + c[4]ρ^2 + c[5]ρ^3 + c[6]ρ^4
    lf = log(ρ) + c[1]ρ + (inv(D) - inv(c[2])) - c[7] / c[8] * (exp(-c[8]ρ) - 1) -
         c[9] / c[10] * (exp(-c[10]ρ) - 1) + P / (ρ * RT) + log(RT) - 1
    return exp(lf) / convert(F, 1e9)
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
