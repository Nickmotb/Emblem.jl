# Zhang & Duan (2009) equation of state for the pure C-O-H fluids (species in SP order: CH4, H2O, CO2, H2, CO, O2, C2H6)
#
# Public API:   zd09(i,       <-- species slot (SP)
#                    Pbar,    <-- pressure [bar]
#                    T)       <-- temperature [K]
#
# Output:       (lnφ, V)      ln of the fugacity coefficient [-], molar volume [cm³/mol]; NaN without a root
# ======================================================================================================
# ======================================================================================================

# --- EoS parameters (Table 3)
const ZD09_C = (2.95177298930e-2, -6.33756452413e3, -2.75265428882e5, 1.29128089283e-3, -1.45797416153e2,
                7.65938947237e4, 2.58661493537e-6, 0.52126532146e0, -1.39839523753e2, -2.36335007175e-8,
                5.35026383543e-3, -0.27110649951e0, 2.50387836486e4, 0.73226726041e0, 1.54833359970e-2)

# --- Lennard-Jones parameters: ε/k_B [K], σ [Å] (Table 4), except H2: refit (Table 4: 31.2 K, 2.93 Å) to the NIST
#     reference volumes (Leachman et al. 2009, 300-1000 K, to 2 GPa), where Table 4 overestimates φ_H2 by 15-50 %
const ZD09_EPS = SVector(154.0, 510.0, 235.0, 37.29, 105.6, 124.5, 246.1)
const ZD09_SIG = SVector(3.691, 2.88, 3.79, 2.830, 3.66, 3.36, 4.35)
const R_LBAR   = R_GAS / 100                                   # L bar mol⁻¹ K⁻¹

# --- Density root: residual tolerance, cold-start cap [mol/L], and the last resort (brackets in V [L/mol], iterations)
const ZD09_FTOL     = 1e-10
const ZD09_DCAP     = 70.0
const ZD09_BRACKETS = ((1.0, 1000.0), (0.01, 10.0), (0.001, 1.0))
const ZD09_MAXIT    = 200


# Reduced equation (methane as the reference fluid)
# ======================================================================================================

# --- Coefficients of the pressure series (eq. 8) at the reduced temperature Tm
@inline function _zd09_series(Tm)
    c  = map(v -> convert(float_type(Tm), v), ZD09_C)
    i2 = inv(Tm)^2
    i3 = i2 / Tm
    return (c[1] + c[2] * i2 + c[3] * i3, c[4] + c[5] * i2 + c[6] * i3, c[7] + c[8] * i2 + c[9] * i3,
            c[10] + c[11] * i2 + c[12] * i3, c[13] * i3)
end

# --- Pressure residual RT d Z(d) − Pm and its slope in the density d
@inline function _zd09_FdF(d, g, RT, Pm)
    c14, c15 = convert(typeof(d), ZD09_C[14]), convert(typeof(d), ZD09_C[15])
    d2 = d * d
    d4 = d2 * d2
    d5 = d4 * d
    e  = exp(-c15 * d2)
    q  = c14 + c15 * d2
    F  = RT * d * (1 + g[1] * d + g[2] * d2 + g[3] * d4 + g[4] * d5 + g[5] * (d2 * q * e)) - Pm
    dF = RT * (1 + 2g[1] * d + 3g[2] * d2 + 5g[3] * d4 + 6g[4] * d5 + g[5] * (e * d2 * (3q + 2c15 * d2 * (1 - q))))
    return F, dF
end

# --- Last resort: bracketed Newton
function _zd09_scan(g, RT, Pm::F, tol) where {F}
    for b in ZD09_BRACKETS
        dl, dh = convert(F, 1 / b[2]), convert(F, 1 / b[1])
        Fl = first(_zd09_FdF(dl, g, RT, Pm))
        Fl * first(_zd09_FdF(dh, g, RT, Pm)) > 0 && continue
        d = sqrt(dl * dh)
        for _ in 1:ZD09_MAXIT
            Fd, dFd = _zd09_FdF(d, g, RT, Pm)
            abs(Fd) <= tol && return d
            sign(Fd) == sign(Fl) ? (dl = d) : (dh = d)
            dn = d - Fd / dFd
            d  = (isfinite(dn) && dl < dn < dh) ? dn : (dl + dh) / 2
        end
    end
    return convert(F, NaN)
end

# --- Density [mol/L] on plain values: from the ideal gas (capped), Newton in ln d on ln P while far, plain within 20 %
function _zd09_density(g, RT, Pm::F) where {F<:AbstractFloat}
    tol = max(convert(F, ZD09_FTOL), 100eps(F)) * max(Pm, one(F))
    d   = min(Pm / RT, convert(F, ZD09_DCAP))
    for _ in 1:30
        Fd, dFd = _zd09_FdF(d, g, RT, Pm)
        abs(Fd) <= tol && dFd > 0 && return d
        P = Fd + Pm
        (P > 0 && dFd > 0) || break
        r = Pm / P
        d = abs(r - 1) < convert(F, 0.2) ? d - Fd / dFd : d * r^(P / (d * dFd))
        isfinite(d) || break
    end
    return _zd09_scan(g, RT, Pm, tol)
end

# --- ∫(Z − 1)/d over the density (eq. 15)
@inline function _zd09_S1(d, g)
    c14, c15 = convert(typeof(d), ZD09_C[14]), convert(typeof(d), ZD09_C[15])
    d2 = d * d
    k  = c14 + 1
    return g[1] * d + g[2] * d2 / 2 + g[3] * d2^2 / 4 + g[4] * d2^2 * d / 5 +
           g[5] / (2c15) * (k - (k + c15 * d2) * exp(-c15 * d2))
end


# Public
# ======================================================================================================
function zd09(i::Integer, Pbar, T)
    F   = float_type(Pbar, T)
    ε   = convert(F, ZD09_EPS[i] / ZD09_EPS[SP.CH4])
    s3  = convert(F, (ZD09_SIG[i] / ZD09_SIG[SP.CH4])^3)
    RT  = convert(F, R_LBAR) * T / ε
    Pm  = s3 * Pbar / ε
    g   = _zd09_series(T / ε)
    d0  = _zd09_density(map(primal, g), primal(RT), primal(Pm))
    isfinite(d0) || return (lnφ = convert(F, NaN), V = convert(F, NaN))
    # One Newton step in the working type: the value stays, a derivative becomes the implicit one
    F0, dF0 = _zd09_FdF(d0, g, RT, Pm)
    d = d0 - F0 / dF0
    Z = Pm / (RT * d)
    return (lnφ = Z - 1 - log(Z) + _zd09_S1(d, g), V = 1000s3 / d)
end
