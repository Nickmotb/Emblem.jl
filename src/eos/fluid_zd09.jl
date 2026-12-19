# Zhang & Duan (2009) EoS solve for C-O-H fluids (species in SP order: CH4, H2O, CO2, H2, CO, O2, C2H6)
#
# Public API:   zd09(x::SVector{N_SPECIES}, <-- mole fractions of species in SP order
#                    Pbar,                  <-- pressure [bar]
#                    T)                     <-- temperature [K]
#
# Output:       [V (Molar volume), lnφ (ideality coefficients in log space)]
# ======================================================================================================
# ======================================================================================================

# --- EoS parameters (Table 3)
const ZD09_C = (2.95177298930e-2, -6.33756452413e3, -2.75265428882e5, 1.29128089283e-3, -1.45797416153e2,
                7.65938947237e4, 2.58661493537e-6, 0.52126532146e0, -1.39839523753e2, -2.36335007175e-8,
                5.35026383543e-3, -0.27110649951e0, 2.50387836486e4, 0.73226726041e0, 1.54833359970e-2)

# --- Lenard-Jones parameters: ε/k_B [K], σ [Å = 1e-10 m] (Table 4), except H2: refit (Table 4: 31.2 K, 2.93 Å) to the
#     NIST reference volumes of pure H2 (Leachman et al. 2009, 300-1000 K, to 2 GPa), where Table 4 overestimates
#     φ_H2 by 15-50 % at 1-2 GPa. ZD09 fits no H2 pair constants (Table 7), so the mixing rules are unaffected.
const ZD09_EPS = SVector(154.0, 510.0, 235.0, 37.29, 105.6, 124.5, 246.1)
const ZD09_SIG = SVector(3.691, 2.88, 3.79, 2.830, 3.66, 3.36, 4.35)

# --- Reference fluid (methane) and gas constant in L bar mol⁻¹ K⁻¹
const EPS_CH4 = ZD09_EPS[SP.CH4]
const SIG_CH4 = ZD09_SIG[SP.CH4]
const R_LBAR  = R_GAS / 100

# --- Mixture parameters and average volume error (%) for CO2-H2O and CH4-H2O systems (Table 7)
const ZD09_TABLE7 = (
    H2O_CO2 = (k1 = 0.85, k2 = 1.02, err = 1.12, err_k1 = 2.27, T = (673.0, 2573.0), P = (10.0, 1.0e5), n = 1840),
    CH4_H2O = (k1 = 0.8,  k2 = 1.0,  err = 1.97, err_k1 = 2.68, T = (673.0, 2573.0), P = (100.0, 1.0e5), n = 1180),
)

function _zd09_kij()
    K1 = ones(N_SPECIES, N_SPECIES)
    K2 = ones(N_SPECIES, N_SPECIES)
    h, c, m = SP.H2O, SP.CO2, SP.CH4
    t = ZD09_TABLE7
    K1[h, c] = K1[c, h] = t.H2O_CO2.k1
    K2[h, c] = K2[c, h] = t.H2O_CO2.k2
    K1[m, h] = K1[h, m] = t.CH4_H2O.k1
    K2[m, h] = K2[h, m] = t.CH4_H2O.k2
    return SMatrix{N_SPECIES,N_SPECIES}(K1), SMatrix{N_SPECIES,N_SPECIES}(K2)
end
const ZD09_K1, ZD09_K2 = _zd09_kij()

# --- Mixing matrices, built once: εᵢⱼ = k1ᵢⱼ√(εᵢεⱼ), σᵢⱼ = k2ᵢⱼ(σᵢ+σⱼ)/2
const ZD09_E = SMatrix{N_SPECIES,N_SPECIES}([ZD09_K1[i, j] * sqrt(ZD09_EPS[i] * ZD09_EPS[j]) for i in 1:N_SPECIES, j in 1:N_SPECIES])
const ZD09_S = SMatrix{N_SPECIES,N_SPECIES}([ZD09_K2[i, j] * (ZD09_SIG[i] + ZD09_SIG[j]) / 2 for i in 1:N_SPECIES, j in 1:N_SPECIES])

# --- Density root: residual tolerance, cold-start cap, and the last resort (brackets in reduced V [L/mol], iterations)
const ZD09_FTOL     = 1e-10   # relative residual in Pm at the plain root: 100eps(F) above it
const ZD09_DCAP     = 70.0    # mol/L: the cold start stays below a dense fluid's density (roots reach ~65)
const ZD09_BRACKETS = ((1.0, 1000.0), (0.01, 10.0), (0.001, 1.0))
const ZD09_MAXIT    = 200


# Step 1. εᵢ′ and σᵢ′ of species i against the mixture → total ε and σ (eq. 12 and 13)
# ======================================================================================================
@inline function _zd09_mix(x::SVector{N_SPECIES})
    F  = float_type(x[1])
    εi = SMatrix{N_SPECIES,N_SPECIES,F}(ZD09_E) * x
    σi = SMatrix{N_SPECIES,N_SPECIES,F}(ZD09_S) * x
    return (ε = sum(x .* εi), σ = sum(x .* σi), εi = εi, σi = σi)
end

# Step 2. Temperature series of the virial equation (eq. 8) at reduced Tm, once per call: g of the pressure, h of S2
# ======================================================================================================
@inline function _zd09_series(Tm)
    c  = map(v -> convert(float_type(Tm), v), ZD09_C)
    i1 = inv(Tm)
    i2 = i1 * i1
    i3 = i2 * i1
    a  = (c[2] * i2, c[5] * i2, c[8] * i2, c[11] * i2)
    b  = (c[3] * i3, c[6] * i3, c[9] * i3, c[12] * i3)
    g  = (c[1] + a[1] + b[1], c[4] + a[2] + b[2], c[7] + a[3] + b[3], c[10] + a[4] + b[4], c[13] * i3)
    h  = (2a[1] + 3b[1], 2a[2] + 3b[2], 2a[3] + 3b[3], 2a[4] + 3b[4], 3g[5])
    return g, h
end

# Step 3. Molar density d = 1/Vm [mol/L] of methane at reduced (Tm, Pm): root of eq. 8
# ======================================================================================================

# --- Pressure residual F(d) = R Tm d Z(d) - Pm and its derivative in d (d may be plain while g, RT, Pm carry partials)
@inline function _zd09_FdF(d, g, RT, Pm)
    c14, c15 = convert(typeof(d), ZD09_C[14]), convert(typeof(d), ZD09_C[15])
    d2 = d * d
    d4 = d2 * d2
    d5 = d4 * d
    e  = exp(-c15 * d2)
    q  = c14 + c15 * d2
    Fd  = RT * d * (1 + g[1] * d + g[2] * d2 + g[3] * d4 + g[4] * d5 + g[5] * (d2 * q * e)) - Pm
    dFd = RT * (1 + 2g[1] * d + 3g[2] * d2 + 5g[3] * d4 + 6g[4] * d5 + g[5] * (e * d2 * (3q + 2c15 * d2 * (1 - q))))
    return Fd, dFd
end

# --- Newton from d until the residual is within tol (the working-type step of zd09 squares what is left); NaN: none
@inline function _zd09_newton(g, RT, Pm::F, d, tol, n) where {F}
    for _ in 1:n
        Fd, dFd = _zd09_FdF(d, g, RT, Pm)
        abs(Fd) <= tol && return dFd > 0 ? d : convert(F, NaN)
        d -= Fd / dFd
        (isfinite(d) && d > 0) || break
    end
    return convert(F, NaN)
end

# --- Last resort: bracketed Newton over the density brackets (1/V)
function _zd09_scan(g, RT, Pm::F, tol) where {F}
    brackets = map(b -> (convert(F, 1 / b[2]), convert(F, 1 / b[1])), ZD09_BRACKETS)
    for (dl, dh) in brackets
        Fl = first(_zd09_FdF(dl, g, RT, Pm))
        Fl * first(_zd09_FdF(dh, g, RT, Pm)) > 0 && continue
        d = sqrt(dl * dh)
        for _ in 1:ZD09_MAXIT
            Fd, dFd = _zd09_FdF(d, g, RT, Pm)
            abs(Fd) <= tol && return d
            if sign(Fd) == sign(Fl)
                dl, Fl = d, Fd
            else
                dh = d
            end
            dn = d - Fd / dFd
            d  = (isfinite(dn) && dl < dn < dh) ? dn : (dl + dh) / 2
        end
    end
    return convert(F, NaN)
end

# --- Root density on plain values. Warm: Newton from the guess d0 (the root of a call nearby). Cold: from the ideal-gas
#     density (capped), Newton in ln d on ln P while far (P ~ d^k: nearly straight in logs), plain Newton within 20 %
function _zd09_density(g, RT, Pm::F, d0) where {F<:AbstractFloat}
    tol = max(convert(F, ZD09_FTOL), 100eps(F)) * max(abs(Pm), 1)
    if d0 !== nothing && isfinite(d0) && d0 > 0
        d = _zd09_newton(g, RT, Pm, convert(F, d0), tol, 8)
        isfinite(d) && return d
    end
    d = min(Pm / RT, convert(F, ZD09_DCAP))
    for _ in 1:30
        Fd, dFd = _zd09_FdF(d, g, RT, Pm)
        abs(Fd) <= tol && dFd > 0 && return d
        P = Fd + Pm
        (P > 0 && dFd > 0) || break
        r = Pm / P
        d = abs(r - 1) < convert(F, 0.2) ? d - Fd / dFd : d * r^(P / (d * dFd))     # 0.2 in F (Float32 kernels)
        isfinite(d) || break
    end
    return _zd09_scan(g, RT, Pm, tol)
end

# Step 4. Volume integrals S1 and S2 at the density d (eq. 15 and 16)
# ======================================================================================================
@inline function _zd09_S(d, g, h)
    c14, c15 = convert(typeof(d), ZD09_C[14]), convert(typeof(d), ZD09_C[15])
    d2 = d * d
    d4 = d2 * d2
    d5 = d4 * d
    e  = exp(-c15 * d2)
    k  = c14 + 1
    w  = c15 * d2
    S1 = g[1] * d + g[2] * d2 / 2 + g[3] * d4 / 4 + g[4] * d5 / 5 + g[5] / (2c15) * (k - (k + w) * e)
    S2 = h[1] * d + h[2] * d2 / 2 + h[3] * d4 / 4 + h[4] * d5 / 5 + h[5] / (2c15) * (k - (k - w) * e)
    return S1, S2
end

# Public: molar volume V [cm³ mol⁻¹] and ln φᵢ of a fluid of mole fractions x at Pbar [bar], T [K].
# Failure: NaN.
# ======================================================================================================
function zd09(x::SVector{N_SPECIES}, Pbar, T, d0 = nothing)
    F    = float_type(x[1], Pbar, T)
    nan  = convert(F, NaN)
    εr, σr, Rl = convert(F, EPS_CH4), convert(F, SIG_CH4), convert(F, R_LBAR)
    fail = (V = nan, lnφ = SVector{N_SPECIES,F}(ntuple(_ -> nan, N_SPECIES)), d = primal(nan))

    # Step 1.
    (; ε, σ, εi, σi) = _zd09_mix(x)
    (ε > 0 && σ > 0) || return fail
    iε, iσ = inv(ε), inv(σ)

    # Step 2.
    Tm = εr * T * iε
    s3 = (σ / σr)^3
    Pm = εr * s3 * Pbar * iε
    RT = Rl * Tm
    g, h = _zd09_series(Tm)

    # Step 3. Root on plain values, then one Newton step in the working type: at the converged root the value is
    # unchanged and the derivative part (AD) becomes the implicit −F_θ/F_d
    dr = _zd09_density(map(primal, g), primal(RT), primal(Pm), d0)
    isfinite(dr) || return fail
    Fd, dFd = _zd09_FdF(dr, g, RT, Pm)
    d  = dr - Fd / dFd
    Z  = Pm / (RT * d)                                              # compressibility (the same in real units)

    # Step 4.
    S1, S2 = _zd09_S(d, g, h)
    base = Z - 1 - log(Z) + S1

    # Step 5. Compute ln φᵢ (eq. 14)
    lnφ  = SVector{N_SPECIES,F}(ntuple(i -> base - 2S2 * (1 - εi[i] * iε) + 6(1 - Z) * (1 - σi[i] * iσ), N_SPECIES))
    return (V = convert(F, 1000 * s3 / d), lnφ = lnφ, d = dr)       # d: plain root density, a guess for the next call
end
