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

# --- Volume root: Wide to tight brackets in reduced V [L/mol], max iterations, and tolerance
const ZD09_BRACKETS = ((1.0, 1000.0), (0.01, 10.0), (0.001, 1.0))
const ZD09_MAXIT    = 200
const ZD09_XTOL     = 1e-13   # relative step floor: 4eps(F) above it
const ZD09_FTOL     = 1e-10   # relative residual floor: 100eps(F) above it


# Step 1. εᵢ′ and σᵢ′ of species i against the mixture → total ε and σ (eq. 12 and 13)
# ======================================================================================================
@inline function _zd09_mix(x::SVector{N_SPECIES})
    F  = float_type(x[1])
    εi = SMatrix{N_SPECIES,N_SPECIES,F}(ZD09_E) * x
    σi = SMatrix{N_SPECIES,N_SPECIES,F}(ZD09_S) * x
    return (ε = sum(x .* εi), σ = sum(x .* σi), εi = εi, σi = σi)
end

# Step 2. Reduced molar volume Vm [L/mol] of methane at reduced (Tm, Pm)
# ======================================================================================================
@inline function _zd09_g(Tm) # Precompute the V-independent terms in the virial equation (eq. 8)
    c  = map(v -> convert(float_type(Tm), v), ZD09_C)
    T2 = Tm * Tm
    T3 = T2 * Tm
    return (c[1] + c[2] / T2 + c[3] / T3,
            c[4] + c[5] / T2 + c[6] / T3,
            c[7] + c[8] / T2 + c[9] / T3,
            c[10] + c[11] / T2 + c[12] / T3,
            c[13] / T3)
end

# Step 3. Volume root solve at given molar density d and reduced [Tm, Pm] (eq. 8)
# ======================================================================================================

# --- Pressure residual F(d) = R Tm d Z(d) - Pm and its derivative in the molar density d = 1/Vm
@inline function _zd09_FdF(d, Tm, Pm)
    F  = float_type(d, Tm, Pm)
    g1, g2, g3, g4, g5 = _zd09_g(Tm)
    c14, c15 = convert(F, ZD09_C[14]), convert(F, ZD09_C[15])
    RT = convert(F, R_LBAR) * Tm
    d2 = d * d
    d4 = d2 * d2
    d5 = d4 * d
    e  = exp(-c15 * d2)
    q  = c14 + c15 * d2
    Fd  = RT * d * (1 + g1 * d + g2 * d2 + g3 * d4 + g4 * d5 + g5 * d2 * q * e) - Pm
    dFd = RT * (1 + 2g1 * d + 3g2 * d2 + 5g3 * d4 + 6g4 * d5 + g5 * e * d2 * (3q + 2c15 * d2 * (1 - q)))
    return Fd, dFd
end

# --- Root density on plain values: Newton from the guess d0 if given (warm), else the bracket scan (cold)
function _zd09_density(Tm::F, Pm::F, d0) where {F<:AbstractFloat}
    xtol = max(convert(F, ZD09_XTOL), 4eps(F))       # relative step in d
    ftol = max(convert(F, ZD09_FTOL), 100eps(F))     # relative residual in Pm
    ok(d) = (v = _zd09_FdF(d, Tm, Pm); abs(v[1]) <= ftol * max(abs(Pm), 1) && v[2] > 0)
    # Warm: the root of the previous call nearby (unique root at these reduced temperatures: same root as the scan)
    if d0 !== nothing && isfinite(d0) && d0 > 0
        d = convert(F, d0)
        for _ in 1:8
            Fd, dFd = _zd09_FdF(d, Tm, Pm)
            dn = d - Fd / dFd
            (isfinite(dn) && dn > 0) || break
            conv = abs(dn - d) <= xtol * dn
            d = dn
            conv && return ok(d) ? d : convert(F, NaN)
        end
    end
    # Cold: density brackets (1/V), converted once (folded at compile time: no Float64 in Float32 kernels)
    brackets = map(b -> (convert(F, 1 / b[2]), convert(F, 1 / b[1])), ZD09_BRACKETS)
    for (dl, dh) in brackets
        Fl = first(_zd09_FdF(dl, Tm, Pm))
        Fl * first(_zd09_FdF(dh, Tm, Pm)) > 0 && continue
        d = sqrt(dl * dh)
        for _ in 1:ZD09_MAXIT
            Fd, dFd = _zd09_FdF(d, Tm, Pm)
            if sign(Fd) == sign(Fl)
                dl, Fl = d, Fd
            else
                dh = d
            end
            dn = d - Fd / dFd
            (isfinite(dn) && dl < dn < dh) || (dn = (dl + dh) / 2)
            conv = abs(dn - d) <= xtol * dn
            d = dn
            conv && break
        end
        abs(first(_zd09_FdF(d, Tm, Pm))) <= ftol * max(abs(Pm), 1) && return d
    end
    return convert(F, NaN)
end

# --- Reduced volume: root on plain values, then one Newton step in the working type. At the converged root the
#     value is unchanged and the derivative part (AD) becomes the implicit −F_θ/F_d
function _zd09_volume(Tm, Pm, d0 = nothing)
    F = float_type(Tm, Pm)
    d = _zd09_density(primal(Tm), primal(Pm), d0)
    isfinite(d) || return convert(F, NaN), d
    Fd, dFd = _zd09_FdF(convert(F, d), Tm, Pm)
    return 1 / (d - Fd / dFd), d
end

# Step 4. Volume integrals S1 and S2 at [Tm, Vm] (eq. 15 and 16)
# ======================================================================================================
@inline function _zd09_S(Tm, Vm)
    c  = map(v -> convert(float_type(Tm, Vm), v), ZD09_C)
    T2 = Tm * Tm
    T3 = T2 * Tm
    V2 = Vm * Vm
    V4 = V2 * V2
    V5 = V4 * Vm
    e  = exp(-c[15] / V2)
    S1 = (c[1] + c[2] / T2 + c[3] / T3) / Vm +
         (c[4] + c[5] / T2 + c[6] / T3) / (2V2) +
         (c[7] + c[8] / T2 + c[9] / T3) / (4V4) +
         (c[10] + c[11] / T2 + c[12] / T3) / (5V5) +
         c[13] / (2c[15] * T3) * (c[14] + 1 - (c[14] + 1 + c[15] / V2) * e)
    S2 = (2c[2] / T2 + 3c[3] / T3) / Vm +
         (2c[5] / T2 + 3c[6] / T3) / (2V2) +
         (2c[8] / T2 + 3c[9] / T3) / (4V4) +
         (2c[11] / T2 + 3c[12] / T3) / (5V5) +
         3c[13] / (2c[15] * T3) * (c[14] + 1 - (c[14] + 1 - c[15] / V2) * e)
    return S1, S2
end

# Public: molar volume V [cm³ mol⁻¹] and ln φᵢ of a fluid of mole fractions x at Pbar [bar], T [K].
# Failure: NaN.
# ======================================================================================================
function zd09(x::SVector{N_SPECIES}, Pbar, T, d0 = nothing)
    F    = float_type(x[1], Pbar, T)
    nan  = convert(F, NaN)
    εr, σr, Rl = convert(F, EPS_CH4), convert(F, SIG_CH4), convert(F, R_LBAR)
    dn   = primal(nan)
    fail = (V = nan, lnφ = SVector{N_SPECIES,F}(ntuple(_ -> nan, N_SPECIES)), d = dn)

    # Step 1.
    (; ε, σ, εi, σi) = _zd09_mix(x)
    (ε > 0 && σ > 0) || return fail

    # Step 2.
    Tm = εr * T / ε
    Pm = εr / σr^3 * σ^3 * Pbar / ε

    # Step 3.
    Vm, dr = _zd09_volume(Tm, Pm, d0)
    isnan(Vm) && return fail

    # Real volume [L/mol], compressibility, and the per-species coefficients
    Vl = Vm * (σ / σr)^3
    Z  = Pbar * Vl / (Rl * T)

    # Step 4.
    S1, S2 = _zd09_S(Tm, Vm)
    base = Z - 1 - log(Z) + S1

    # Step 5. Compute ln φᵢ (eq. 14)
    lnφ  = SVector{N_SPECIES,F}(ntuple(i -> base - 2S2 * (1 - εi[i] / ε) + 6(1 - Z) * (1 - σi[i] / σ), N_SPECIES))
    return (V = convert(F, 1000 * Vl), lnφ = lnφ, d = dr)          # d: plain root density, a guess for the next call
end
