# Reference buffers FMQ and IW from sb24 (Stixrude & Lithgow-Bertelloni) endmembers.
#   G = F0 + BM3 cold curve + Mie-Grüneisen-Debye thermal + metal electronic + Landau/magnetic   with   V by Newton on P(V, T)
# ======================================================================================================
# ======================================================================================================

const T0_SLB = 300.0        # SLB reference temperature [K]

# --- sb24 endmembers (stx24_data.json): F0 [J/mol], n atoms, V0 [J/bar/mol], K0 [bar], Kp, θ0 [K], γ0, q0,
#     fe (metal polymorph: 1 α, 2 ε, 3 γ; 0 none), mod = Landau (SD, TC, VD) or Hillert-Jarl magnetic (TC, β, pf, dE, dS)
#     `wu` is Fe₄O₄ (SLB B1 phases sit on four oxygens)
const SLB_EM = (
    wu   = (F0=-962050.35, n=8.0, V0=4.9024, K0=1607000.0, Kp=4.0, θ0=427.00102, γ0=1.45033, q0=1.5487, fe=0,
            mod=(SD=53.5254, TC=191.0, VD=0.0)),
    wuls = (F0=-609335.18, n=8.0, V0=4.33997, K0=1997000.0, Kp=4.0, θ0=492.99392, γ0=1.45033, q0=1.5487, fe=0,
            mod=nothing),
    fea  = (F0=11.82, n=1.0, V0=0.7093, K0=1634211.4, Kp=6.01732, θ0=398.00486, γ0=1.66729, q0=0.90658, fe=1,
            mod=(TC=1043.01, β=2.1199287186834, pf=0.4, dE=8932.7399, dS=9.46028)),
    feg  = (F0=4675.83, n=1.0, V0=0.698835, K0=1650000.0, Kp=5.97, θ0=285.19315, γ0=1.84924, q0=1.02176, fe=3,
            mod=nothing),
    fee  = (F0=3428.48, n=1.0, V0=0.67651, K0=1650000.0, Kp=4.97, θ0=379.74281, γ0=2.13092, q0=1.02253, fe=2,
            mod=nothing),
    qtz  = (F0=-858043.33, n=3.0, V0=2.242105, K0=614259.6, Kp=19.78014, θ0=883.46813, γ0=-0.03957, q0=1.0, fe=0,
            mod=(SD=5.76, TC=847.0, VD=0.135936)),
    fa   = (F0=-1371708.34, n=7.0, V0=4.629, K0=1364855.8, Kp=4.88157, θ0=618.96116, γ0=1.08388, q0=2.88055, fe=0,
            mod=(SD=26.7627, TC=65.0, VD=0.0)),
    mag  = (F0=-1015909.99, n=7.0, V0=4.4528, K0=1838766.4, Kp=5.22819, θ0=529.46966, γ0=1.35821, q0=0.41872, fe=0,
            mod=(TC=845.5, β=178.9816942215617, pf=0.4, dE=33048.0797, dS=43.1758)),
)

# --- Metal electronic term F_el = −½ β_el0 (V/V0)^γ_el T² (SLB 2024 A2-A3), per polymorph (β_el0, γ_el)
#     Worth ~0.45 log units on IW at 1700 K; the paper omits them (values from its repository)
const SLB_FE_EL = ((0.00388, 1.47960), (0.00411, 1.69270), (0.00375, 1.47960))

# --- O2 standard state: HP Cp polynomial fitted to JANAF, MAGEMin's sign of the T coefficient (keeps ΔFMQ/ΔIW exact)
const SLB_O2 = (S0 = 205.3614, c1 = 48.3, c2 = 6.91e-4, c3 = 499200.0, c5 = -420.7)


# Endmember Gibbs energy
# ======================================================================================================

# --- Landau (relative to the ordered Q = 1 state) and Hillert-Jarl magnetic modifiers [J/mol]
function slb_modifier(d, Pbar, T)
    m = d.mod
    m === nothing && return 0.0
    G = 0.0
    if haskey(m, :SD)
        Tc = m.TC + m.VD * Pbar / m.SD
        G += -m.SD * ((T - Tc) + m.TC / 3)
        if T < Tc  # finite order parameter; Q² capped at 4
            Q2 = min(sqrt((Tc - T) / m.TC), 4.0)
            G += m.SD * ((T - Tc) * Q2 + m.TC * Q2^3 / 3)
        end
    end
    if haskey(m, :β)
        D = 518 / 1125 + (11692 / 15975) * (1 / m.pf - 1)
        τ = T / m.TC
        f = τ < 1 ? 1 - (79 / (140 * m.pf * τ) + (474 / 497) * (1 / m.pf - 1) * (τ^3 / 6 + τ^9 / 135 + τ^15 / 600)) / D :
                    -(τ^-5 / 10 + τ^-15 / 315 + τ^-25 / 1500) / D
        G += R_GAS * T * log(m.β + 1) * f
    end
    haskey(m, :dE) && (G += m.dE - T * m.dS)
    return G
end

# --- Debye free-energy integral (HeFESTo/Perple_X form): −π⁴/45 + Σ e^{−ix}(x²/i² + 2x/i³ + 2/i⁴)
#     = −I₃(t)/3 + (t³/3) ln(1 − e^{−t}),  I₃(t) = ∫₀ᵗ x³/(eˣ − 1) dx. Below t = 2 (θ/T: the mantle) I₃ from its Bernoulli
#     series t³/3 − t⁴/8 + Σₙ B₂ₙ t^(2n+3) / ((2n)! (2n+3)) (radius 2π: 22 terms reach round-off at t = 2); the
#     exponential series above, where it converges in a few terms. The series alone needs 60-200 terms at 1000-4000 K
#     and stops at an absolute step of 1e-15, which plg/t³ amplifies at small t
function _bernoulli_even(N)                         # B₂, B₄, …, B₂N (Akiyama-Tanigawa, exact rationals)
    a = Vector{Rational{BigInt}}(undef, 2N + 1)
    B = Rational{BigInt}[]
    for m in 0:2N
        a[m+1] = 1 // (m + 1)
        for j in m:-1:1
            a[j] = j * (a[j] - a[j+1])
        end
        m >= 2 && iseven(m) && push!(B, a[1])
    end
    return B
end
const DEBYE_NB = 22
const DEBYE_C  = Tuple(Float64(b / (factorial(big(2n)) * (2n + 3))) for (n, b) in enumerate(_bernoulli_even(DEBYE_NB)))

function slb_plg(t)
    t < 2 || return _slb_plg_series(t)
    u = t * t
    s = DEBYE_C[DEBYE_NB]
    for k in DEBYE_NB-1:-1:1
        s = muladd(s, u, DEBYE_C[k])
    end
    I3 = t * u * (one(t) / 3 - t / 8 + u * s)
    return -I3 / 3 + t * u / 3 * log(-expm1(-t))
end

# --- The exponential series (t ≥ 2)
function _slb_plg_series(t)
    p0 = exp(-t); p1 = 1.0; p2 = t * t; p3 = 2t
    s  = -2.1646464674222763831  # −π⁴/45
    for i in 1:100000
        p1  *= p0
        dinc = (p2 + (p3 + 2.0 / i) / i) * p1 / (i * i)
        s   += dinc
        abs(dinc / (1 + abs(s))) < 1e-15 && break
    end
    return s
end

# --- Gibbs energy of one endmember at (Pbar, T) [J/mol]
function slb_gibbs(d, Pbar, T)
    nr9    = 9d.n * R_GAS
    c1     = 9d.V0 * d.K0  # 9 K0 V0, the finite-strain energy scale
    c2     = d.Kp / 2 - 2
    c3     = 3c1 * c2
    aii    = 6d.γ0
    aiikk2 = 0.5 * (-12d.γ0 + 36d.γ0^2 - 18d.q0 * d.γ0)
    aii2   = 0.5aii
    nr9t0  = nr9 * T0_SLB; nr9t = nr9 * T
    t1     = d.θ0 / T;     t2   = T / T0_SLB
    delt2  = T * T - T0_SLB * T0_SLB
    b1, b2 = d.fe > 0 ? SLB_FE_EL[d.fe] : (0.0, 0.0)

    # Start: θ frozen at θ0, which inverts in closed form
    tht   = t1; tht0 = tht * t2
    dfth  = nr9t  * d.γ0 / d.V0 * (3slb_plg(tht)  / tht^3  - log(1 - exp(-tht)))
    dfth0 = nr9t0 * d.γ0 / d.V0 * (3slb_plg(tht0) / tht0^3 - log(1 - exp(-tht0)))
    root  = d.K0 * ((2 + 2d.Kp) * (Pbar + dfth - dfth0) + d.K0)
    v = root > 0 ? ((2 + d.Kp) - sqrt(root) / d.K0) * d.V0 / (1 + d.Kp) : d.V0
    (v < d.V0 / 10 || v > 10d.V0) && (v = d.V0)

    # Newton on P_EOS(V, T) = Pbar
    for _ in 1:2048
        v23  = (d.V0 / v)^(2 / 3)
        f    = 0.5v23 - 0.5  # Eulerian finite strain
        df   = -v23 / (3v)
        d2f  = (5 / 9) * v23 / (v * v)
        dfc  = (c3 * f + c1) * f * df
        d2fc = (2c3 * f + c1) * df * df + (c3 * f + c1) * f * d2f
        fel = dfel = d2fel = 0.0
        if d.fe > 0
            fel   = -b1 / 2 * (v / d.V0)^b2 * delt2
            dfel  = fel * b2 / v
            d2fel = dfel * (b2 - 1) / v
        end
        z = 1 + (aii + aiikk2 * f) * f # (θ/θ0)²
        (z < 0 || v / d.V0 > 100 || v / d.V0 < 0.01) && break
        rz   = sqrt(z)
        tht  = t1 * rz; tht0 = tht * t2
        a2f  = aii2 + aiikk2 * f
        da   = a2f / rz
        dtht   = t1 * da * df
        d2tht  = t1 * ((aiikk2 / rz - a2f * a2f / z^1.5) * df * df + da * d2f)
        dtht0  = dtht * t2; d2tht0 = d2tht * t2
        fpoly  = 3slb_plg(tht)  / tht^3
        fpoly0 = 3slb_plg(tht0) / tht0^3
        etht   = exp(-tht);  letht  = log(1 - etht)
        etht0  = exp(-tht0); letht0 = log(1 - etht0)
        dfth   = (letht - fpoly) * nr9t * dtht / tht
        d2fth  = ((4dtht * dtht / tht - d2tht) * (fpoly - letht) + dtht * dtht * etht / (1 - etht)) * nr9t / tht
        dfth0  = (letht0 - fpoly0) * nr9t0 * dtht0 / tht0
        d2fth0 = ((4dtht0 * dtht0 / tht0 - d2tht0) * (fpoly0 - letht0) +
                  dtht0 * dtht0 * etht0 / (1 - etht0)) * nr9t0 / tht0
        f1  = -dfc - dfth + dfth0 - dfel - Pbar # P_EOS − P
        df1 = -d2fc - d2fth + d2fth0 - d2fel
        dv  = f1 / df1
        (v - dv < 0) && (dv = v / 2)
        v  -= dv
        abs(dv / (1 + v)) < 1e-12 && break
    end

    f    = 0.5 * (d.V0 / v)^(2 / 3) - 0.5
    z    = 1 + (aii + aiikk2 * f) * f
    z < 0 && return NaN                                            # no stable volume (thermal runaway): no buffer
    tht  = t1 * sqrt(z); tht0 = tht * t2
    fel  = d.fe > 0 ? -b1 / 2 * (v / d.V0)^b2 * delt2 : 0.0
    G    = d.F0 + c1 * f * f * (0.5 + c2 * f) +
           nr9 * (T / tht^3 * slb_plg(tht) - T0_SLB / tht0^3 * slb_plg(tht0)) + fel + Pbar * v
    return G + slb_modifier(d, Pbar, T)
end

# --- O2 at 1 bar [J/mol]
function slb_gibbs_O2(T)
    Tr = T_REF; d = SLB_O2
    cp = d.c1 * (T - Tr) + d.c2 * (T^2 - Tr^2) / 2 - d.c3 * (1 / T - 1 / Tr) + 2d.c5 * (√T - √Tr) -
         T * (d.c1 * log(T / Tr) + d.c2 * (T - Tr) - d.c3 / 2 * (T^-2 - Tr^-2) - 2d.c5 * (T^-0.5 - Tr^-0.5))
    return -(T - Tr) * d.S0 + cp
end


# Buffers
# ======================================================================================================

# --- ΔG per mol O2, oxidised minus reduced side:  3 fa + O2 = 3 qtz + 2 mag;  4 Fe + 2 O2 = Fe₄O₄
#     IW: lowest iron polymorph (α/γ/ε) and wüstite spin state, valid across the whole mantle range
slb_ΔG_FMQ(Pbar, T) = 3slb_gibbs(SLB_EM.qtz, Pbar, T) + 2slb_gibbs(SLB_EM.mag, Pbar, T) - 3slb_gibbs(SLB_EM.fa, Pbar, T)
slb_ΔG_IW(Pbar, T)  = (min(slb_gibbs(SLB_EM.wu, Pbar, T), slb_gibbs(SLB_EM.wuls, Pbar, T)) -
                       4min(slb_gibbs(SLB_EM.fea, Pbar, T), slb_gibbs(SLB_EM.feg, Pbar, T), slb_gibbs(SLB_EM.fee, Pbar, T))) / 2

# --- log10 fO2 on the buffers: μ(O2) = G°(O2) + RT ln fO2
logfO2_FMQ(Pbar, T) = (slb_ΔG_FMQ(Pbar, T) - slb_gibbs_O2(T)) / (R_GAS * T * LN10)
logfO2_IW(Pbar, T)  = (slb_ΔG_IW(Pbar, T)  - slb_gibbs_O2(T)) / (R_GAS * T * LN10)

"""
    delta_IW(P, T, logfO2) -> (IW, dIW)

The iron-wüstite buffer (SLB, lowest iron polymorph and wüstite spin state) at `P` [GPa], `T` [K] as log10 fO2, and
`logfO2` relative to it: a solve's ΔIW from its output, without requesting the `:dIW` extra. For a point solved at
the table's T floor (`out_of_grid`), pass that T (the solve's `point.T`) to reproduce the extra.
"""
function delta_IW(P, T, logfO2)
    IW = logfO2_IW(P * GPA_TO_BAR, T)
    return (IW = IW, dIW = logfO2 - IW)
end

# --- The pair reported: FMQ from MAGEMin's own QFM (fO2 − dQFM off the solid scan)
#     SLB Gibbs where it is NaN (the two agree to < 0.01 log units)
reference_buffers(Pbar, T, qfm = NaN) = (FMQ = isfinite(qfm) ? qfm : logfO2_FMQ(Pbar, T), IW = logfO2_IW(Pbar, T))
