# Water in nominally anhydrous minerals (NAMs): saturation laws at a_H2O = 1 per (P, T) and their activity exponents
# ======================================================================================================
# ======================================================================================================


# Law slots
# ======================================================================================================

# --- Weight slots of a NAM record: water = Σₖ Wₖ · Lₖ(P, T) · a^nₖ
const NAM_SLOTS = (:ol, :opx, :opxAl, :di, :jd, :cpxAl, :grt, :coe, :pl, :wa, :ri, :hpx, :ak, :st, :apbo, :pv, :ppv,
                   :mw, :cf, :capv, :crst)
const N_NAM = length(NAM_SLOTS)
const NAM_SLOT = NamedTuple{NAM_SLOTS}(ntuple(identity, N_NAM))

# --- Fugacity exponent n per slot, C(a) = C(1) aⁿ: 1 for (2H)Mg or molecular water, 1/2 for single OH
#     (Keppler & Bolfan-Casanova, 2006); constant-capacity laws take 1
const NAM_N = SVector{N_NAM,Float64}(1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.5, 0.5, 0.5,
                                     0.5, 1.0, 1.0, 1.0, 1.0)

# --- MAGEMin phase name → law. cpx-type and opx-type phases split into their two slots when the record is built
const NAM_PHASE = (ol = :ol, opx = :opx, pig = :opx, aug = :cpx, dio = :cpx, omph = :cpx, cpx = :cpx,
                   var"Na-cpx" = :cpx, jd = :cpx, g = :grt, gtmj = :grt, coe = :coe, q = :coe, qtz = :coe, trd = :coe,
                   pl4tr = :pl, pl = :pl, plg = :pl, wa = :wa, ri = :ri, hpcpx = :hpx, ak = :ak, st = :st, stv = :st,
                   apbo = :apbo, pv = :pv, ppv = :ppv, mw = :mw, fper = :mw, cf = :cf, capv = :capv, crst = :crst)
const DRY_PHASES   = ("spi", "mgt", "hem", "abc", "ky", "cm", "spl", "ru", "ilm", "sph", "cor", "sill", "and", "mt",
                      "nal", "sp", "feg", "fea", "fee", "neph", "ne", "crn", "smt", "hemm")
const FLUID_PHASES = ("fl", "flc", "H2O", "aH2O", "DEW", "liq")
const MSH_PHASES   = ("ol", "wa", "ri", "opx", "hpcpx", "ak", "pv", "mw", "st", "coe", "qtz")   # re-equilibrated in MSH
const METAL_PHASES = ("feg", "fea", "fee")


# Laws at a_H2O = 1
# ======================================================================================================

# --- Bridgmanite H2O [wt%] against its own Al2O3 [wt%] (Litasov et al. 2003): linear, flat beyond
const BDG_AL = (0.0, 5.5, 15.0)
const BDG_W  = (1e-2, 0.14, 7.5e-3)
@inline function bdg_h2o(al)
    a = clamp(al, BDG_AL[1], BDG_AL[3])
    q = a <= BDG_AL[2] ? 1 : 2
    return BDG_W[q] + (BDG_W[q+1] - BDG_W[q]) * (a - BDG_AL[q]) / (BDG_AL[q+1] - BDG_AL[q])
end

# --- Stishovite → CaCl2-type transition of H2O- and Al-bearing silica, P [GPa] at T [K]: 25 GPa up to 2900 K (Ishii et
#     al. 2022: hydrous aluminous silica transforms near 25 GPa at 1200-2400 K; Tsutsumi et al. 2024: CaCl2 type down to
#     25 GPa at 2900 K), then their in situ Clapeyron slope, 76 K/GPa (Ishii et al. 2022)
const CACL_PB = (P0 = 25.0, T0 = 2900.0, dTdP = 76.0)
@inline cacl_boundary(T) = CACL_PB.P0 + max(T - CACL_PB.T0, zero(T)) / CACL_PB.dTdP

# --- Keppler form, f [GPa]; A [ppm bar⁻ⁿ], ΔH [J mol⁻¹], ΔV [m³ mol⁻¹] → wt%
@inline _keppler(f, P, T, A, n, ΔH, ΔV) = 1e-4A * (1e4f)^n * exp(-(ΔH + ΔV * 1e9P) / (R_GAS * T))

# --- In-house fit within its calibration box
@inline function _nam_fit(fit, P, T, n)
    Pc = clamp(P, fit.box[1]...); Tc = clamp(T, fit.box[2]...)
    return fit.p[1] * fh2o_ps94(Pc, Tc)^n * exp(-(fit.p[2] + fit.p[3] * Pc) / (R_GAS * Tc))
end

# --- Masks of what water_pt evaluates: bit k = NAM slot k (NAM_SLOTS order), bit N_NAM + 1 = the DHMS terms (K&O G*
#     and μ_H2O). What is outside the mask is not evaluated (laws 0, DHMS terms NaN)
@inline nam_bit(k) = UInt32(1) << (k - 1)
@inline nam_has(m::UInt32, k) = (m & nam_bit(k)) != 0
const NAM_DHMS = nam_bit(N_NAM + 1)
const NAM_ALL  = UInt32(2^(N_NAM + 1) - 1)

"""
    nam_laws(P, T, mask = NAM_ALL) -> NamedTuple

NAM saturation capacities [wt%] at a_H2O = 1, `P` [GPa], `T` [K]; each law clamped to its calibration box.
`pv` is the 100 ppm Al-free bridgmanite reference, `rAl`/`rNo` the ppv/pv ratios with and without Al (slot ppv).
Only the slots in `mask` (bit k: slot k of `NAM_SLOTS`) are evaluated, the others are 0; each evaluated law is the
same expression whatever the mask (ak = ri / 21 evaluates ri).
"""
function nam_laws(P, T, m::UInt32 = NAM_ALL)
    F = NAM_FIT
    z = zero(promote_type(typeof(P), typeof(T), Float64))
    h(s) = nam_has(m, getfield(NAM_SLOT, s))
    # olivine: Dong et al. (2021) water-saturated fit, ln C = (n/2) ln fH2O + b/T, n 0.6647, b 4905.54 K (Guimond et al.
    # 2022, Table 1: A 4.6838e-2 ppm bar^-n/2 = 1e-4^(n/2)), on the Withers et al. (2012) FTIR scale (0.633 x Bell 2003)
    ol = h(:ol) ? (Po = clamp(P, 0.01, 14.2); To = clamp(T, 1200.0, 2400.0);
                   1e-4exp(0.5 * 0.6647 * log(fh2o_ps94(Po, To)) + 4905.5403 / To)) : z
    Px, Tx = clamp(P, 0.01, 14.0), clamp(T, 500.0, 1500.0)
    Ta = max(Tx, 1073.0)                                                                        # Al term: data from 800 °C
    fx = h(:opx) || (h(:opxAl) && Ta == Tx) ? fh2o_ps94(Px, Tx) : z
    opx   = h(:opx) ? _keppler(fx, Px, Tx, 0.01354, 1.0, -4563.0, 12.1e-6) : z                     # Mierdel et al. 2007, En
    opxAl = h(:opxAl) ? _keppler(Ta == Tx ? fx : fh2o_ps94(Px, Ta), Px, Ta, 0.042, 0.5, -79685.0, 11.3e-6) : z  # ... Al
    # cpx: pure diopside and its Al term (per IV-Al p.f.u., the CaTs fraction), Gavrilenko (2008, thesis; Bell et al.
    # 1995 IR calibration) Tables 3.1-5 (2-10 GPa, 700-1100 °C) and 3.1-6 (Di-CaTs, 1.5-2.5 GPa, 900-1100 °C),
    # refitted on PS94 fH2O with n = 1/2 (her fit: n = 1 on Holland & Powell 1998 fH2O); the Al term shares ΔV
    di = h(:di) ? (Pd = clamp(P, 0.01, 10.0); Td = clamp(T, 973.15, 1373.15);
                   _keppler(fh2o_ps94(Pd, Td), Pd, Td, 5.556, 0.5, 1005.0, 8.033e-6)) : z
    cpxAl = h(:cpxAl) ? (Pk = clamp(P, 0.01, 2.5); Tk = clamp(T, 1173.15, 1373.15);
                         _keppler(fh2o_ps94(Pk, Tk), Pk, Tk, 0.1134, 0.5, -75381.0, 8.033e-6)) : z
    jd = h(:jd) ? (Pc = clamp(P, 1e-4, 10.0); Tc = clamp(T, 873.0, 973.0);
                   _keppler(fh2o_ps94(Pc, Tc), Pc, Tc, 7.144, 0.5, 0.0, 8.019e-6)) : z                # Bromiley & Keppler 2004
    grt = h(:grt) ? _nam_fit(F.grt, P, T, 0.5) : z                       # pyrope, Bell-scale studies (NAMfits)
    coe = h(:coe) ? 1e-4max(-49.0 + 6.0clamp(P, 1e-4, 10.0) + 0.06clamp(T, 800.0, 1073.0), 0.0) : z
    wa  = h(:wa) ? _nam_fit(F.wa, P, T, 1.0) : z
    ri  = h(:ri) || h(:ak) ? _nam_fit(F.ri, P, T, 1.0) : z
    hpx = h(:hpx) ? (hp = F.hpx; Ph = clamp(P, hp.box[1]...); Th = clamp(T, hp.box[2]...);
                     1e-4hp.p[1] * fh2o_ps94(Ph, Th)^0.5 * exp(-(hp.p[2] + 1e9hp.p[3] * Ph) / (R_GAS * Th))) : z
    # stishovite: Chen et al. 2024 (Al term left out) below the CaCl2-type transition, CaCl2-type fit at and above it
    st = h(:st) ? (Ps = clamp(P, 0.01, 60.01); Ts = clamp(T, 800.0, 1500.0);
                   P < cacl_boundary(T) ? 1e-4 * 24.0 * fh2o_ps94(Ps, Ts)^0.5 * exp(-(-3065.0 + 4.29e-6 * 1e9Ps) / (R_GAS * Ts)) :
                                          _nam_fit(F.cacl, P, T, 0.5)) : z
    apbo = h(:apbo) ? _nam_fit(F.apbo, P, T, 0.5) : z
    # ppv/pv water ratios: the fitted Townsend et al. (2016) D is C_pv/C_ppv, so ppv holds pv/D
    dm(p, Pd, Td) = exp((p[1] + p[2] * Pd - Td * (p[3] + p[4] * Pd + p[5] * Td + p[6])) / Td)
    Pq, Tq = clamp(P, 90.0, 135.0), clamp(T, 1000.0, 4000.0)
    rAl, rNo = h(:ppv) ? (1 / dm(F.ppv.al, Pq, Tq), 1 / dm(F.ppv.noal, Pq, Tq)) : (z, z)
    # plagioclase: constant 100 µg/g (no P-T law yet; the lunar best fit's anorthosite capacity, Wsol_ccrust = 0.01 wt%)
    return (ol = ol, opx = opx, opxAl = opxAl, di = di, jd = jd, cpxAl = cpxAl, grt = grt, coe = coe, pl = 1e-2, wa = wa, ri = ri,
            hpx = hpx, ak = ri / 21, st = st, apbo = apbo, pv = 3e-3, rAl = rAl, rNo = rNo, mw = 5e-3, cf = 3e-3, capv = 0.0,
            crst = 1e-4)
end
