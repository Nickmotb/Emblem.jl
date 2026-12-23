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

# --- The same within the data's box, (Plo, Phi) [GPa] and (Tlo, Thi) [K]
@inline function _keppler(P, T, Pb::NTuple{2}, Tb::NTuple{2}, A, n, ΔH, ΔV)
    Pc, Tc = clamp(P, Pb...), clamp(T, Tb...)
    return _keppler(fh2o_ps94(Pc, Tc), Pc, Tc, A, n, ΔH, ΔV)
end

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
    # Olivine, pyroxenes, garnet, high-P clinoenstatite, wadsleyite, ringwoodite: Keppler form fitted in ln C, studies
    # weighted alike, every run at the a_H2O EMBLEM gives it (beside excess water: the silicate-bearing liquid's, default
    # dry solidus; beside a melt of measured water: the melt law's). Boxes: the data's P and T.
    # olivine: 179 runs, 0.3-14.5 GPa, on the Withers et al. (2012) FTIR scale (0.633 x Bell 2003)
    ol = h(:ol) ? _keppler(P, T, (0.01, 14.5), (983.15, 2273.15), 0.00866424, 1.0, 10472.3, 8.959e-6) : z
    # opx: 49 runs, 0.2-7.5 GPa (Rauch & Keppler 2002, Mierdel & Keppler 2004, Mierdel et al. 2007, Kovács et al. 2012,
    # Férot & Bolfan-Casanova 2012, Tenner et al. 2009, Novella et al. 2014); the Al term on the record's Al weight
    Px, Tx = clamp(P, 0.01, 7.5), clamp(T, 973.15, 1708.15)
    fx = h(:opx) || h(:opxAl) ? fh2o_ps94(Px, Tx) : z
    opx   = h(:opx) ? _keppler(fx, Px, Tx, 0.00228328, 1.0, -23334.2, 13.27e-6) : z
    opxAl = h(:opxAl) ? _keppler(fx, Px, Tx, 320.692, 0.5, 6567.9, 10.17e-6) : z
    # cpx: diopside and its Al term (per IV-Al p.f.u., the CaTs fraction), 45 runs, 1.5-10 GPa: Gavrilenko (2008, thesis;
    # Bell et al. 1995 IR calibration), Kovács et al. 2012, and beside melt Aubaud et al. 2008, Tenner et al. 2009,
    # Novella et al. 2014
    Pd, Td = clamp(P, 0.01, 10.0), clamp(T, 973.15, 1713.15)
    fd = h(:di) || h(:cpxAl) ? fh2o_ps94(Pd, Td) : z
    di    = h(:di) ? _keppler(fd, Pd, Td, 180.119, 0.5, 35283.7, 7.832e-6) : z
    cpxAl = h(:cpxAl) ? _keppler(fd, Pd, Td, 2.4877, 0.5, -33423.8, 3.32e-6) : z
    jd = h(:jd) ? _keppler(P, T, (1e-4, 10.0), (873.0, 973.0), 7.144, 0.5, 0.0, 8.019e-6) : z         # Bromiley & Keppler 2004
    # garnet: 48 runs, 1.5-12 GPa (pyrope, Bell scale: Lu & Keppler 1997, Withers et al. 1998, Mookherjee & Karato 2010,
    # Chen et al. 2025; beside melt Hauri et al. 2006, Adam et al. 2016, Aubaud, Tenner, Novella)
    grt = h(:grt) ? _keppler(P, T, (0.01, 12.0), (1273.0, 1713.15), 0.75666, 0.5, -7536.4, 4.763e-6) : z
    coe = h(:coe) ? 1e-4max(-49.0 + 6.0clamp(P, 1e-4, 10.0) + 0.06clamp(T, 800.0, 1073.0), 0.0) : z
    # wadsleyite: 55 runs (Dong et al. 2021's table, Fei & Katsura 2021, Litasov et al. 2011 with its melts' measured water)
    wa  = h(:wa) ? _keppler(P, T, (13.5, 21.0), (1473.15, 2373.15), 82.4386, 1.0, 67994.8, 11.9e-6) : z
    # ringwoodite: 21 runs (Dong et al. 2021's table)
    ri  = h(:ri) || h(:ak) ? _keppler(P, T, (16.5, 23.2), (1673.15, 2073.15), 0.00638893, 1.0, -22285.2, 9.601e-6) : z
    # high-P clinoenstatite: 13 runs (Withers & Hirschmann 2007, Tenner et al. 2012)
    hpx = h(:hpx) ? _keppler(P, T, (8.0, 13.4), (1373.15, 1723.15), 0.108704, 0.5, -27033.0, 3.123e-6) : z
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
