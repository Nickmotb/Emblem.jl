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

# --- CaCl2-type transition of stishovite (Umemoto 2006 points), P [GPa] against T [K]
const CACL_T = SVector(563.2, 706.0, 833.9, 945.3, 1055.0, 1141.0, 1212.0, 1282.0, 1347.0, 1400.0, 1476.0, 1544.0, 1652.0, 1894.0)
const CACL_P = SVector(19.00, 22.80, 26.60, 30.40, 34.20, 38.00, 41.80, 45.60, 49.40, 53.20, 57.00, 60.80, 64.60, 68.40)

# --- Keppler form, f [GPa]; A [ppm bar⁻ⁿ], ΔH [J mol⁻¹], ΔV [m³ mol⁻¹] → wt%
@inline _keppler(f, P, T, A, n, ΔH, ΔV) = 1e-4A * (1e4f)^n * exp(-(ΔH + ΔV * 1e9P) / (R_GAS * T))

# --- In-house fit within its calibration box
@inline function _nam_fit(fit, P, T, n)
    Pc = clamp(P, fit.box[1]...); Tc = clamp(T, fit.box[2]...)
    return fit.p[1] * fh2o_ps94(Pc, Tc)^n * exp(-(fit.p[2] + fit.p[3] * Pc) / (R_GAS * Tc))
end

"""
    nam_laws(P, T) -> NamedTuple

NAM saturation capacities [wt%] at a_H2O = 1, `P` [GPa], `T` [K]; each law clamped to its calibration box.
`pv` is the 100 ppm Al-free bridgmanite reference, `rAl`/`rNo` the ppv/pv ratios with and without Al.
"""
function nam_laws(P, T)
    F = NAM_FIT
    Po, To = clamp(P, 0.01, 14.2), clamp(T, 1200.0, 2400.0)
    # olivine: Dong et al. (2021) water-saturated fit, ln C = (n/2) ln fH2O + b/T, n 0.6647, b 4905.54 K (Guimond et al.
    # 2022, Table 1: A 4.6838e-2 ppm bar^-n/2 = 1e-4^(n/2)), on the Withers et al. (2012) FTIR scale (0.633 x Bell 2003)
    ol = 1e-4exp(0.5 * 0.6647 * log(fh2o_ps94(Po, To)) + 4905.5403 / To)
    Px, Tx = clamp(P, 0.01, 14.0), clamp(T, 500.0, 1500.0); fx = fh2o_ps94(Px, Tx)
    opx   = _keppler(fx, Px, Tx, 0.01354, 1.0, -4563.0, 12.1e-6)                               # Mierdel et al. 2007, En
    Ta    = max(Tx, 1073.0)                                                                     # Al term: data from 800 °C
    opxAl = _keppler(Ta == Tx ? fx : fh2o_ps94(Px, Ta), Px, Ta, 0.042, 0.5, -79685.0, 11.3e-6)  # Mierdel et al. 2007, Al
    # cpx: pure diopside and its Al term (per IV-Al p.f.u., the CaTs fraction), Gavrilenko (2008, thesis; Bell et al.
    # 1995 IR calibration) Tables 3.1-5 (2-10 GPa, 700-1100 °C) and 3.1-6 (Di-CaTs, 1.5-2.5 GPa, 900-1100 °C),
    # refitted on PS94 fH2O with n = 1/2 (her fit: n = 1 on Holland & Powell 1998 fH2O); the Al term shares ΔV
    Pd, Td = clamp(P, 0.01, 10.0), clamp(T, 973.15, 1373.15)
    di = _keppler(fh2o_ps94(Pd, Td), Pd, Td, 5.556, 0.5, 1005.0, 8.033e-6)
    Pk, Tk = clamp(P, 0.01, 2.5), clamp(T, 1173.15, 1373.15)
    cpxAl = _keppler(fh2o_ps94(Pk, Tk), Pk, Tk, 0.1134, 0.5, -75381.0, 8.033e-6)
    Pc, Tc = clamp(P, 1e-4, 10.0), clamp(T, 873.0, 973.0)
    jd = _keppler(fh2o_ps94(Pc, Tc), Pc, Tc, 7.144, 0.5, 0.0, 8.019e-6)                       # Bromiley & Keppler 2004
    Pg, Tg = clamp(P, 0.01, 10.0), clamp(T, 700.0, 1500.0)
    grt = _keppler(fh2o_ps94(Pg, Tg), Pg, Tg, 0.866, 0.5, 2580.0, 5.71e-6)                     # Lu & Keppler 1997 form
    coe = 1e-4max(-49.0 + 6.0clamp(P, 1e-4, 10.0) + 0.06clamp(T, 800.0, 1073.0), 0.0)
    wa, ri = _nam_fit(F.wa, P, T, 1.0), _nam_fit(F.ri, P, T, 1.0)
    h = F.hpx; Ph, Th = clamp(P, h.box[1]...), clamp(T, h.box[2]...)
    hpx = 1e-4h.p[1] * fh2o_ps94(Ph, Th)^0.5 * exp(-(h.p[2] + 1e9h.p[3] * Ph) / (R_GAS * Th))
    # stishovite: Chen et al. 2021 below the CaCl2 transition (Umemoto 2006, linear beyond), CaCl2-type fit above
    k  = clamp(searchsortedlast(CACL_T, T), 1, length(CACL_T) - 1)
    Pb = CACL_P[k] + (CACL_P[k+1] - CACL_P[k]) * (T - CACL_T[k]) / (CACL_T[k+1] - CACL_T[k])
    Ps, Ts = clamp(P, 0.01, 60.01), clamp(T, 800.0, 1500.0)
    st = P <= Pb ? 1e-4 * 24.0 * fh2o_ps94(Ps, Ts)^0.5 * exp(-(-3065.0 + 4.29e-6 * 1e9Ps) / (R_GAS * Ts)) : _nam_fit(F.cacl, P, T, 0.5)
    apbo = _nam_fit(F.apbo, P, T, 0.5)
    # ppv/pv water ratios: the fitted Townsend et al. (2016) D is C_pv/C_ppv, so ppv holds pv/D
    dm(p, Pd, Td) = exp((p[1] + p[2] * Pd - Td * (p[3] + p[4] * Pd + p[5] * Td + p[6])) / Td)
    Pd, Td = clamp(P, 90.0, 135.0), clamp(T, 1000.0, 4000.0)
    return (ol = ol, opx = opx, opxAl = opxAl, di = di, jd = jd, cpxAl = cpxAl, grt = grt, coe = coe, pl = 0.0, wa = wa, ri = ri,
            hpx = hpx, ak = ri / 21, st = st, apbo = apbo, pv = 3e-3, rAl = 1 / dm(F.ppv.al, Pd, Td),
            rNo = 1 / dm(F.ppv.noal, Pd, Td), mw = 5e-3, cf = 3e-3, capv = 0.0, crst = 1e-4)
end
