# In-house fits for the solid water laws
# ======================================================================================================
# ======================================================================================================

include("levenberg_marquardt.jl")


# NAM laws
# ======================================================================================================

# --- C = A f_H2O^n exp(-(ΔH + ΔV P)/RT), P [GPa] (kGPa) or ΔV in m³ mol⁻¹ with P [Pa] (kPa); x rows = (P, T)
_nam_kGPa(n) = (x, p) -> [p[1] * fh2o_ps94(x[i, 1], x[i, 2])^n * exp(-(p[2] + p[3] * x[i, 1]) / (R_GAS * x[i, 2])) for i in axes(x, 1)]
_nam_kPa(n)  = (x, p) -> [p[1] * fh2o_ps94(x[i, 1], x[i, 2])^n * exp(-(p[2] + 1e9p[3] * x[i, 1]) / (R_GAS * x[i, 2])) for i in axes(x, 1)]
_nam_box(P, T) = (extrema(P), extrema(T))

function nam_fits()
    # wadsleyite (Dong; Litasov), wt%
    Pw = [14.5, 15.2, 15.2, 15.5, 16, 16, 17, 18.5, 19, 19, 20, 20, 20, 14.0, 14.0, 14.0, 15.0, 15.5, 16.0, 18.5, 20.0, 20.0]
    Tw = [1873.0, 1673, 1873, 1673, 1773, 1773, 1673, 1673, 1723, 1923, 1773, 1873, 2173, 1473, 1573, 1673, 1573, 1673, 1773, 1573, 1773, 1873]
    Ww = [0.6, 2.49, 0.56, 1.06, 0.47, 1.0, 1.15, 1.31, 0.85, 0.35, 0.95, 0.8, 0.4, 2.07, 1.83, 0.81, 1.02, 0.58, 0.55, 1.13, 0.52, 0.44]
    wa = (p = lm_fit(_nam_kGPa(1.0), [Pw Tw], Ww, [1e-8, -1e4, 1e4]), box = _nam_box(Pw, Tw))
    # ringwoodite (Dong 2020), wt%
    Pr = [19.0, 21.0, 21.0, 23.0, 23.0, 23.0]; Tr = [1823.0, 1823.0, 1973.0, 1723.0, 1800.0, 2000.0]
    Wr = [1.16, 1.04, 0.89, 1.60, 1.74, 0.87]
    ri = (p = lm_fit(_nam_kGPa(1.0), [Pr Tr], Wr, [1e-2, -1e4, 1e4]), box = _nam_box(Pr, Tr))
    # high-P clinoenstatite, ppm
    Ph = [8.0, 10, 10.2, 11.6, 13.4, 13.4]; Th = [1300.0, 1100, 1400, 1400, 1300, 1400] .+ T_ZERO_C
    Wh = [0.12, 0.10, 0.19, 0.16, 0.49, 0.35] .* 1e4
    hpx = (p = lm_fit(_nam_kPa(0.5), [Ph Th], Wh, [1e-2, -1e2, 1e-9]), box = _nam_box(Ph, Th))
    # CaCl2-type stishovite, wt% (a ones(3) start lands in a negative-A minimum)
    Tc = [2900.0, 2950, 3000, 3050, 3250, 3300, 3350, 3400, 3400, 3450, 3500]
    Pc = [25.0, 42.0, 41.0, 29, 58.0, 31.0, 51.0, 42.0, 59.0, 50.0, 100]
    Wc = [0.51, 0.79, 1.27, 0.82, 3.38, 0.76, 1.18, 1.51, 1.85, 1.13, 2.58]
    cacl = (p = lm_fit(_nam_kGPa(0.5), [Pc Tc], Wc, [1e-2, 1e4, 3e3]), box = _nam_box(Pc, Tc))
    # alpha-PbO2 silica (seifertite), wt%
    Ta = [3650.0, 3800.0, 3850.0, 3850.0, 4100.0]; Pa = [143.0, 144.0, 141.0, 128.0, 142.0]
    Wa = [1.99, 1.97, 1.84, 1.94, 1.74]
    apbo = (p = lm_fit(_nam_kGPa(0.5), [Pa Ta], Wa, [1e-6, -1e4, 1e3]), box = _nam_box(Pa, Ta))
    # post-perovskite / bridgmanite water ratio D = C_pv / C_ppv (Townsend et al. 2016), with and without Al
    dmod(x, p) = @. exp((p[1] + p[2] * x[:, 1] - x[:, 2] * (p[3] + p[4] * x[:, 1] + p[5] * x[:, 2] + p[6])) / x[:, 2])
    Tal = [1800.0, 2750, 3550, 1850, 2620, 3300, 3900, 1890, 2500, 3100, 3650, 1950, 2420, 2800, 3350, 3750, 1910, 2380, 2750, 3200, 3510, 4000]
    Pal = [90.0, 90, 90, 100, 100, 100, 100, 110, 110, 110, 110, 120, 120, 120, 120, 120, 130, 130, 130, 130, 130, 130]
    Dal = [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    Tno = [1080.0, 1200, 1310, 1670, 2820, 1075, 1130, 1230, 1380, 1700, 2900, 1030, 1100, 1170, 1240, 1420, 1770, 3000,
           1050, 1120, 1190, 1250, 1450, 1800, 3030, 1060, 1125, 1200, 1260, 1470, 1850, 3200]
    Pno = [90.0, 90, 90, 90, 90, 100, 100, 100, 100, 100, 100, 110, 110, 110, 110, 110, 110, 110, 120, 120, 120, 120, 120,
           120, 120, 130, 130, 130, 130, 130, 130, 130]
    Dno = [12.5, 10.0, 7.5, 5.0, 2.5, 15.0, 12.5, 10.0, 7.5, 5.0, 2.5, 17.5, 15.0, 12.5, 10.0, 7.5, 5.0, 2.5, 17.5, 15.0,
           12.5, 10.0, 7.5, 5.0, 2.5, 17.5, 15.0, 12.5, 10.0, 7.5, 5.0, 2.5]
    p0  = [1e-6, 1e-6, 1e-6, 1e-2, 1e-5, 1e-2]
    ppv = (al = lm_fit(dmod, [Pal Tal], Dal, p0), noal = lm_fit(dmod, [Pno Tno], Dno, p0))
    sv(f) = (p = SVector{3}(f.p), box = f.box)
    return (wa = sv(wa), ri = sv(ri), hpx = sv(hpx), cacl = sv(cacl), apbo = sv(apbo),
            ppv = (al = SVector{6}(ppv.al), noal = SVector{6}(ppv.noal)))
end


# DHMS calibration
# ======================================================================================================

# --- Phase H MgSiO2(OH)2: Cp = pv + br - per; phase D's α and K_T(T) shape at K0 = 196 GPa (Nishi 2014, Ohtani 2014).
#     ΔfH, S exact on Nishi's phD = phH + St line (Fig 2a); effective V0 and K' fitted to his phH-in curve (Fig 2b)
function ko_phH(A::AH2OFit; p0 = [3.35, 4.0])
    D, br, pv, per, st = KO16[4], KO16[8], KO16[14], KO16[15], KO16[16]
    s = (D.β0 + D.β1 * 298.15 + D.β2 * 298.15^2 + D.β3 * 298.15^3)^-1 / 1.9607e6
    row(H, S, V0, Kp) = ko_row(1, 1, 1, H, S, pv.a + br.a - per.a, 1e5(pv.b + br.b - per.b), pv.c + br.c - per.c,
                               1e5(pv.d + br.d - per.d), pv.e + br.e - per.e, pv.f + br.f - per.f, pv.g + br.g - per.g,
                               V0, Kp, 0, 1e7s * D.β0, 1e10s * D.β1, 1e15s * D.β2, 1e17s * D.β3, 1e5D.α0, 1e9D.α1, D.α2, D.α3)
    mu(P, T) = mu_h2o(P, T) + R_GAS * T * ln_ah2o(P, T, A)
    dGa(h, P, T) = 1.18g_ko(h, P, T) + 0.40g_ko(st, P, T) - g_ko(D, P, T) - 0.05mu(P, T)   # 0.05 H2O balances K&O's phD
    function hs(V0, Kp) # G is linear in (ΔfH, S): exact on the two Fig 2a points
        g1 = dGa(row(0, 0, V0, Kp), 45.4, 873.15) / 1.18; g2 = dGa(row(0, 0, V0, Kp), 48.6, 1308.15) / 1.18
        S = (g2 - g1) / 435.0
        return row((873.15S - g1) / 1e3, S, V0, Kp)
    end
    function dGc(h, P, T) # phH against the phH-free assemblage of its own bulk
        m = mu(P, T)
        G = ntuple(k -> g_ko(KO16[k], P, T) - KO16[k].h * m, Val(length(KO16)))
        i, j, ni, nj = msh_min(1.0, 1.0, G, KO16)
        return g_ko(h, P, T) - m - ni * G[i] - nj * G[j]
    end
    tg = ((28.0, 903.15), (31.5, 1073.15), (34.0, 1173.15))
    p  = lm_fit((x, q) -> [dGc(hs(q[1], q[2]), P, T) / 5e3 for (P, T) in tg], zeros(3), zeros(3), p0)
    return hs(p[1], p[2])
end

# --- a_H2O map extended with the activities that set Nishi et al. (2014) Fig 2 dehydration lines
function msh_setup(; Pmax = 60.0, n = 3)
    D, pv, st = KO16[4], KO16[14], KO16[16]
    aD(h, P, T) = exp(-((236g_ko(pv, P, T) + 80g_ko(st, P, T) - 200g_ko(D, P, T)) / 226 + mu_h2o(P, T)) / (R_GAS * T))
    aH(h, P, T) = exp((g_ko(h, P, T) - g_ko(pv, P, T) - mu_h2o(P, T)) / (R_GAS * T))
    pts = ((30.0, 1187.0, aD), (40.0, 1105.0, aD), (48.6, 1035.0, aD), (40.0, 997.0, aH), (50.0, 1030.0, aH), (57.9, 1056.0, aH))
    A = ah2o_fit(); h = ko_phH(A)
    for _ in 1:n
        A = ah2o_fit(Tuple((q[1], q[2], q[3](h, q[1], q[2] + T_ZERO_C)) for q in pts); Pmax = Pmax)
        h = ko_phH(A)
    end
    return A, (KO16..., h)
end


# Constants (computed at precompile)
# ======================================================================================================

const NAM_FIT = nam_fits()
const AH2O_MAP, KO17 = msh_setup()
