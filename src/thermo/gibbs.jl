# Standard-state data and Gibbs energies, in Holland & Powell (1998) form.
# 
# Fluid-gas species require only thermal scaling of G0:
#       G(T) = G0 − (T−Tr)·S + ∫Cp dT − T∫Cp/T dT   with    Cp = c1 + c2·T + c3·T⁻² + c5·T⁻½   (Tr = 298.15 K)
#                                                           G0 = H − Tr·(S − Σ S_elements) [J/mol]
#
# Solids integrate in pressure as well using a Murnaghan volume term: 
#       (V0 [J/bar], b1, b5 thermal expansion, b6 = K0 [bar], b7 = dK/dT, b8 = K′).
# ======================================================================================================
# ======================================================================================================

const T_REF = 298.15 # K

# --- C-O-H gases at 1 bar (HP98)
const H2_DATA  = (G0 = -0.0045494, H =  0.0,      S = 130.7,  c1 = 23.3,  c2 =  4.627e-3,  c3 = 0.0,       c5 =  76.3)
const O2_DATA  = (G0 =  0.0,       H =  0.0,      S = 205.2,  c1 = 48.3,  c2 = -6.91e-4,   c3 = 499200.0,  c5 = -420.7)
const H2O_DATA = (G0 = -228542.3,  H = -241810.0, S = 188.8,  c1 = 40.1,  c2 =  8.656e-3,  c3 = 487500.0,  c5 = -251.2)
const CO2_DATA = (G0 = -394332.9,  H = -393510.0, S = 213.7,  c1 = 87.8,  c2 = -2.644e-3,  c3 = 706400.0,  c5 = -998.9)
const CO_DATA  = (G0 = -137163.7,  H = -110530.0, S = 197.67, c1 = 45.7,  c2 = -9.7e-5,    c3 = 662700.0,  c5 = -414.7)
const CH4_DATA = (G0 = -50695.63,  H = -74810.0,  S = 186.26, c1 = 150.1, c2 =  2.062e-3,  c3 = 3427700.0, c5 = -2650.4)

# --- Carbon polymorphs (HP98)
const GPH_DATA  = (G0 = -32.79654,   H = 0.0,       S  =  5.85,      c1 = 51.0,      c2 = -4.428e-3,  c3 =  488600.0,  c5 = -805.5,
                   V0 =  0.5298,    b1 = 0.484e-4,  b5 = -0.484e-3,  b6 = 390000.0,  b7 = -58.5,      b8 =  4.0)
const DIAM_DATA = (G0 =  3125.636,   H = 2100.0,    S  =  2.3,       c1 = 24.3,      c2 = 6.272e-3,   c3 = -377400.0,  c5 = -273.4,
                   V0 =  0.3417,    b1 = 0.165e-4,  b5 = -0.165e-3,  b6 = 5800000.0, b7 = -870.0,     b8 =  4.0)

# --- Ethane: NASA Glenn polynomials (McBride, Gordon & Reno 1993,
#     NASA TM-4513, entry C2H6 "L 8/88"): H = ΔfH°(298.15), S°(298.15), and Cp refit to the HP form over
#     298.15-3000 K (dev/fit_c2h6.jl: max misfit 2.0 J/mol/K at 298 K, rms 0.48).
const C2H6_H    = -83851.54402520118   # J/mol
const C2H6_S    = 229.22135965554432   # J/mol/K
const C2H6_DATA = (G0 = C2H6_H - T_REF * (C2H6_S - 2GPH_DATA.S - 3H2_DATA.S), H = C2H6_H, S = C2H6_S,
                   c1 = 289.50738186296303, c2 = -0.00843050172566915, c3 = 6.097727802958536e6, c5 = -5199.553741215294)

# --- EMOG(D) solids (HP98): magnesite, enstatite, forsterite
const MAG_DATA = (G0 = -1027504.0,  S  = 65.1,      c1 =  186.4,     c2 = -0.3772e-2,  c3 =  0.0,       c5 = -1886.2,
                  V0 =  2.803,      b1 = 0.648e-4,  b5 = -0.648e-3,  b6 =  1460000.0,  b7 = -219.0,     b8 =  4.0)
const EN_DATA  = (G0 = -2915760.0,  S  = 132.5,     c1 =  356.2,     c2 = -0.299e-2,   c3 = -596900.0,  c5 = -3185.3,
                  V0 =  6.262,      b1 = 0.505e-4,  b5 = -0.505e-3,  b6 =  1070000.0,  b7 = -160.5,     b8 =  4.0)
const FO_DATA  = (G0 = -2053138.0,  S  = 95.1,      c1 =  233.3,     c2 =  0.1494e-2,  c3 = -603800.0,  c5 = -1869.7,
                  V0 =  4.366,      b1 = 0.613e-4,  b5 = -0.613e-3,  b6 =  1250000.0,  b7 = -187.5,     b8 =  4.0)

# --- Fluid species data in SP order (CH4, H2O, CO2, H2, CO, O2, C2H6)
const SPECIES_G0 = (CH4_DATA, H2O_DATA, CO2_DATA, H2_DATA, CO_DATA, O2_DATA, C2H6_DATA)

# Gibbs energies
# ======================================================================================================

# --- G(T) at 1 bar [J/mol]
@inline function gibbs(T, d)
    F  = float_type(T)
    d  = to_type(F, d)
    Tr = convert(F, T_REF)
    ΔH = d.c1 * (T - Tr) + d.c2 * (T^2 - Tr^2) / 2 - d.c3 * (1 / T - 1 / Tr) + 2d.c5 * (sqrt(T) - sqrt(Tr))
    ΔS = d.c1 * log(T / Tr) + d.c2 * (T - Tr) - d.c3 * (1 / T^2 - 1 / Tr^2) / 2 - 2d.c5 * (1 / sqrt(T) - 1 / sqrt(Tr))
    return d.G0 - (T - Tr) * d.S + ΔH - T * ΔS
end

# --- ∫V dP (Murnaghan) [J/mol]
@inline function gibbs_volume(Pbar, T, d)
    F   = float_type(Pbar, T)
    d   = to_type(F, d)
    Tr  = convert(F, T_REF)
    V0T = d.V0 * exp(d.b1 * (T - Tr) + 2d.b5 * (sqrt(T) - sqrt(Tr)))
    K   = d.b6 + d.b7 * (T - Tr)
    Kp  = d.b8
    return V0T * K / (Kp - 1) * ((1 + Kp * (Pbar - 1) / K)^(1 - 1 / Kp) - 1)
end

# --- Solid G(Pbar, T) [J/mol]
@inline gibbs_solid(Pbar, T, d) = gibbs(T, d) + gibbs_volume(Pbar, T, d)

# --- μ°(g/d) of the carbon polymorph stable at P-T [J/mol]
@inline mu_carbon(Pbar, T) = min(gibbs_solid(Pbar, T, GPH_DATA), gibbs_solid(Pbar, T, DIAM_DATA))
