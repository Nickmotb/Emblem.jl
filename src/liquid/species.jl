# The species of a liquid (melt or fluid), their sizes, the costs of their contacts and their constants.
#   A species i is made from the surroundings (x = ln a_C, la = ln a_H2O, f = log10 fO2) and from ν_i silicate oxygens (ln a_s):
#       ln y_i + c_i = q_i,      q_i = q0_i + C_i x + H_i la + ½ O_i ln10 f + ν_i ln a_s        (c_i: contacts, energy.jl)
#   C_i, H_i, O_i, ν_i: its carbon, H2O-equivalent hydrogen, excess oxygen and silicate oxygen.
#   OH needs no line of its own: y_OH² = K2 y_H2O y_O, and its surface counts as half a water and half a silicate oxygen.
# Derivation: DevLog/MixingEnergy.pdf.
# ======================================================================================================
# ======================================================================================================

# --- Slots: the fluid species (SP), then the two that hold silicate oxygen: carbonate and the unused silicate oxygen
const LQ     = merge(SP, (CO3 = N_SPECIES + 1, O = N_SPECIES + 2))
const N_LIQ  = length(LQ)
const LiqVec = SVector{N_LIQ}

# --- What one of each species holds: carbon, hydrogen as H2O, excess oxygen, silicate oxygen
const LIQ_C   = LiqVec(NU_C..., 1.0, 0.0)
const LIQ_H   = LiqVec(NU_H2..., 0.0, 0.0)
const LIQ_O   = LiqVec(NU_EXO..., 2.0, 0.0)
const LIQ_S   = LiqVec(zero(NU_C)..., 1.0, 1.0)
const LIQ_ALL = hcat(LIQ_C, LIQ_H, LIQ_O, LIQ_S)

const LIQ_ABSENT = -80.0                                       # ln share of an absent species (and the least of a present one)


# Constants
# ======================================================================================================

# --- Water in a silicate melt, fitted to solubility data: H2O(fluid) = H2O(melt) (1), H2O + O = 2 OH (2) [J/mol, J/mol/K],
#     the size A of a silicate oxygen, the volume of water in the melt at 1 bar [cm³/mol] (Ochs & Lange 1999) with its Murnaghan
#     K0 [GPa] and K′. Above Pmax [GPa] the cost is held
const MELT_WATER = (dH1 = -41718.0, dS1 = -118.195, dH2 = 56800.0, dS2 = 30.09, A = 2.58884, V0 = 22.9, K0 = 0.48861, Kp = 8.0,
                    Pmax = 25.0)

# --- Carbonate, CO2 + O = CO3, as ΔH [J/mol], ΔS [J/mol/K], ΔV [J/bar, with melt_compression], V2 [J/bar, constant]: its pure liquid,
#     from the carbonated solidus (Dasgupta & Hirschmann 2010), and dilute in a silicate melt, from the CO2 solubility and
#     carbonate-rich melts, with the slope cCa in X_Ca (from 0.4); its size over a silicate oxygen's
const CARB_DV        = MAG_DATA.V0 + EN_DATA.V0 / 2 - FO_DATA.V0
const MELT_CARBONATE = (pure   = (ΔH = -47300.19, ΔS = -128.4663, ΔV = 2.743845, V2 = -0.8953661),
                        dilute = (ΔH = -32054.65, ΔS = -131.1033, ΔV = CARB_DV, V2 = 0.135167), cCa = 3.156458, size = 0.983482)

# --- Molecules in a dry silicate melt, ln(X/f) [bar⁻¹] per mole of oxides = lnK0 − ΔV (P − 1 bar)/RT, ΔV in cm³/mol
#     H2: Hirschmann et al. (2012); CH4: Ardia et al. (2013)
const MELT_H2  = (basalt = (lnK0 = -11.403, ΔV = 10.6), andesite = (lnK0 = -10.591, ΔV = 11.3), peridotite = (lnK0 = -12.5, ΔV = 10.6))
const MELT_CH4 = (lnK0 = -7.63 - 4LN10, ΔV = 26.85)

# --- CO: ln(X/f) = ΔS/R − ΔV w(P)/RT (fitted; w: melt_compression, ΔV in J/bar). CO2 molecules cost `CO2` RT more than CO: basalt
#     glasses show none
const MELT_CO = (ΔS = -118.7015, ΔV = 2.892532, CO2 = 3.0)

# --- Water beside CO2 (Aranovich & Newton 1999; its pressure term held above 1.95 GPa, fitted to the critical curve of Abramson et
#     al. 2017) and beside H2 (critical curve of Vlasov et al. 2023, held above 4 GPa) [J per mole of mixture; P in GPa]. Both fade
#     in a thin gas. Other pairs of molecules cost nothing
@inline cost_water_CO2(P, T) = (12893 - _law(P, 6.501) * T) * _dense(P) + _law(P, 10.112) * min(P, _law(P, 1.95)) * T
@inline cost_water_H2(P)     = (18886 + 9981 * min(P, _law(P, 4))) * _dense(P)
@inline _dense(P) = 1 - exp(-200P)

# --- A constant in the number type of x
@inline _law(x, v) = convert(typeof(x), v)


# The silicate
# ======================================================================================================

# --- Oxygens of the oxides [mol O / g]
@inline silicate_oxygens(n) = 2n[OX.SiO2] + 3n[OX.Al2O3] + n[OX.FeO] + n[OX.MgO] + n[OX.CaO] + n[OX.Na2O] + 3n[OX.Cr2O3]

# --- Shape of the volume CO2 takes in the solids, MgCO3 + ½ Mg2Si2O6 = Mg2SiO4 + CO2: ∫ΔV dP / ΔV(1 bar) [bar]
@inline function melt_compression(Pbar)
    T = _law(Pbar, T_REF)
    return (gibbs_volume(Pbar, T, MAG_DATA) + gibbs_volume(Pbar, T, EN_DATA) / 2 - gibbs_volume(Pbar, T, FO_DATA)) / _law(Pbar, CARB_DV)
end

# --- ln G: the oxygens CO2 can take, from the tetrahedra N and the modifiers M of a melt with its solid, G = 4 M²/(2N − M), and the
#     Ca share of the modifiers. 2N − M → 0 at olivine's composition, M → 0 where Al takes every modifier: both kept positive
@inline function carbonate_sites(n)
    R3  = n[OX.Al2O3] + n[OX.Cr2O3]
    Ca  = n[OX.CaO] + n[OX.Na2O]
    mod = Ca + n[OX.MgO] + n[OX.FeO]
    s   = sum(n)
    N, M = (n[OX.SiO2] + 2R3) / s, (mod - R3) / s
    lnG = log(_law(M, 4)) + 2log(_softplus(M, _law(M, 0.02))) - log(_softplus(2N - M, _law(M, 0.05)))
    return lnG, Ca / max(mod, floatmin(typeof(mod)))
end

# --- δ ln(1 + exp(v/δ)): v where positive, smoothly to 0
@inline _softplus(v, δ) = (z = v / δ; δ * (z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))))


# The law at a point
# ======================================================================================================

struct LiquidLaw{F<:Real}
    A::LiqVec{F}                                       # size of each species against a water molecule
    B::SMatrix{N_LIQ,N_LIQ,F,N_LIQ^2}                  # cost of each pair of neighbours [RT]
    q0::LiqVec{F}                                      # q_i at x = la = f = ln a_s = 0
    rK2::F                                             # √K2 of H2O + O = 2 OH
    on::LiqVec{Bool}                                   # species present
    lnf_H2::F                                          # ln fH2 [bar] at la = f = 0
end

# --- Cost of water in the dry melt [RT] and K2, from ln f° of pure water at min(P, Pmax) (P in GPa)
@inline function melt_water_constants(P, T, lnf)
    F  = float_type(P, T)
    d  = to_type(F, MELT_WATER)
    q  = min(P, d.Pmax)
    iV = 1000d.V0 * d.K0 / (d.Kp - 1) * ((1 + d.Kp * q / d.K0)^(1 - 1 / d.Kp) - 1)          # ∫V dP [J/mol]
    RT = convert(F, R_GAS) * T
    return max(zero(F), (d.dH1 - T * d.dS1 + iV) / RT - lnf), exp(-(d.dH2 - T * d.dS2) / RT)
end

# --- Carbonate from f_CO2 [bar] and silicate at a_s = 1: ln K of its pure liquid, the same beside any silicate, and its cost in the
#     dry silicate `melt` [RT], what is left of ln K when dilute there
@inline function lnK_carbonate(Pbar, T, melt)
    F  = float_type(Pbar, T, melt[1])
    n  = oxide_moles(melt)
    w  = melt_compression(Pbar)
    lnG, XCa = carbonate_sites(n)

    lnK(law) = (d = to_type(F, law); -(d.ΔH - T * d.ΔS + d.ΔV * w + d.V2 * (Pbar - 1)) / (convert(F, R_GAS) * T))
    pure     = lnK(MELT_CARBONATE.pure)
    dilute   = lnK(MELT_CARBONATE.dilute) + convert(F, MELT_CARBONATE.cCa) * (XCa - convert(F, 0.4)) + lnG -
               log(silicate_oxygens(n) / sum(n))

    return pure, max(zero(F), pure - dilute)
end

"""
    LiquidLaw(P, T, melt, lnK, on; melt_H2 = H2_BASALT)

The liquids' law at `P` [GPa], `T` [K] for a silicate of composition `melt`: sizes, costs, constants. `lnK`: formation constants of
the molecules (`PointConstants`); `on`: the species present (slots of `LQ`).
"""
function LiquidLaw(P, T, melt::Composition, lnK, on; melt_H2::MeltH2Model = H2_BASALT)
    F    = float_type(P, T, melt[1], lnK[1])
    P    = max(convert(F, P), convert(F, 1 / GPA_TO_BAR))      # from 1 bar
    Pbar = P * convert(F, GPA_TO_BAR)
    RT   = convert(F, R_GAS) * T

    # Pure fluids: ln f° [bar] and volumes. Water at the highest P its law knows gives the cost of water
    pure = ntuple(i -> on[i] || i == SP.H2O ? pure_fluid(i, Pbar, T) : (lnφ = zero(F), V = one(F)), Val(N_SPECIES))
    lnf  = SVector{N_SPECIES,F}(map(r -> r.lnφ, pure)) .+ log(Pbar)
    Pw   = min(P, convert(F, MELT_WATER.Pmax)) * convert(F, GPA_TO_BAR)
    lnfw = Pw < Pbar ? log(Pw) + pure_fluid(SP.H2O, Pw, T).lnφ : lnf[SP.H2O]

    # Water and carbonate in the silicate
    L, K2       = melt_water_constants(P, T, lnfw)
    lnKc, costc = lnK_carbonate(Pbar, T, melt)

    # Sizes
    As   = convert(F, MELT_WATER.A)
    Ac   = As * convert(F, MELT_CARBONATE.size)
    A    = vcat(SVector{N_SPECIES,F}(map(r -> r.V, pure)) ./ pure[SP.H2O].V, SVector(Ac, As))

    # Costs beside silicate: of a molecule, what its solubility in a dry melt says (C2H6 per surface as CH4, O2 as CO)
    lnO  = log(silicate_oxygens(oxide_moles(melt)) / sum(oxide_moles(melt)))                 # laws per oxide → per oxygen
    h2   = melt_H2 == H2_ANDESITE ? MELT_H2.andesite : melt_H2 == H2_PERIDOTITE ? MELT_H2.peridotite : MELT_H2.basalt
    henry(d) = convert(F, d.lnK0) - convert(F, d.ΔV) * (Pbar - 1) / (10RT)
    cost(lnk, i) = max(zero(F), lnO - lnk - lnf[i])
    CO   = cost(convert(F, MELT_CO.ΔS / R_GAS) - convert(F, MELT_CO.ΔV) * melt_compression(Pbar) / RT, SP.CO)
    Bs   = SVector{N_LIQ,F}(cost(henry(MELT_CH4), SP.CH4) / A[SP.CH4], L, (CO + convert(F, MELT_CO.CO2)) / A[SP.CO2],
                            cost(henry(h2), SP.H2) / A[SP.H2], CO / A[SP.CO], CO / A[SP.CO],
                            cost(henry(MELT_CH4), SP.CH4) / A[SP.CH4], costc / Ac, 0)

    # Costs beside water
    Bw   = SVector{N_LIQ,F}(0, 0, cost_water_CO2(P, T) / (RT * (1 + A[SP.CO2])), cost_water_H2(P) / (RT * (1 + A[SP.H2])), 0, 0, 0, 0, 0)

    B    = SMatrix{N_LIQ,N_LIQ,F}(ntuple(Val(N_LIQ^2)) do k
        i, j = (k - 1) % N_LIQ + 1, (k - 1) ÷ N_LIQ + 1
        on[i] && on[j] || return zero(F)                       # an absent species touches nothing
        i == LQ.O ? Bs[j] : j == LQ.O ? Bs[i] : i == LQ.H2O ? Bw[j] : j == LQ.H2O ? Bw[i] : zero(F)
    end)

    # Constants: hydrogen enters as ln fH2 = la + lnf_H2 − ½ ln10 f
    lnfH = lnf[SP.H2O] - lnK[SP.H2O]
    q0   = vcat(SVector{N_SPECIES,F}(lnK) .- lnf .+ SVector{N_SPECIES,F}(NU_H2) .* lnfH,
                SVector(lnK[SP.CO2] + lnKc, zero(F)))

    return LiquidLaw{F}(A, B, q0, sqrt(K2), LiqVec{Bool}(on), lnfH)
end

# --- Species a point's liquids can hold: by its elements, the caller's selection, and above fluid_Pmax water and carbonate alone
@inline function liquid_species(s::Settings, hasC::Bool, hasH::Bool, deep::Bool)
    return LiqVec{Bool}(ntuple(Val(N_LIQ)) do i
        i == LQ.O && return true
        here = (hasC || iszero(LIQ_C[i])) && (hasH || iszero(LIQ_H[i]))
        i == LQ.CO3 ? here : here && s.species[i] && (!deep || i == LQ.H2O)
    end)
end

# --- What the surroundings offer each species, q_i (absent: LIQ_ABSENT); `on`: a liquid that holds only some of them
@inline function offers(w::LiquidLaw{F}, x, la, f, las, on = w.on) where {F}
    T  = promote_type(F, typeof(x), typeof(la), typeof(f), typeof(las))
    lo = convert(T, LIQ_ABSENT)
    q  = w.q0 .+ LiqVec{F}(LIQ_C) .* x .+ LiqVec{F}(LIQ_H) .* la .+ LiqVec{F}(LIQ_O) .* (convert(F, LN10) / 2 * f) .+ LiqVec{F}(LIQ_S) .* las
    return LiqVec{T}(ntuple(i -> on[i] ? max(convert(T, q[i]), lo) : lo, Val(N_LIQ)))
end
