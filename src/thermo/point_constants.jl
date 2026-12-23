# Thermodynamic wrapper of gibbs_hp98.jl into EMBLEM solvers.
# ======================================================================================================
# ======================================================================================================

# --- Formation constants for the fluid species constructed through the reaction matrix NU.
function lnK_formation(Pbar, T)
    F   = float_type(Pbar, T)
    μC  = mu_carbon(Pbar, T)
    μH2 = gibbs(T, H2_DATA)
    μO2 = gibbs(T, O2_DATA)
    RT  = convert(F, R_GAS) * T
    νC, νH, νO = SVector{N_SPECIES,F}(NU_C), SVector{N_SPECIES,F}(NU_H2), SVector{N_SPECIES,F}(NU_O2)   # in F
    return SVector(ntuple(i -> -(gibbs(T, SPECIES_G0[i]) - νC[i] * μC - νH[i] * μH2 - νO[i] * μO2) / RT,
                          N_SPECIES))
end

# --- log10 fO2 of EMOG(D): 2 MgCO3 + Mg2Si2O6 = 2 Mg2SiO4 + 2 C + 2 O2, unit activities.
#                               |         |           |        |
#                          Enstatite  Magnesite  Forsterite  Graphite/Diamond
function logfO2_EMOG(Pbar, T)
    F  = float_type(Pbar, T)
    ΔG = 2gibbs_solid(Pbar, T, FO_DATA) + 2mu_carbon(Pbar, T) + 2gibbs(T, O2_DATA) -
         2gibbs_solid(Pbar, T, MAG_DATA) - gibbs_solid(Pbar, T, EN_DATA)
    return -ΔG / (2convert(F, R_GAS) * T * convert(F, LN10))
end

# --- Constants of a point
point_constants(Pbar, T) = PointConstants(lnK_formation(Pbar, T), logfO2_EMOG(Pbar, T))
