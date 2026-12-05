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
    return SVector(ntuple(i -> -(gibbs(T, SPECIES_G0[i]) - convert(F, NU_C[i]) * μC -
                                 convert(F, NU_H2[i]) * μH2 - convert(F, NU_O2[i]) * μO2) / RT,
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

# --- (P-T)-only terms of the melt-graphite buffer (Stagno & Frost 2010)
function logB_melt(Pbar, T)
    F = float_type(Pbar, T)
    return convert(F, -5.44) + 21380 / T - convert(F, 0.078) * (Pbar - 1) / T
end

# --- ln φ of pure water (ZD09; point_constants adds Δ_H2O, PS94); 0 (ideal) where the EoS has no root
function lnphi_H2O_pure(Pbar, T)
    F  = float_type(Pbar, T)
    x  = SVector{N_SPECIES,F}(ntuple(i -> i == SP.H2O ? one(F) : zero(F), N_SPECIES))
    lp = zd09(x, Pbar, T).lnφ[SP.H2O]
    return isfinite(lp) ? lp : zero(lp)
end

# --- Point constants constructor; the water activity's reference is the fluid's pure water (ZD09 + Δ_H2O). Up to
#     PURE_PCAP the pure-water ZD09 solve of the shift is at this (P, T): used for both (the same call)
function point_constants(Pbar, T)
    d  = _pure_shift(Pbar, T)
    lz = d.lnφ_H2O_zd09
    lp = d.held ? lnphi_H2O_pure(Pbar, T) : (isfinite(lz) ? lz : zero(lz))
    return PointConstants(lnK_formation(Pbar, T), logfO2_EMOG(Pbar, T), logB_melt(Pbar, T),
                          lp + d.dlnφ[SP.H2O], d.dlnφ, d.dV)
end
