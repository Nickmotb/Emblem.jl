# Pure-species references of the C-O-H fluid: ZD09 mixing on Pitzer & Sterner (1994) pure H2O and CO2
#
#   ln φ_i(x; P, T) = ln φ_i,ZD09(x; P, T) + Δ_i(P, T),     Δ_i = ln φ°_i,PS94 − ln φ°_i,ZD09   (pure i)
#   V(x; P, T)      = V_ZD09(x; P, T) + Σ_i x_i ΔV_i(P, T),  ΔV_i = V°_i,PS94 − V°_i,ZD09 (= RT ∂Δ_i/∂P)
#
# The bracket ln φ_i,ZD09(x) − ln φ°_i,ZD09 is ZD09's activity coefficient (mixing), kept; Δ replaces ZD09's pure H2O
# and CO2 by PS94 (= IAPWS-95 / Span-Wagner within ~1-2 % where those hold; ZD09's CO2 is too high from 2 GPa).
# Δ and ΔV depend on (P, T) only: computed once per point (PointConstants; on the host for GPU batches). Above
# PURE_PCAP, PS94's calibrated range, Δ is held at its value there (ΔV = 0: ZD09 volumes beyond).
# CH4, H2 (refit constants), CO, O2, C2H6: ZD09.
# ======================================================================================================
# ======================================================================================================

const PURE_PCAP = 1.0e5                                    # bar (10 GPa)

# --- (Δ_i, ΔV_i) of one species at (P, T): (0, 0) where either EoS has no root; and ZD09's pure ln φ_i there
@inline function _pure_ref(i, C, Pbar, T)
    F = float_type(Pbar, T)
    x = SVector{N_SPECIES,F}(ntuple(j -> j == i ? one(F) : zero(F), Val(N_SPECIES)))
    z = zd09(x, Pbar, T)
    r = ps94(C, Pbar, T)
    ok = isfinite(z.lnφ[i]) && isfinite(r.lnφ) && isfinite(z.V) && isfinite(r.V)
    return ok ? (r.lnφ - z.lnφ[i], r.V - z.V, z.lnφ[i]) : (zero(F), zero(F), z.lnφ[i])
end

"""
    pure_shift(Pbar, T) -> (dlnφ, dV)

Per species, the terms added to ZD09 at `Pbar` [bar], `T` [K]: `dlnφ` on ln φ_i of every composition and `dV`
[cm³ mol⁻¹] on the molar volume (× x_i): PS94 pure H2O and CO2, 0 for the other species. Above `PURE_PCAP` `dlnφ`
is held at its value there and `dV` is 0.
"""
pure_shift(Pbar, T) = (s = _pure_shift(Pbar, T); (dlnφ = s.dlnφ, dV = s.dV))

# --- pure_shift, plus ZD09's pure-water ln φ at the P it used (above PURE_PCAP: the held P, not Pbar)
function _pure_shift(Pbar, T)
    F  = float_type(Pbar, T)
    above = primal(Pbar) > PURE_PCAP
    Pc = above ? convert(F, PURE_PCAP) : convert(F, Pbar)
    w  = _pure_ref(SP.H2O, PS94_H2O, Pc, T)
    c  = _pure_ref(SP.CO2, PS94_CO2, Pc, T)
    pick(k) = SVector{N_SPECIES,F}(ntuple(i -> i == SP.H2O ? w[k] : i == SP.CO2 ? c[k] : zero(F), Val(N_SPECIES)))
    return (dlnφ = pick(1), dV = above ? zero(SVector{N_SPECIES,F}) : pick(2), lnφ_H2O_zd09 = w[3], held = above)
end
