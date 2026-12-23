# The pure C-O-H fluids at (P, T): what the liquids take from an equation of state. Mixing is the liquids' own (src/liquid).
#   H2O, CO2:  Pitzer & Sterner (1994) to PURE_PCAP; above it ZD09, its ln φ shifted by the difference of the two there
#   others:    ZD09 (H2 with refit constants)
# ======================================================================================================
# ======================================================================================================

const PURE_PCAP = 1.0e5                                        # bar (10 GPa): PS94's calibrated range

"""
    pure_fluid(i, Pbar, T) -> (lnφ, V)

ln of the fugacity coefficient [-] and molar volume [cm³/mol] of the pure species `i` (slot of `SP`) at `Pbar` [bar], `T` [K].
"""
@inline pure_fluid(i::Integer, Pbar, T) = i == SP.H2O ? _pure_ps94(i, PS94_H2O, Pbar, T) :
                                          i == SP.CO2 ? _pure_ps94(i, PS94_CO2, Pbar, T) : zd09(i, Pbar, T)

@inline function _pure_ps94(i, C, Pbar, T)
    F   = float_type(Pbar, T)
    cap = convert(F, PURE_PCAP)
    r   = ps94(C, min(convert(F, Pbar), cap), T)
    ok  = isfinite(r.lnφ) && isfinite(r.V)
    ok && primal(Pbar) <= PURE_PCAP && return (lnφ = r.lnφ, V = r.V)
    z   = zd09(i, Pbar, T)
    ok || return z
    d   = r.lnφ - zd09(i, cap, T).lnφ
    return (lnφ = isfinite(d) ? z.lnφ + d : z.lnφ, V = z.V)
end
