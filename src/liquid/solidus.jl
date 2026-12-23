# The silicate activity a solid imposes on a liquid beside it, and the temperature at which a liquid coexists with the solid.
#   ln a_s = −[ΔS (Td − T) − ΔCp ((Td − T) − T ln(Td/T))] / (R T) ≤ 0       (pure solid = liquid, ΔG of fusion zero at Td)
#   Td: dry melting temperature of the parcel at its melt fraction [K] (the consumer's; the default solidus when none is given)
# Volatiles lower a_s, hence the melting temperature: dT = Td − T(a_s).
# ======================================================================================================
# ======================================================================================================

# --- Fusion of the silicate per mol O [J/K]: ΔS calorimetric (0.4 J/K/g, Kojitani & Akaogi 1997), ΔCp fitted to the silicate
#     of water-rich liquids beside their solids (Kessel et al. 2005, Dvir et al. 2011, Stalder et al. 2001, Newton & Manning 2002)
const MELT_SILICATE = (dS = 14.2, dCp = 12.3)

# --- Default dry solidus, published values only [GPa, K]
#     peridotite: Hirschmann 2000 to its crossing with Herzberg et al. 2000 (SOL_PX), that to 22.5 GPa, Fiquet et al. 2010 above
#     basalt:     Yasuda et al. 1994 (middle of each solidus bracket; its lowest segment below 3 GPa), Pradhan et al. 2015 above 20
const SOL_PX = 7.38
const SOL_FP = (22.5, 36.0, 61.0, 135.0)
const SOL_FT = (1086 - 5.7 * 22.5 + 390log(22.5) + 273.15, 2800.0, 3050.0, 4180.0)
const SOL_YP = (3.0, 5.0, 7.5, 10.0, 12.0, 14.0, 18.0, 20.0)
const SOL_YT = (1548.15, 1748.15, 1898.15, 2048.15, 2198.15, 2248.15, 2323.15, 2423.15)

# --- Piecewise linear through (X, Y), the end segments continued outside
@inline function _piecewise(x, X::NTuple{N}, Y::NTuple{N}) where {N}
    k = 1
    for i in 2:N-1
        x >= X[i] && (k = i)
    end
    return _law(x, Y[k]) + _law(x, Y[k+1] - Y[k]) * (x - _law(x, X[k])) / _law(x, X[k+1] - X[k])
end

"""
    solidus_peridotite(P), solidus_basalt(P), dry_solidus(P, basalt)

Default dry solidus [K] at `P` [GPa]. A solid with basalt in it (`basalt`) takes the lower of the two.
"""
@inline function solidus_peridotite(P)
    P <= SOL_PX && return _law(P, 1120.661 + T_ZERO_C) + _law(P, 132.899) * P - _law(P, 5.104) * P^2
    P <= SOL_FP[1] && return _law(P, 1086 + T_ZERO_C) - _law(P, 5.7) * P + 390 * log(P)
    return _piecewise(P, SOL_FP, SOL_FT)
end
@inline _pradhan(P) = 1532 * (1 + P / _law(P, 5.8))^_law(P, 1 / 3.34)
@inline solidus_basalt(P) =
    P <= SOL_YP[end] ? _piecewise(P, SOL_YP, SOL_YT) : _law(P, SOL_YT[end]) + _pradhan(P) - _pradhan(_law(P, SOL_YP[end]))
@inline dry_solidus(P, basalt::Bool) = basalt ? min(solidus_peridotite(P), solidus_basalt(P)) : solidus_peridotite(P)

# --- Basalt in the solid (its place on the harzburgite-basalt line above 1e-3): which default solidus
@inline function _has_basalt(c::Composition{F}) where {F}
    H, B = SVector{N_OXIDES,F}(HARZBURGITE), SVector{N_OXIDES,F}(BASALT)
    d = B - H
    return sum((c.w - H) .* d) > convert(F, 1e-3) * sum(abs2, d)
end

# --- The dry melting temperature a point is solved with [K]: its own, or the default dry solidus
@inline tdry(p::Point{F}) where {F} = isnan(p.Tdry) ? convert(F, dry_solidus(p.P, _has_basalt(p.solid))) : p.Tdry

"""
    ln_as_solid(T, Td)

ln a_s the solid of dry melting temperature `Td` imposes on a liquid beside it at `T` [K]; 0 at and above `Td`.
"""
@inline function ln_as_solid(T, Td)
    F = float_type(T, Td)
    T >= Td && return zero(F)
    d = to_type(F, MELT_SILICATE)
    return -(d.dS * (Td - T) - d.dCp * ((Td - T) - T * log(Td / T))) / (convert(F, R_GAS) * T)
end

"""
    coexistence_T(las, Td)

Temperature [K] at which a liquid of silicate activity exp(`las`) coexists with the solid of dry melting temperature `Td`:
the root of `ln_as_solid(T, Td) = las`, `Td` for `las ≥ 0`. Newton on the slope ΔH/(R T²), never below half the last T.
"""
@inline function coexistence_T(las, Td)
    F = float_type(las, Td)
    isfinite(las) || return convert(F, las < 0 ? 0 : NaN)                 # no silicate in the liquid: beside no solid above 0 K
    las >= 0 && return convert(F, Td)
    d, R = to_type(F, MELT_SILICATE), convert(F, R_GAS)
    T = Td / (1 - R * las / d.dS)                                         # the root without ΔCp
    for _ in 1:30
        s = (ln_as_solid(T, Td) - las) * R * T^2 / (Td * d.dS - d.dCp * (Td - T))
        T = max(T - s, T / 2)
        abs(s) <= tol_for(1e-9, typeof(primal(T))) * T && break
    end
    return T
end
