# Bulk compositions handed to MAGEMin, the Fe³⁺/ΣFe axis of the oxybarometer scan, its isotonic repair, and the
# harzburgite-basalt projection that picks the upper-mantle database.
# ======================================================================================================
# ======================================================================================================


# Bulk writers
# ======================================================================================================

# --- Reference molar masses of the MAGEMin bulks [g mol⁻¹] (the TOex/StagPP values, kept for identical bulks)
const MAGEMIN_MASS = (SiO2 = 60.08, MgO = 40.30, FeO = 71.85, CaO = 56.08, Al2O3 = 101.96, Na2O = 61.98,
                      Cr2O3 = 151.99, Fe = 55.85, O = 16.0, H2O = 18.015)
const _BULK_MASS = SVector{N_OXIDES,Float64}(ntuple(i -> getfield(MAGEMIN_MASS, keys(OX)[i]), N_OXIDES))

# --- Oxide labels: sb24 in the Fe + O basis, ume/mbe in the FeO + O basis with water
const SB24_OXIDES = ("SiO2", "MgO", "Fe", "CaO", "Al2O3", "Na2O", "Cr2O3", "O")
const UM_OXIDES   = ("SiO2", "MgO", "FeO", "CaO", "Al2O3", "Na2O", "Cr2O3", "O", "H2O")

"""
    sb24_bulk(c::Composition, R) -> SVector{8}

Mass fractions (`SB24_OXIDES`) of the solid `c` with its iron at signed Fe³⁺/ΣFe `R` ∈ [-2, 1], Fe + O basis:
Fe = nFe, O = nFe (1 + R/2); R < 0 is metal (−2: all Fe⁰).
"""
function sb24_bulk(c::Composition, R)
    -2 <= R <= 1 || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $R"))
    n   = SVector{N_OXIDES,Float64}(c.w) ./ _BULK_MASS
    n   = n ./ sum(n)
    nFe = n[OX.FeO]
    m   = setindex(n .* _BULK_MASS, nFe * MAGEMIN_MASS.Fe, OX.FeO)
    x   = SVector{8,Float64}(m..., nFe * (1 + R / 2) * MAGEMIN_MASS.O)
    return x ./ sum(x)
end

"""
    um_bulk(c::Composition, R, h2o) -> SVector{9}

Bulk (`UM_OXIDES`) for the aH2O-buffered ume/mbe runs: wt% of the solid at Fe³⁺/ΣFe `R` ∈ [0, 1] in the FeO + O
basis (O = R/2 nFe), plus the water excess `h2o` in the same units.
"""
function um_bulk(c::Composition, R, h2o)
    0 <= R <= 1 || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [0, 1] for the FeO + O basis, got $R"))
    n   = SVector{N_OXIDES,Float64}(c.w) ./ _BULK_MASS
    n   = n ./ sum(n)
    x   = SVector{8,Float64}((n .* _BULK_MASS)..., R / 2 * n[OX.FeO] * MAGEMIN_MASS.O)
    return SVector{9,Float64}((100 .* x ./ sum(x))..., h2o)
end

# --- Excess O of the Fe + O bulk over the FeO reference [g O / g solid]: the R/2 part of the O column
@inline excess_O(x::SVector{8}, R) = x[8] * (R / 2) / (1 + R / 2)

# --- Load with all Fe as metal [g O / g solid, ≤ 0]: the O an all-FeO solid holds, read off the R = −2 bulk
@inline metal_floor(c::Composition) = -sb24_bulk(c, -2.0)[OX.FeO] * MAGEMIN_MASS.O / MAGEMIN_MASS.Fe

# --- Loads at the nodes R into w, and the metal floor (returned): the composition normalised once, then the
#     operations of excess_O(sb24_bulk(c, R), R) and metal_floor(c) (bit-identical)
function sb24_loads!(w::AbstractVector, c::Composition, R::AbstractVector)
    eachindex(w, R)                                     # same length
    for r in R
        -2 <= r <= 1 || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $r"))
    end
    return _sb24_loads!(w, c, R)
end

# --- Same, the nodes unchecked (kernel code: no throw)
@inline function _sb24_loads!(w::AbstractVector, c::Composition{T}, R::AbstractVector) where {T}
    F   = promote_type(Float64, T)                      # Float64, or a dual composition's type
    n   = SVector{N_OXIDES,F}(c.w) ./ _BULK_MASS
    n   = n ./ sum(n)
    nFe = n[OX.FeO]
    m   = setindex(n .* _BULK_MASS, nFe * MAGEMIN_MASS.Fe, OX.FeO)
    x(r) = (v = SVector{8,F}(m..., nFe * (1 + r / 2) * MAGEMIN_MASS.O); v ./ sum(v))
    @inbounds for k in eachindex(R)
        w[k] = excess_O(x(R[k]), R[k])
    end
    return -x(-2.0)[OX.FeO] * MAGEMIN_MASS.O / MAGEMIN_MASS.Fe
end


# Fe³⁺/ΣFe axis
# ======================================================================================================

"""
    rasinh_space(lo, hi, n; R0 = 2e-3)

`n` values of R from `lo` to `hi`, uniform in asinh(R/R0): dense around R = 0, sparse towards the ends.
"""
function rasinh_space(lo, hi, n; R0 = 2e-3)
    (lo < hi && R0 > 0 && lo >= -2) || throw(ArgumentError("rasinh_space: bad arguments ($lo, $hi, $R0)"))
    return [R0 * sinh(u) for u in range(asinh(lo / R0), asinh(hi / R0), length = n)]
end

# --- Least-squares non-decreasing fit (pool adjacent violators), plus a 1e-6 span ramp so ties are strictly ordered
isotonic(y::AbstractVector) = (F = promote_type(Float64, eltype(y)); isotonic!(Vector{F}(undef, length(y)), y, F[], Int[]))

# --- Non-allocating called. v, w are the pool buffers
function isotonic!(out::AbstractVector, y::AbstractVector, v::AbstractVector, w::Vector{Int})
    empty!(v); empty!(w)
    for yi in y
        push!(v, yi); push!(w, 1)
        while length(v) > 1 && v[end-1] > v[end]
            nw = w[end-1] + w[end]
            nv = (w[end-1] * v[end-1] + w[end] * v[end]) / nw
            pop!(v); pop!(w); v[end] = nv; w[end] = nw
        end
    end
    resize!(out, length(y)); k = 1
    for (vi, wi) in zip(v, w), _ in 1:wi
        out[k] = vi; k += 1
    end
    n = length(out)
    if n > 1
        span = max(out[end] - out[1], 1.0)
        for i in 1:n
            out[i] += 1e-6span * (i - 1) / (n - 1)
        end
    end
    return out
end


# Upper-mantle database
# ======================================================================================================

# --- Harzburgite and basalt end-members (Stixrude & Lithgow-Bertelloni 2024; mass fractions without water)
"""
    HARZBURGITE
    BASALT

Earth's em0 and em1 end-members (Stixrude & Lithgow-Bertelloni 2024): oxide mass fractions without water, in the
`Composition` order. `table_solid(x)` is `HARZBURGITE + x·(BASALT − HARZBURGITE)`; a table set with other end-members
(`CurveSettings`) has its own line.
"""
const HARZBURGITE = SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030)
"""
    BASALT

Earth's em1 end-member; see `HARZBURGITE`.
"""
const BASALT     = SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007)
const H2O_EXCESS  = (80.0, 800.0)                     # water excess of the ume/mbe runs [wt% units], harz and basalt

# --- Exotic slice presets (generate_tables(exotic = (:crust, :fan)), add_slices(tag, :crust)): wt% in the OX order
#     (SiO2, MgO, FeO, CaO, Al2O3, Na2O, Cr2O3; normalised on use), FeO total; TiO2, K2O, MnO and P2O5 dropped.
#     Database :mbe (metabasite: mafic to intermediate rocks; ume is calibrated on ultramafic bulks).
#     crust: bulk continental crust, Rudnick & Gao (2014, Treatise on Geochemistry 2nd ed., 4.1), Cr 135 ppm as Cr2O3
#     fan:   lunar ferroan anorthosite, "mafic FA" average of Warren (1990, Am. Mineral. 75, 46-58, Table 4)
#     kreep: high-K KREEP, Warren (1989, LPI Tech. Rpt. 89-03, 149-153, Table 1 "This work"; elements in mg/g as oxides:
#            Si 235, Mg 50, Fe 80, Ca 70, Al 80, Na 7, Cr 1.2)
#     ttg:   Archaean TTG, "All sodic (TTG s.l.)" average (N = 1439) of Moyen & Martin (2012, Lithos 148, 312-336,
#            Table 2), Cr 40.36 ppm as Cr2O3
"""
    EXOTIC_PRESETS

Named compositions for exotic slices, `generate_tables(…; exotic = (:crust, :fan))` and `add_slices(tag, :crust)`:
`crust` (bulk continental crust, Rudnick & Gao 2014), `fan` (lunar ferroan anorthosite, Warren 1990), `kreep`
(high-K KREEP, Warren 1989), `ttg` (Archaean TTG, Moyen & Martin 2012). Each entry is `(comp, db)`: oxide wt% in the
`Composition` order (FeO total, normalised on use) and the upper-mantle database of its buffered runs (`:mbe`).
"""
const EXOTIC_PRESETS = (crust = (comp = (60.6, 4.66, 6.71, 6.41, 15.9, 3.07, 0.0197),        db = :mbe),
                        fan   = (comp = (43.7, 4.15, 4.48, 17.4, 30.2, 0.27, 0.075),         db = :mbe),
                        kreep = (comp = (50.27, 8.291, 10.29, 9.794, 15.12, 0.944, 0.175),   db = :mbe),
                        ttg   = (comp = (69.15, 1.16, 2.73, 3.14, 15.53, 4.84, 0.0059),      db = :mbe))

"""
    basalt_fraction(c::Composition, (H, B) = (HARZBURGITE, BASALT)) -> (p, residual)

Least-squares position `p` ∈ [0, 1] of `c` on the line from `H` (p = 0) to `B` (p = 1) and the norm of what is left
off it. Default: Earth's harzburgite-basalt line; a table set's line is `line_endmembers(cs)`. A degenerate line
(`H == B`: an exotic slice's one composition) gives `p = 0`.
"""
basalt_fraction(c::Composition{T}, HB = (HARZBURGITE, BASALT)) where {T} =
    basalt_fraction(SVector{N_OXIDES,promote_type(Float64, T)}(c.w), HB)

# --- Same for a normalised mass vector w
function basalt_fraction(w::SVector{N_OXIDES,<:Real}, (H, B) = (HARZBURGITE, BASALT))
    d = B - H
    dd = sum(abs2, d)
    dd > 0 || return zero(eltype(w)), sqrt(sum(abs2, w - H))
    p = clamp(sum((w - H) .* d) / dd, 0.0, 1.0)
    return p, sqrt(sum(abs2, w - (H + p * d)))
end
