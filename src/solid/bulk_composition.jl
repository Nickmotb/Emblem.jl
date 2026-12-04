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
    n   = SVector{N_OXIDES,Float64}(c.w) ./ _BULK_MASS
    n   = n ./ sum(n)
    nFe = n[OX.FeO]
    m   = setindex(n .* _BULK_MASS, nFe * MAGEMIN_MASS.Fe, OX.FeO)
    x(r) = (v = SVector{8,Float64}(m..., nFe * (1 + r / 2) * MAGEMIN_MASS.O); v ./ sum(v))
    for k in eachindex(w, R)
        -2 <= R[k] <= 1 || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $(R[k])"))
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
isotonic(y::AbstractVector) = isotonic!(Vector{Float64}(undef, length(y)), y, Float64[], Int[])

# --- Non-allocating called. v, w are the pool buffers
function isotonic!(out::Vector{Float64}, y::AbstractVector, v::Vector{Float64}, w::Vector{Int})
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
const HARZBURGITE = SVector(0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030)
const BASALT      = SVector(0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007)
const H2O_EXCESS  = (80.0, 800.0)                     # water excess of the ume/mbe runs [wt% units], harz and basalt

"""
    basalt_fraction(c::Composition, (H, B) = (HARZBURGITE, BASALT)) -> (p, residual)

Least-squares position `p` ∈ [0, 1] of `c` on the line from `H` (p = 0) to `B` (p = 1) and the norm of what is left
off it. Default: Earth's harzburgite-basalt line; a table set's line is `line_endmembers(cs)`.
"""
function basalt_fraction(c::Composition, (H, B) = (HARZBURGITE, BASALT))
    d = B - H
    p = clamp(sum((SVector{N_OXIDES,Float64}(c.w) - H) .* d) / sum(abs2, d), 0.0, 1.0)
    return p, sqrt(sum(abs2, SVector{N_OXIDES,Float64}(c.w) - (H + p * d)))
end
