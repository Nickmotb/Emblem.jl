# Structure and constructor definition for compositional inputs and solver output.
# Avoids the usage of symbolic names and dual number incompatibility to keep the kernel GPU-safe.
# ======================================================================================================
# ======================================================================================================


# Composition
# ======================================================================================================

# --- Oxide slot numbering
const OX       = (SiO2 = 1, MgO = 2, FeO = 3, CaO = 4, Al2O3 = 5, Na2O = 6, Cr2O3 = 7)
const N_OXIDES = length(OX)

# --- Normalization block
"""
    Composition(w::SVector{7})
    Composition(oxides, values)

Oxide mass fractions of a solid or a melt, in the order SiO₂, MgO, FeO (total iron), CaO, Al₂O₃, Na₂O, Cr₂O₃
(`Emblem.OX`), normalised to sum 1. `Composition([:SiO2, :MgO, …], values)` takes any subset of these oxides in any
order; missing ones are 0. Values must be finite, ≥ 0, with a positive sum. `c[Emblem.OX.FeO]` reads one oxide.
On the em0-em1 line of a table set, `table_solid(x)` builds it.
"""
struct Composition{F<:Real}
    w::SVector{N_OXIDES,F}
    function Composition{F}(w::SVector{N_OXIDES,<:Real}) where {F<:Real}
        s = sum(w)
        (all(x -> isfinite(x) && x >= 0, w) && s > 0) ||
            throw(ArgumentError("Composition: mass fractions must be finite, ≥ 0, with a positive sum, got $w"))
        return new{F}(SVector{N_OXIDES,F}(w ./ s))
    end
end

# --- Vector promotion (Int → Float64, Float32, Dual)
function Composition(w::SVector{N_OXIDES,E}) where {E<:Real}
    return Composition{typeof(zero(E) / one(E))}(w)
end

# --- Order slot map
function oxide_slots(oxides::AbstractVector)
    names = Symbol.(oxides)
    for s in names
        haskey(OX, s) || throw(ArgumentError("oxide_slots: unknown oxide $s, expected one of $(keys(OX))"))
    end
    allunique(names) || throw(ArgumentError("oxide_slots: repeated oxide in $names"))
    return ntuple(i -> something(findfirst(==(keys(OX)[i]), names), 0), N_OXIDES)
end

# --- Reordering function
function Composition(slots::NTuple{N_OXIDES,Int}, values::AbstractVector{E}) where {E<:Real}
    w = ntuple(i -> slots[i] == 0 ? zero(E) : values[slots[i]], N_OXIDES)
    return Composition(SVector(w))
end

# --- User oxides + values -> EMBLEM format (wrapper)
function Composition(oxides::AbstractVector, values::AbstractVector{<:Real})
    length(oxides) == length(values) ||
        throw(ArgumentError("Composition: $(length(oxides)) oxides but $(length(values)) values"))
    return Composition(oxide_slots(oxides), values)
end

# --- kernel-safe access ( c[OX.FeO] )
Base.getindex(c::Composition, i::Integer) = c.w[i]

# --- Molar masses [g/mol] and cations per formula of the oxides, OX order
const OX_MASS    = SVector(ntuple(i -> getfield(OXIDE_MASS, keys(OX)[i]), N_OXIDES))
const OX_CATIONS = SVector(1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)

# --- Oxide moles per gram of phase, OX order
@inline oxide_moles(c::Composition{F}) where {F} = c.w ./ SVector{N_OXIDES,F}(OX_MASS)

# --- Fe moles per gram of phase
@inline iron_moles(c::Composition{F}) where {F} = c[OX.FeO] / convert(F, OX_MASS[OX.FeO])

# --- Oxide mole fractions (volatile-free), OX order
@inline function oxide_fractions(c::Composition)
    n = oxide_moles(c)
    return n ./ sum(n)
end

# --- Molar Fe/(Fe+Mg)
@inline function FeMg(c::Composition)
    n = oxide_moles(c)
    return n[OX.FeO] / (n[OX.FeO] + n[OX.MgO])
end


# Fluid
# ======================================================================================================

# --- Fluid species slot numbering (same order as SPECIES_MASS and the ZD09 parameters)
const SP        = (CH4 = 1, H2O = 2, CO2 = 3, H2 = 4, CO = 5, O2 = 6, C2H6 = 7)
const N_SPECIES = length(SP)

# --- Fluid species masks, in SP order (false = species held at zero)
const ALL_SPECIES     = ntuple(_ -> true, N_SPECIES)
const DEFAULT_SPECIES = ntuple(i -> i != SP.O2, N_SPECIES)   # O2 off: X_O2 ≤ 1e-10 at mantle fO2 (O2-rich fluids untested)

# --- Stoichiometry, in SP order: ν_C C + ν_H2 H2 + ν_O2 O2 → species
#                     CH4  H2O  CO2  H2   CO   O2   C2H6
const NU_C  = SVector(1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0)
const NU_H2 = SVector(2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 3.0)
const NU_O2 = SVector(0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0)

# --- Pre-computable (P, T)-only constants for a given point
struct PointConstants{F<:Real}
    lnK::SVector{N_SPECIES,F}   # Pointwise formation constant lnK at given P-T per species
    logfO2_EMOG::F              # log10 fO2 of the EMOG(D) buffer
    logB_melt::F                # (P, T) part of log10 melt CO2 at graphite saturation (Stagno & Frost 2010 form; eq. 14)
    lnphi_H2O::F                # ln φ of pure water (reference of the water activity; PS94 to 10 GPa)
    dlnφ::SVector{N_SPECIES,F}  # pure-species references on ZD09's ln φ (pure_shift: PS94 H2O and CO2)
    dV::SVector{N_SPECIES,F}    # and on its molar volume [cm³ mol⁻¹], × x_i
end


# Solid
# ======================================================================================================

# --- Solid oxybarometer curve for a given point
struct SolidFeCurve{F<:Real,V<:AbstractVector{F}}
    w::V                    # excess O load [g O / g solid], signed and rising monotonically
    f::V                    # log10 fO2 at each load, monotone non-decreasing
    metal::V                # metal mass fraction of the solid at each load
    w_floor::F              # load with all Fe as metal (≤ 0)
    qfm::F                  # log10 fO2 of QFM at (P, T) from the same sb24 runs (NaN if unavailable)
    emog::F                 # log10 fO2 of the solid's carbonate-graphite buffer (NaN: the P-T EMOG of point_constants)
end
SolidFeCurve{F,V}(w, f, metal, w_floor) where {F,V} = SolidFeCurve{F,V}(w, f, metal, w_floor, convert(F, NaN), convert(F, NaN))
SolidFeCurve{F,V}(w, f, metal, w_floor, qfm) where {F,V} = SolidFeCurve{F,V}(w, f, metal, w_floor, qfm, convert(F, NaN))
SolidFeCurve(w::V, f::V, metal::V, w_floor::F, qfm = NaN, emog = NaN) where {F,V<:AbstractVector{F}} =
    SolidFeCurve{F,V}(w, f, metal, w_floor, convert(F, qfm), convert(F, emog))

# --- Structurally bound water capacity curve for a given point
struct SolidWaterCurve{F<:Real,V<:AbstractVector{F}}
    la::V                   # ln a_H2O at the nodes, ascending, last = 0 (a = 1)
    lC::V                   # ln capacity [wt% H2O] at the nodes
end

# --- Device arrays inside the curves (adapt(backend_array, curve) moves its vectors)
Adapt.@adapt_structure SolidFeCurve
Adapt.@adapt_structure SolidWaterCurve


# Melt
# ======================================================================================================

# --- Melt volume term of the Hirschmann (2022) oxybarometer
#     ZHANG24: Zhang et al. (2024) fit 1 on the Deng 12.5 % EoS (default); DENG20_*: Deng et al. (2020) as published
@enum MeltVolumeModel::UInt8 DENG20_INTERP DENG20_FE12 DENG20_FE25 ZHANG24

# --- Melt H2 solubility constants (Hirschmann et al. 2012)
@enum MeltH2Model::UInt8 H2_BASALT H2_ANDESITE H2_PERIDOTITE


# Input and output
# ======================================================================================================

# --- Point-wise input data
"""
    Point(; P, T, phi, Oex, C, H, solid::Composition, melt::Composition)

One parcel to solve: pressure `P` [GPa], temperature `T` [K], melt mass fraction `phi` ∈ [0, 1], and the budgets as
mass fractions of the point: excess oxygen `Oex` (signed; relative to FeO, elemental C and H₂O), carbon `C` ≥ 0 and
hydrogen `H` ≥ 0 (as H₂O-equivalent). `solid` and `melt` are the phases' compositions (the melt's matters only for
`phi > 0`). The number type is promoted from all inputs (Float64, Float32 or ForwardDiff duals); invalid values throw
an `ArgumentError`.
"""
struct Point{F<:Real}
    P::F                    # pressure [GPa]
    T::F                    # temperature [K]
    phi::F                  # melt mass fraction [-], 0..1
    Oex::F                  # excess-oxygen budget, mass fraction of the point [-], may be < 0
    C::F                    # carbon budget, mass fraction [-]
    H::F                    # hydrogen budget as H2O-equivalent mass fraction [-]
    solid::Composition{F}   # solid oxide composition
    melt::Composition{F}    # melt oxide composition
    function Point{F}(P, T, phi, Oex, C, H, solid::Composition, melt::Composition) where {F<:Real}
        all(isfinite, (P, T, phi, Oex, C, H)) ||
            throw(ArgumentError("Point: P, T, phi, Oex, C, H must be finite, got $((P, T, phi, Oex, C, H))"))
        P >= 0        || throw(ArgumentError("Point: P must be ≥ 0 GPa, got $P"))
        T > 0         || throw(ArgumentError("Point: T must be > 0 K, got $T"))
        0 <= phi <= 1 || throw(ArgumentError("Point: phi must be in [0, 1], got $phi"))
        C >= 0        || throw(ArgumentError("Point: C must be ≥ 0, got $C"))
        H >= 0        || throw(ArgumentError("Point: H must be ≥ 0, got $H"))
        return new{F}(P, T, phi, Oex, C, H, Composition{F}(solid.w), Composition{F}(melt.w))
    end
    # Unchecked (internal): fields of an already-checked point, one of them replaced (kernel code: no throw)
    Point{F}(::Val{:unchecked}, P::F, T::F, phi::F, Oex::F, C::F, H::F, solid::Composition{F},
             melt::Composition{F}) where {F<:Real} = new{F}(P, T, phi, Oex, C, H, solid, melt)
end

# --- The checks of the Point constructor without throwing: (true, point) or (false, a placeholder point). For callers
#     that must not throw per point (the C boundary); same rules as Point{F}(P, T, phi, Oex, C, H, solid, melt)
@inline function checked_point(P::F, T::F, phi::F, Oex::F, C::F, H::F, solid::Composition{F},
                               melt::Composition{F}) where {F<:Real}
    ok = isfinite(P) & isfinite(T) & isfinite(phi) & isfinite(Oex) & isfinite(C) & isfinite(H) &
         (P >= 0) & (T > 0) & (0 <= phi <= 1) & (C >= 0) & (H >= 0)
    z, o = zero(F), one(F)
    # renormalised as the constructor does
    return ok ? (true, Point{F}(Val(:unchecked), P, T, phi, Oex, C, H, Composition{F}(solid.w), Composition{F}(melt.w))) :
                (false, Point{F}(Val(:unchecked), o, o, z, z, z, z, solid, melt))
end

# --- Input type promotion (set → float → dual)
function Point(; P, T, phi, Oex, C, H, solid::Composition, melt::Composition)
    F = promote_type(typeof(P), typeof(T), typeof(phi), typeof(Oex), typeof(C), typeof(H),
                     eltype(solid.w), eltype(melt.w))
    return Point{F}(P, T, phi, Oex, C, H, solid, melt)
end

# --- Output field tag (an `Outputs` field name), carried by Settings.extras into Result.extras
struct Extra{S} end

# --- Solver default arguments
"""
    Settings(; kw...)
    Settings{F}(; kw...)

Options of the solve, all keywords with defaults; `Settings()` is the reference configuration. The ones a user
usually changes:

- `species`: active fluid species (mask in the order of `Emblem.SP`); `carbonate = false`: pure C-O-H, graphite at
  any fO2.
- `melt_dV` (`Emblem.MeltVolumeModel`) and `melt_H2` (`Emblem.MeltH2Model`): melt oxybarometer volume term and melt
  H₂ solubility constants.
- `XCO2_max`, `XH2_max`: melt CO₂ and H₂ mole-fraction ceilings.
- `fluid_Pmax` [GPa]: above it the fluid is ideal pure water.
- `T_floor` [K]: lowest temperature solved (colder points are solved at it).
- `extras`: outputs computed inside the solve and carried in `Result.extras` (see `select_outputs`).

The rest are solver tolerances, iteration limits and the outer bracket (`tol`, `closure_tol`, `maxiter`,
`outer_step`, `f_tol`, `logfO2_lo`, `logfO2_hi`, `inner_tol`, `phi_tol`, `inner_maxiter`, `phi_lag`, `tr_radius`).
`F` is the float type of the numeric fields (Float64 by default).
"""
Base.@kwdef struct Settings{F<:AbstractFloat,X<:Tuple}
    species::NTuple{N_SPECIES,Bool} = DEFAULT_SPECIES   # active fluid species
    melt_dV::MeltVolumeModel = ZHANG24              # melt oxybarometer volume term
    melt_H2::MeltH2Model     = H2_BASALT            # melt H2 solubility constants
    XCO2_max::F        = 0.5   # melt CO2 mole-fraction ceiling (clamped to [1e-6, 0.95])
    C_ramp::F          = 0.01  # solid-carbon ramp width below saturation [log10 aC]
    carbonate_width::F = 0.05  # graphite ⇄ carbonate switch width around EMOG(D) [log10 fO2]
    XH2_max::F         = 0.3   # melt H2 mole-fraction ceiling
    fluid_Pmax::F      = 25.0  # GPa; above it the fluid is ideal pure water (C-O-H fluid to the transition zone;
                               # ZD09/PS94 calibrated to ~10 GPa, held PS94 shift beyond)
    inner_tol::F       = 1e-12 # inner closure residual tolerance (log units)
    phi_tol::F         = 1e-8  # inner ln φ change tolerance
    inner_maxiter::Int = 50    # inner iterations (per loop)
    phi_lag::Int       = 10    # lagged φ refreshes before escalation (CPU) / acceleration (GPU)
    tr_radius::F       = 2.0   # initial trust radius of the inner Newton [log units]
    tol::F         = 1e-8      # relative O-residual tolerance
    tol_floor::F   = 1e-12     # absolute tolerance floor
    closure_tol::F = 1e-6      # C/H closure tolerance
    maxiter::Int   = 100       # outer fO2 iterations
    outer_step::F  = 10.0      # longest outer Newton step [log10 fO2]
    f_tol::F       = 1e-8      # outer stop once the predicted Newton step is below this [log10 fO2]
    logfO2_lo::F   = -120.0    # outer bracket, lower end
    logfO2_hi::F   = 40.0      # outer bracket, upper end
    T_floor::F     = 298.15    # K, lowest temperature solved
    carbonate::Bool = true     # silicate carbonate cap (EMOG/D); false: pure C-O-H, graphite at any fO2, no carbonate
    extras::X      = ()        # outputs carried in Result.extras (select_outputs); none by default
end
Settings{F}(; extras::Tuple = (), kw...) where {F<:AbstractFloat} = Settings{F,typeof(extras)}(; extras, kw...)


# Open-system constraints
# ======================================================================================================

"""
    Fix(; fO2 = nothing, aC = nothing, fH2 = nothing, n = nothing, open = nothing)

Intensive variables imposed on a solve; each opens its paired component, whose budget becomes an output
(fO2 ↔ Oex, a_C ↔ C, fH2 ↔ H). `Fix()` is the closed system.

- `fO2`: log10 fO2 (as `solve_at_fO2`).
- `aC`: carbon activity, or `:saturated` (a_C at its cap: graphite/diamond below EMOG(D), carbonate above; 1 at
  any fO2 with `Settings(carbonate = false)`). `p.C` stays the total carbon: what melt and fluid leave of it is the
  solid carbon at saturation (`C_UNDERSATURATED` if negative), carbon exchanged with the outside below it
  (`outputs(sol).C_exchange`). An activity above the cap is capped there (`aC_capped`).
- `fH2`: H2 fugacity [bar]; `p.H` − the hydrogen held is `H_exchange`. Not above `fluid_Pmax`.
- `n`: fluid amount [mol / g point], or `:none` (fluid suppressed, S > 1 allowed). A fixed amount asserts a fluid
  (S = 1) and needs `open`, the budget it releases: `:O` (fO2 then follows from S = 1), `:C` or `:H` (a_C / fH2
  follows). That budget's intensive must be free.

The fixed set is a type parameter (each combination compiles its own solver); the values are data.

With C or H open and the O budget closed, several states can satisfy all equations (e.g. at an imposed fH2: a
fluid-free state near the iron-only root and a fluid-bearing one at higher fO2); the solve returns the first found
from the iron-only start. Experiments are well posed with fO2 imposed too, or with the fluid amount and `open = :O`.
"""
struct Fix{F<:Real,M}
    logfO2::F               # log10 fO2
    lnaC::F                 # ln a_C (Inf: saturated)
    lnfH2::F                # ln fH2 [bar]
    lnn::F                  # ln fluid amount [mol / g point]
end

function Fix(; fO2 = nothing, aC = nothing, fH2 = nothing, n = nothing, open = nothing)
    aC isa Symbol && aC !== :saturated && throw(ArgumentError("Fix: aC must be an activity or :saturated, got :$aC"))
    n isa Symbol && n !== :none && throw(ArgumentError("Fix: n must be a fluid amount or :none, got :$n"))
    aC isa Real && !(isfinite(aC) && aC > 0) && throw(ArgumentError("Fix: aC must be finite and > 0, got $aC"))
    fH2 === nothing || (isfinite(fH2) && fH2 > 0) || throw(ArgumentError("Fix: fH2 must be finite and > 0 [bar], got $fH2"))
    fO2 === nothing || isfinite(fO2) || throw(ArgumentError("Fix: fO2 must be finite, got $fO2"))
    n isa Real && !(isfinite(n) && n > 0) && throw(ArgumentError("Fix: n must be finite and > 0, got $n (n = :none suppresses the fluid)"))
    op = open === nothing ? :none : Symbol(open)
    nf = n isa Real
    nf && op === :none && throw(ArgumentError("Fix: a fixed fluid amount asserts S = 1 and needs `open` (:O, :C or :H), " *
                                              "the budget it releases"))
    !nf && op !== :none && throw(ArgumentError("Fix: `open` goes with a fixed fluid amount n"))
    op in (:none, :O, :C, :H) || throw(ArgumentError("Fix: open must be :O, :C or :H, got :$op"))
    op === :O && fO2 !== nothing && throw(ArgumentError("Fix: open = :O needs a free fO2 (it follows from S = 1)"))
    op === :C && aC !== nothing && throw(ArgumentError("Fix: open = :C needs a free a_C (it follows from S = 1)"))
    op === :H && fH2 !== nothing && throw(ArgumentError("Fix: open = :H needs a free fH2 (it follows from S = 1)"))
    vals = Tuple(v for v in (fO2, aC, fH2, n) if v isa Real)
    F = isempty(vals) ? Float64 : float(promote_type(map(typeof, vals)...))
    M = (fO2 !== nothing, aC === nothing ? :free : aC === :saturated ? :sat : :value, fH2 !== nothing,
         n === nothing ? :free : n === :none ? :none : :fixed, op)
    z = zero(F)
    return Fix{F,M}(fO2 === nothing ? z : convert(F, fO2), aC isa Real ? log(convert(F, aC)) : convert(F, Inf),
                    fH2 === nothing ? z : log(convert(F, fH2)), nf ? log(convert(F, n)) : z)
end

# --- Modes (compile-time constants of the type); the same predicates answer for an InnerTrial
@inline fix_modes(::Fix{F,M}) where {F,M} = M
@inline fO2_fixed(fix::Fix)     = fix_modes(fix)[1]
@inline aC_fixed(fix::Fix)      = fix_modes(fix)[2] !== :free
@inline aC_saturated(fix::Fix)  = fix_modes(fix)[2] === :sat
@inline fH2_fixed(fix::Fix)     = fix_modes(fix)[3]
@inline n_fixed(fix::Fix)       = fix_modes(fix)[4] === :fixed
@inline fluid_off(fix::Fix)     = fix_modes(fix)[4] === :none
@inline opened_budget(fix::Fix) = fix_modes(fix)[5]
@inline is_closed(fix::Fix)     = fix_modes(fix) === (false, :free, false, :free, :none)

# --- Same modes, values in float type T (bulk/kernel conversion, Dual inputs)
@inline Base.convert(::Type{Fix{T,M}}, fix::Fix{F,M}) where {T,F,M} =
    Fix{T,M}(convert(T, fix.logfO2), convert(T, fix.lnaC), convert(T, fix.lnfH2), convert(T, fix.lnn))

# --- The fix with log10 fO2 f imposed on top (solve_at_fO2)
function _with_fO2(fix::Fix{F,M}, f) where {F,M}
    fO2_fixed(fix) && throw(ArgumentError("solve_at_fO2: the Fix already imposes fO2"))
    opened_budget(fix) === :O && throw(ArgumentError("solve_at_fO2: open = :O needs a free fO2"))
    T = float(promote_type(F, typeof(f)))
    return Fix{T,(true, M[2], M[3], M[4], M[5])}(convert(T, f), convert(T, fix.lnaC), convert(T, fix.lnfH2),
                                                 convert(T, fix.lnn))
end

function Base.show(io::IO, fix::Fix)
    is_closed(fix) && return print(io, "Fix()")
    parts = String[]
    v(l) = round(exp(Float64(primal(l))); sigdigits = 12)        # values are stored as logs
    fO2_fixed(fix) && push!(parts, "fO2 = $(round(Float64(primal(fix.logfO2)); sigdigits = 12))")
    aC_saturated(fix) && push!(parts, "aC = :saturated")
    aC_fixed(fix) && !aC_saturated(fix) && push!(parts, "aC = $(v(fix.lnaC))")
    fH2_fixed(fix) && push!(parts, "fH2 = $(v(fix.lnfH2))")
    fluid_off(fix) && push!(parts, "n = :none")
    n_fixed(fix) && push!(parts, "n = $(v(fix.lnn)), open = :$(opened_budget(fix))")
    print(io, "Fix(", join(parts, ", "), ")")
end

# --- Type-based selection of the solver profile at compile time (CPU: full solver, GPU: lean solver)
#     Points needing the ideality escalations are DEFERRED to the CPU on a subsequent pass
abstract type Device end

"""
    CPUDevice()

Full solver profile on the CPU, the default of every solve: the coupled (z, ln φ) escalation and the nested fallback
are compiled in, so no point is deferred. In `solve_points!` it selects the threaded CPU path.
"""
struct CPUDevice <: Device end

"""
    GPUDevice()
    GPUDevice(backend; devices = nothing, precision = Float32)

Lean solver profile. `GPUDevice()` is the profile tag (as inside kernels); with a KernelAbstractions `backend`
(e.g. `MetalBackend()`, `CUDABackend()`) it selects GPU bulk solves in `solve_points!`: on the device ids `devices`
(`nothing`: all of the backend's), with kernels in `precision` (Float64 only where the backend supports it).
"""
struct GPUDevice{B,T<:AbstractFloat,D} <: Device
    backend::B              # KernelAbstractions backend (nothing: profile tag only)
    devices::D              # device ids for multi-GPU (nothing: all of the backend's)
end
GPUDevice() = GPUDevice{Nothing,Float32,Nothing}(nothing, nothing)
GPUDevice(backend; devices = nothing, precision::Type{<:AbstractFloat} = Float32) =
    GPUDevice{typeof(backend),precision,typeof(devices)}(backend, devices)

# --- Kernel float type; the plain profile tag handed to kernels (one compiled lean tree for every backend)
@inline _precision(::GPUDevice{B,T}) where {B,T} = T
@inline _tag(::GPUDevice) = GPUDevice()

# --- Full profile: coupled (z, ln φ) escalation and nested fallback compiled in
@inline _full(::CPUDevice) = true
@inline _full(::GPUDevice) = false

# --- Solution status (DEFERRED: handed back by the GPU profile, re-solve on the CPU;
#     OVER/UNDER_BUDGET: Oex beyond what all hosts hold at the upper/lower fO2 bound, state at that bound;
#     C_UNDERSATURATED: a saturated a_C fixed (Fix) but melt and fluid hold more carbon than p.C;
#     INVALID_INPUT: rejected by checked_point, not solved (C boundary))
"""
    Status

Outcome of a solve, `Result.status` (a `UInt8` enum; the codes are stable).

| status | meaning |
|---|---|
| `NOT_SOLVED` | placeholder, no solve ran |
| `CONVERGED` | root found, C and H closed (and S = 1 with a fluid) |
| `BRACKET_FAILED` | the outer bracket could not be closed |
| `MAXITER_REACHED` | outer iteration limit (`Settings.maxiter`) |
| `CLOSURE_FAILED` | the inner C-H-fluid closure did not converge at the final fO2 |
| `DEFERRED` | handed back by the GPU profile; re-solved on the CPU by the bulk drivers |
| `OVER_BUDGET` | ``O_\\mathrm{ex}`` above what all hosts hold at `logfO2_hi`; state at that bound |
| `UNDER_BUDGET` | ``O_\\mathrm{ex}`` below what all hosts hold at `logfO2_lo`; state at that bound |
| `C_UNDERSATURATED` | `Fix(aC = :saturated)`, but melt and fluid hold more carbon than `p.C` |
| `INVALID_INPUT` | rejected before the solve (C boundary: non-finite or out-of-range inputs) |
"""
@enum Status::UInt8 NOT_SOLVED CONVERGED BRACKET_FAILED MAXITER_REACHED CLOSURE_FAILED DEFERRED OVER_BUDGET UNDER_BUDGET C_UNDERSATURATED INVALID_INPUT

# --- Solver output
"""
    Emblem.Result{F,E}

The lean result of a solve, filled on every device (isbits; `sol.result` of `solve_point`, the elements of
`solve_points`):

- `status::Status`, `iters` (outer iterations), `logfO2` (log10 fO2 at the root);
- excess oxygen by host [g O / g point], summing to `Oex`: `O_solid`, `O_melt`, `O_meltCO2`, `O_carbonate`,
  `O_fluid`, `O_meltH2` (signed);
- carbon by host [g C / g point], summing to `C`: `C_graphite`, `C_carbonate`, `C_melt`, `C_fluid`;
- hydrogen by host [g H₂O-eq. / g point], summing to `H`: `H_solid`, `H_melt`, `H_meltH2`, `H_fluid`;
- water ceilings at a_H₂O = 1: `Csat_solid` [wt% of the solid, at the solid's Fe³⁺/ΣFe at the root] and `Csat_melt`
  [wt% of the melt, H₂O + OH];
- `extras`: the outputs selected in `Settings.extras`, in that order.

`Result{F}(s)` is the NaN placeholder of a failed solve. The full state is `outputs(sol)`.
"""
struct Result{F<:Real,E<:Tuple}
    status::Status
    iters::Int32
    logfO2::F               # equilibrium log10 fO2
    O_solid::F              # solid iron (Fe³⁺ / Fe⁰)
    O_melt::F               # melt iron
    O_meltCO2::F            # CO2 dissolved in the melt
    O_carbonate::F          # solid carbonate
    O_fluid::F              # C-O-H fluid, signed
    O_meltH2::F             # H2 dissolved in the melt
    # Carbon by host [g C / g point], sums to the C budget
    C_graphite::F           # graphite / diamond
    C_carbonate::F          # solid carbonate
    C_melt::F               # CO2 dissolved in the melt
    C_fluid::F              # C-O-H fluid
    # Hydrogen by host [g H2O-equivalent / g point], sums to the H budget
    H_solid::F              # solid water
    H_melt::F               # melt water (H2O + OH)
    H_meltH2::F             # H2 dissolved in the melt
    H_fluid::F              # C-O-H fluid
    # Water ceilings at a_H2O = 1 (solid: assemblage at the solid's Fe³⁺/ΣFe at the root, from solve_point(s))
    Csat_solid::F           # solid water capacity [wt% H2O of the solid]
    Csat_melt::F            # melt water solubility, H2O + OH [wt% H2O of the melt]
    # Consumer-selected outputs (Settings.extras order; Bool/enum as numbers)
    extras::E
end

# --- Placeholder for a failed solve (NaN extras for the selection of `s`)
function Result{F}(s::Settings = Settings()) where {F<:Real}
    n = convert(F, NaN)
    return Result{F,NTuple{length(s.extras),F}}(NOT_SOLVED, Int32(0), n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n,
                                                ntuple(_ -> n, Val(length(s.extras))))
end
