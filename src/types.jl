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
    lnphi_H2O::F                # ln φ of pure water (reference of the water activity)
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
end
SolidFeCurve{F,V}(w, f, metal, w_floor) where {F,V} = SolidFeCurve{F,V}(w, f, metal, w_floor, convert(F, NaN))
SolidFeCurve(w::V, f::V, metal::V, w_floor::F, qfm = NaN) where {F,V<:AbstractVector{F}} =
    SolidFeCurve{F,V}(w, f, metal, w_floor, convert(F, qfm))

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
@enum MeltVolumeModel::UInt8 DENG20_INTERP DENG20_FE12 DENG20_FE25

# --- Melt H2 solubility constants (Hirschmann et al. 2012)
@enum MeltH2Model::UInt8 H2_BASALT H2_ANDESITE H2_PERIDOTITE


# Input and output
# ======================================================================================================

# --- Point-wise input data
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
Base.@kwdef struct Settings{F<:AbstractFloat,X<:Tuple}
    species::NTuple{N_SPECIES,Bool} = DEFAULT_SPECIES   # active fluid species
    melt_dV::MeltVolumeModel = DENG20_INTERP        # melt oxybarometer volume term
    melt_H2::MeltH2Model     = H2_BASALT            # melt H2 solubility constants
    XCO2_max::F        = 0.5   # melt CO2 mole-fraction ceiling (clamped to [1e-6, 0.95])
    C_ramp::F          = 0.01  # solid-carbon ramp width below saturation [log10 aC]
    carbonate_width::F = 0.05  # graphite ⇄ carbonate switch width around EMOG(D) [log10 fO2]
    XH2_max::F         = 0.3   # melt H2 mole-fraction ceiling
    fluid_Pmax::F      = 50.0  # GPa; above it the fluid is ideal pure water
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
    extras::X      = ()        # outputs carried in Result.extras (select_outputs); none by default
end
Settings{F}(; extras::Tuple = (), kw...) where {F<:AbstractFloat} = Settings{F,typeof(extras)}(; extras, kw...)

# --- Type-based selection of the solver profile at compile time (CPU: full solver, GPU: lean solver)
#     Points needing the ideality escalations are DEFERRED to the CPU on a subsequent pass
abstract type Device end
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
#     OVER/UNDER_BUDGET: Oex beyond what all hosts hold at the upper/lower fO2 bound, state at that bound)
@enum Status::UInt8 NOT_SOLVED CONVERGED BRACKET_FAILED MAXITER_REACHED CLOSURE_FAILED DEFERRED OVER_BUDGET UNDER_BUDGET

# --- Solver output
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
