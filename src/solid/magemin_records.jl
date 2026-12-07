# Raw per-point MAGEMin records and the host settings of the curve stage.
# ======================================================================================================
# ======================================================================================================


# Settings
# ======================================================================================================

"""
    CurveSettings(; kwargs...)

Host-side settings of the solid curve stage (live MAGEMin and curve assembly). A table set stores the ones it was
generated with (`Emblem.settings(src)`); for `LiveSource` they are passed in. Groups (field comments give units and defaults):

- Fe scan: `nR`, `Rmin`, `Rmax`, `R0` (nodes in signed Fe³⁺/ΣFe, asinh-spaced), `Rsol` (Fe³⁺/ΣFe of the first water
  pass).
- Water activity nodes and databases: `la` (ln a_H₂O nodes), `um_db` (`:auto`, `:ume`, `:mbe`), `pmbe`, the
  hand-over pressures `Phand` (ume → sb24) and `Pmbe` (mbe → sb24), `alpv`.
- DHMS: `dhms`, `dhms_breaks`, `dhms_ramp`, `PDmax`, `PHmax`, `TDmax`.
- Hydrous phases of the buffered runs: `hydrous`, `Thyd_max`, `Thyd_ramp`.
- R-consistency: `R_consistent` (false: one pass at `Rsol`), `R_tol`, `R_maxpass`, `R_skip`.
- The composition line: `scenario`, `em0`, `em1` (end-members at x = 0 and 1), `h2o_excess`.
"""
Base.@kwdef struct CurveSettings
    # Redox: Fe scan
    nR::Int                      = 115                      # scan nodes (plus Rsol)
    Rmin::Float64                = -1.96                    # lowest signed Fe³⁺/ΣFe (−2: all Fe⁰)
    Rmax::Float64                = 0.44                     # highest Fe³⁺/ΣFe; logistic continuation above
                                                            # (bdg + Fe metal persists to ~0.44 at 26 GPa)
    R0::Float64                  = 2e-3                     # asinh scale of the node spacing
    Rsol::Float64                = 0.01                     # Fe³⁺/ΣFe of the first water pass (TOex reference)
    # Water: activity nodes and databases
    la::Vector{Float64}          = [log(10.0^(-0.2k)) for k in 15:-1:0]   # ln a_H2O nodes, ascending, last 0
    um_db::Symbol                = :auto                    # upper-mantle database: :auto, :ume or :mbe
    pmbe::Float64                = 0.65                     # basalt fraction from which :auto picks mbe
    Phand::NTuple{2,Float64}     = (5.0, 6.0)               # ume → sb24 hand-over [GPa]
    Pmbe::NTuple{2,Float64}      = (9.5, 10.0)              # mbe → sb24 hand-over [GPa]
    alpv::Bool                   = true                     # bridgmanite water from its Al2O3 (else 30 ppm)
    # Water: DHMS
    dhms::Bool                   = true                     # DHMS term on the sb24 records
    dhms_breaks::Bool            = true                     # nodes at the exact DHMS pair changes
    dhms_ramp::Float64           = 0.01                     # half-width of a pair-change ramp [ln a]
    PDmax::Float64               = 50.0                     # no phase D above [GPa]
    PHmax::Float64               = 60.0                     # no DHMS above [GPa]
    TDmax::Float64               = 1873.0                   # no DHMS above [K]
    # Water: hydrous phases of the buffered runs (formed without melt, MAGEMin keeps them far above their breakdown)
    hydrous::Bool                = true                     # false: hydrous phases removed from the buffered runs
                                                            #  (anhydrous assemblage); the DHMS term is `dhms`
    Thyd_max::Float64            = 1473.0                   # no hydrous-phase water above [K] (centre of the ramp)
    Thyd_ramp::Float64           = 50.0                     # half-width of the ramp [K] (0: step)
    # Coupling: water capacity at the solution's Fe³⁺/ΣFe
    R_consistent::Bool           = true                     # false: one pass at Rsol (TOex)
    R_tol::Float64               = 1e-3                     # stop when |ΔR*| is below
    R_maxpass::Int               = 4                        # most solve passes
    R_skip::Float64              = 0.05                     # no re-solve if the solid water capacity at the
                                                            # solution's a_H2O changes by less than this value
                                                            # (below this, assumes MAGEMin output un-changed with oxidation)
    # Compositions: the table line, basalt fraction x from em0 (x = 0) to em1 (x = 1); mass fractions, OX order, dry
    scenario::Symbol             = :earth                   # name of the line (table sets: tag prefix unless :earth)
    em0::NTuple{N_OXIDES,Float64}    = Tuple(HARZBURGITE)   # x = 0 end-member (Earth: harzburgite)
    em1::NTuple{N_OXIDES,Float64}    = Tuple(BASALT)        # x = 1 end-member (Earth: basalt)
    h2o_excess::NTuple{2,Float64}    = H2O_EXCESS           # water excess of the ume/mbe runs at x = 0, 1 [wt% units]
end

# --- End-members of the table line as vectors
@inline line_endmembers(cs::CurveSettings) =
    (SVector{N_OXIDES,Float64}(cs.em0), SVector{N_OXIDES,Float64}(cs.em1))

# --- Water excess of the buffered runs at basalt fraction x
@inline um_h2o_excess(cs::CurveSettings, x) = cs.h2o_excess[1] + (cs.h2o_excess[2] - cs.h2o_excess[1]) * x


# Records
# ======================================================================================================

# --- Exotic slices per table set (crust, KREEP, TTG, ...): at most this many, the fractions as a fixed-size tuple
const MAX_EXOTIC = 4
const NOEXO = ntuple(_ -> 0.0, MAX_EXOTIC)

"""
    NAMRecord{F}

One MAGEMin assemblage reduced to what the water laws need, per gram of solid (fluids excluded). `F`: Float64 from
MAGEMin and the tables; ForwardDiff duals where interpolated at a dual (P, T, composition, Fe³⁺/ΣFe).
"""
struct NAMRecord{F<:Real}
    # Water: NAM law weights
    W::SVector{N_NAM,F}             # slot weights (NAM_SLOTS) [g g⁻¹]; opx/cpx split in two terms, pv/ppv = mass
    Wmsh::SVector{N_NAM,F}          # same, MSH-type phases only (replaced by the DHMS term) [g g⁻¹]
    pv_al::F                        # Al2O3 of bridgmanite, mass-weighted [wt%]
    ppv_al::F                       # Al2O3 of post-perovskite, mass-weighted [wt%]
    ppv_xal::F                      # Al2O3 mole fraction of post-perovskite, mass-weighted [-]
    # Water: hydrous phases
    hyd::F                          # water held by hydrous phases (buffered runs only) [wt%]
    # Water: MSH subsystem
    nM::F                           # (Mg+Fe)O of the MSH-type phases [mol g⁻¹]
    nS::F                           # SiO2 of the MSH-type phases [mol g⁻¹]
    mMS::F                          # mass of the MSH-type phases [g g⁻¹]
end
function NAMRecord(W::SVector{N_NAM}, Wmsh::SVector{N_NAM}, pv_al, ppv_al, ppv_xal, hyd, nM, nS, mMS)
    F = promote_type(eltype(W), eltype(Wmsh), typeof(pv_al), typeof(ppv_al), typeof(ppv_xal), typeof(hyd),
                     typeof(nM), typeof(nS), typeof(mMS))
    return NAMRecord{F}(W, Wmsh, pv_al, ppv_al, ppv_xal, hyd, nM, nS, mMS)
end
NAMRecord{F}(r::NAMRecord) where {F} = NAMRecord{F}(r.W, r.Wmsh, r.pv_al, r.ppv_al, r.ppv_xal, r.hyd, r.nM, r.nS, r.mMS)
Base.convert(::Type{NAMRecord{F}}, r::NAMRecord{G}) where {F,G} = F === G ? r : NAMRecord{F}(r)

# --- Convex mix of two assemblages (interpolation between scan nodes in R)
function _mix(a::NAMRecord, b::NAMRecord, t)
    m(x, y) = (1 - t) * x + t * y
    mean(x, wx, y, wy) = (d = (1 - t) * wx + t * wy; d > 0 ? ((1 - t) * wx * x + t * wy * y) / d : zero(d * x))
    pv, ppv = NAM_SLOT.pv, NAM_SLOT.ppv
    return NAMRecord(m.(a.W, b.W), m.(a.Wmsh, b.Wmsh), mean(a.pv_al, a.W[pv], b.pv_al, b.W[pv]),
                     mean(a.ppv_al, a.W[ppv], b.ppv_al, b.W[ppv]), mean(a.ppv_xal, a.W[ppv], b.ppv_xal, b.W[ppv]),
                     m(a.hyd, b.hyd), m(a.nM, b.nM), m(a.nS, b.nS), m(a.mMS, b.mMS))
end

"""
    FeScan{F}

The sb24 oxybarometer scan at one (P, T, solid); failed nodes already dropped. The nodes `R` are the scan's axis
(Float64); the values are of the record's number type `F`.
"""
struct FeScan{F<:Real}
    # Redox: scan nodes
    R::Vector{Float64}              # signed Fe³⁺/ΣFe, ascending [-]
    w::Vector{F}                    # excess O load over the FeO reference [g O g⁻¹ solid]
    f::Vector{F}                    # log10 fO2 as returned (may be non-monotone)
    metal::Vector{F}                # native Fe mass fraction [g g⁻¹ solid]
    # Redox: references
    w_floor::F                      # load with all Fe as metal (≤ 0) [g O g⁻¹ solid]
    qfm::F                          # log10 fO2 of QFM at (P, T) (NaN if unavailable)
    emog::F                         # log10 fO2 of the solid's carbonate-graphite buffer (NaN: the P-T EMOG)
end
FeScan(R, w::Vector{F}, f::Vector{F}, metal::Vector{F}, w_floor, qfm, emog = NaN) where {F} =
    FeScan{F}(R, w, f, metal, w_floor, qfm, emog)

"""
    SolidRecord{F}

Everything MAGEMin gives for one point: the Fe scan, the dry sb24 records along it, and the buffered
upper-mantle records along the activity nodes. `F`: the number type of the values (as `NAMRecord`).
"""
struct SolidRecord{F<:Real}
    # Point
    P::F                            # pressure [GPa]
    T::F                            # temperature [K]
    # Redox
    scan::FeScan{F}                 # sb24 Fe scan
    # Water: sb24 (dry)
    deepR::Vector{Float64}          # Fe³⁺/ΣFe of the deep records
    deep::Vector{NAMRecord{F}}      # one per deepR node
    # Water: upper mantle (aH2O-buffered)
    db::Symbol                      # upper-mantle database (:ume or :mbe)
    p::F                            # basalt fraction of the solid [-]
    la::Vector{Float64}             # ln a_H2O of the buffered runs (empty if not needed)
    um::Vector{NAMRecord{F}}        # one per activity node (aligned with la)
    um_R::F                         # Fe³⁺/ΣFe of the buffered runs [-]
    # Exotic slices (table sets with slices): the solid's fractions in them, and the hand-over weight of the mixture
    y::NTuple{MAX_EXOTIC,F}         # fraction of the solid in each slice of the set (set order; 0: none) [-]
    wd::F                           # sb24 weight of the mixture at P (NaN: from db alone, as without slices) [-]
end
SolidRecord(P, T, scan::FeScan{F}, deepR, deep, db, p, la, um, um_R, y = NOEXO, wd = NaN) where {F} =
    SolidRecord{F}(P, T, scan, deepR, deep, db, p, la, um, um_R, y, wd)

# --- A record with other buffered records (Fe³⁺/ΣFe R), its position kept
_with_um(rec::SolidRecord{F}, um, R) where {F} =
    SolidRecord{F}(rec.P, rec.T, rec.scan, rec.deepR, rec.deep, rec.db, rec.p, rec.la, um, R, rec.y, rec.wd)

# --- Whether the record holds exotic material
@inline has_exotic(rec::SolidRecord) = !isnan(rec.wd)
