# Outputs of a solved point: buffers, iron redox, C-O-H shares, fluid and water state, regimes.
# One definition per field (`_out`), used by `outputs` (every field, CPU) and by Result.extras (the fields
# selected in Settings.extras, evaluated inside the solve on either device).
# ======================================================================================================
# ======================================================================================================

# --- Regimes of the converged state: iron/oxygen sinks, solid carbon
@enum RedoxRegime::UInt8 REDOX_UNSOLVED IRON_BUFFERED SOLID_SATURATED MELT_SATURATED OXIDANT_EXHAUSTED SOLID_METAL_SATURATED MELT_DEPLETED
@enum CarbonRegime::UInt8 CARBON_UNSOLVED NO_CARBON CARBON_UNDERSATURATED GRAPHITE_BUFFERED CARBONATE_SATURATED CARBONATE_GRAPHITE_BUFFERED

const _SAT     = 0.999          # fraction of a sink's capacity counted as saturated
const _PRESENT = 1e-3           # share of the C budget for a solid carbon host to count as present

"""
    Outputs{F,E}

Report of one solved point (see `outputs`): the lean `Result` plus every derived field. Each field below
can also be carried in `Result.extras` by selecting it in `Settings(extras = select_outputs(...))`.
"""
struct Outputs{F<:Real,E<:Tuple}
    result::Result{F,E}             # lean result: C-O-H masses per host, water ceilings, extras
    # Solve
    redox_regime::RedoxRegime       # iron/oxygen sinks
    carbon_regime::CarbonRegime     # solid carbon
    inner_iters::Int32              # inner iterations at the root
    solve_us::F                     # wall time of the point solve [µs] (NaN in kernels): the cell's cost next step
    # Buffers
    FMQ::F                          # log10 fO2 of FMQ (MAGEMin QFM, SLB Gibbs where unavailable)
    IW::F                           # log10 fO2 of IW (SLB Gibbs)
    dFMQ::F                         # log10 fO2 − FMQ
    dIW::F                          # log10 fO2 − IW
    # Iron redox
    FeR_solid::F                    # solid Fe³⁺/ΣFe (metal-aware) [-]
    FeR_melt::F                     # melt Fe³⁺/ΣFe [-]
    FeR_bulk::F                     # solid + melt Fe³⁺/ΣFe, weighted by their Fe moles [-]
    metal_wt::F                     # native Fe mass fraction of the solid [-]
    FeM_solid::F                    # solid Fe⁰/ΣFe, total [-]
    FeM_net::F                      # solid Fe⁰/ΣFe from the net oxygen alone (lower bound) [-]
    FeM_diss::F                     # metal paid for by oxygen leaving the solid [-]
    FeM_disp::F                     # metal made by disproportionation at constant oxygen [-]
    fe_clipped::Bool                # disproportionated metal clipped to the iron balance
    # Shares of the budgets per phase [-] (0 when the budget is 0; O signed)
    C_solid::F                      # graphite + carbonate
    C_melt::F
    C_fluid::F
    H_solid::F
    H_melt::F                       # water + H2
    H_fluid::F
    O_solid::F                      # iron + carbonate
    O_melt::F                       # iron + CO2 + H2
    O_fluid::F
    # Open system (Fix): budget − what the hosts hold (≈ 0 for a closed component)
    C_exchange::F                   # carbon given to the outside [g C / g point] (< 0: taken in)
    H_exchange::F                   # hydrogen given to the outside [g H2O-eq / g point] (< 0: taken in)
    # Fluid
    n_fluid::F                      # fluid amount [mol / g point]
    S_fluid::F                      # Σ X_i at the solution's potentials (1 with a fluid; > 1 only with n = :none)
    X_fluid::SVector{N_SPECIES,F}   # mole fractions, SP order (incipient composition when n = 0); extras: X_CH4 …
    fH2::F                          # H2 fugacity [bar] (NaN above fluid_Pmax)
    V_fluid::F                      # fluid volume [cm³ / g point]
    # Water
    aH2O::F                         # water activity [-]
    Cw_solid::F                     # solid water content [wt% H2O of the solid]
    S_H2O_melt::F                   # melt molecular H2O [wt% of the whole melt, silicate + water]
    S_OH_melt::F                    # melt OH, as H2O [wt% of the whole melt]
    # Melt volatiles (0 without melt)
    XCO2_melt::F                    # melt CO2 mole fraction [-]
    XCO_melt::F                     # melt CO mole fraction [-]
    C_meltCO::F                     # share of the melt's carbon dissolved as CO [-] (the rest is CO2)
    XH2_melt::F                     # melt H2 mole fraction [-] (0 above fluid_Pmax)
    # Flags
    graphite::Bool                  # graphite / diamond present
    carbonate::Bool                 # carbonate present
    has_fluid::Bool                 # free fluid present
    pinned::Bool                    # a sink at one of its ends (or absent): fO2 equality may not hold
    deep::Bool                      # above fluid_Pmax (ideal pure water)
    hfloor::Bool                    # solid water exceeds the hydrogen budget at the lowest fH2: the solid holds it
    escalated::Bool                 # coupled (z, ln φ) Newton used
    fallback::Bool                  # nested fallback used
    out_of_grid::Bool               # P or T outside the table grid: records taken at its edge (table sources)
    aC_capped::Bool                 # imposed a_C above saturation, held at the cap (Fix)
end

# --- Field names: every one after `result`; the selectable ones (X_fluid by species)
const _FIELDS     = fieldnames(Outputs)[2:end]
const _SELECTABLE = (Tuple(k for k in _FIELDS if k !== :X_fluid)..., (Symbol(:X_, k) for k in keys(SP))...)
const _CPU_ONLY   = (:IW, :dIW)                 # SLB Gibbs energies: never compiled into a kernel
const _QFM_ONLY   = (:FMQ, :dFMQ)               # on the GPU: MAGEMin QFM only (no Gibbs fallback)


# Selection
# ======================================================================================================

"""
    select_outputs(names::Symbol...) -> Tuple

Output fields to carry in `Result.extras`, in this order: `Settings(extras = select_outputs(:dFMQ, :aH2O))`.
Any `Outputs` field except `result`; the fluid composition by species (`:X_H2O`, …). Bool and enum fields are
stored as numbers.
"""
function select_outputs(names::Symbol...)
    foreach(_check_name, names)
    return map(k -> Extra{k}(), names)
end

"""
    check_extras(s::Settings, dev::Device)

Validates `s.extras` for a device (called by `solve_point`; bulk launchers call it once before a launch).
GPU: `IW`/`dIW` are refused (SLB Gibbs, CPU only); `FMQ`/`dFMQ` warn (MAGEMin QFM only, NaN where missing).
"""
function check_extras(s::Settings, dev::Device)
    foreach(e -> _check_name(_name(e)), s.extras)
    _full(dev) && return nothing
    for e in s.extras
        _name(e) in _CPU_ONLY && throw(ArgumentError("output :$(_name(e)) is CPU-only (SLB Gibbs energies): drop " *
            "it from Settings.extras on GPUDevice and compute it with outputs(p, sol) on the CPU"))
    end
    any(e -> _name(e) in _QFM_ONLY, s.extras) && @warn "FMQ/dFMQ on GPUDevice use the MAGEMin QFM of the " *
        "curve only: NaN where it is unavailable (the SLB Gibbs fallback is CPU-only)" maxlog = 1
    return nothing
end

_name(::Extra{S}) where {S} = S
_name(e) = throw(ArgumentError("Settings.extras: $e is not an output tag (build the tuple with select_outputs)"))

function _check_name(k::Symbol)
    k === :X_fluid && throw(ArgumentError("output :X_fluid is a vector: select its species instead (" *
                                          join((Symbol(:X_, s) for s in keys(SP)), ", ") * ")"))
    k in _SELECTABLE || throw(ArgumentError("unknown output :$k; selectable: " * join(_SELECTABLE, ", ")))
    return nothing
end


# Evaluation
# ======================================================================================================

# --- Result.extras at the end of the solve (NaN when there is no root)
@inline function _extras(ex::Tuple, c, dev::Device, ::Type{T}) where {T}
    isfinite(c.res.logfO2) || return map(_ -> convert(T, NaN), ex)
    return map(e -> _num(T, _extra(e, c, dev)), ex)
end

@inline _extra(e::Extra, c, ::CPUDevice) = _out(e, c)
@inline _extra(e::Extra, c, ::GPUDevice) = _out_lean(e, c)

@inline _num(::Type{T}, x::Enum) where {T} = convert(T, Integer(x))
@inline _num(::Type{T}, x) where {T}       = convert(T, x)

# --- The lean result with its extras attached
@inline _with_extras(r::Result{T,Tuple{}}, ex::E) where {T,E} =
    Result{T,E}(ntuple(i -> getfield(r, i), Val(fieldcount(Result{T,Tuple{}}) - 1))..., ex)

# --- The extra `k`, if selected in `tags` (Settings.extras), set to v after the solve (fields only the point solve
#     knows, e.g. out_of_grid); unchanged otherwise
@inline function _set_extra(r::Result{F,E}, tags::Tuple, e::Extra, v) where {F,E}
    # Unrolled over the selection, the slot picked by dispatch: no type parameter captured in the closure (inferred
    # and allocation-free for long selections, e.g. the library's 25 extras)
    w  = _num(F, v)
    ex = ntuple(i -> _pick(tags[i], e, w, r.extras[i]), Val(length(tags)))
    return Result{F,E}(ntuple(i -> getfield(r, i), Val(fieldcount(Result{F,E}) - 1))..., ex)
end

@inline _pick(::Extra{k}, ::Extra{k}, w, _) where {k} = w
@inline _pick(::Extra, ::Extra, _, x) = x

"""
    outputs(sol) -> Outputs
    outputs(p::Point, sol, s = Settings()) -> Outputs

Full report of a point solved by `solve_point(p, src, s, …)` (`sol` is its return value, which carries `p` and
`s`). CPU.
"""
outputs(sol::NamedTuple) = outputs(sol.point, sol, sol.settings)

function outputs(p::Point, sol, s::Settings = Settings())
    res = sol.result
    isfinite(res.logfO2) || return _nan_outputs(res)
    pc = point_constants(p.P * GPA_TO_BAR, p.T)
    tm = point_terms(p, pc, s, sol.curves.fe, sol.curves.water, get(sol, :fix, Fix()))
    tr = InnerTrial(p, pc, s, tm, res.logfO2)
    c  = (p = p, pc = pc, s = s, tm = tm, tr = tr, r = sol.inner, res = res, iters = sol.inner_iters,
          oog = get(sol, :out_of_grid, false), us = get(sol, :solve_us, NaN))
    return typeof(_nan_outputs(res))(res, _out_fields(c)...)
end

# --- Every report field, one _out call per field with its tag written out (no runtime dispatch on Symbols)
@generated _out_fields(c) = Expr(:tuple, (:(_out(Extra{$(QuoteNode(k))}(), c)) for k in _FIELDS)...)

# --- A failed solve: the lean result kept, unsolved regimes, NaN / false elsewhere
function _nan_outputs(res::Result{F,E}) where {F,E}
    v(::Type{T}) where {T} = T === Bool ? false : T <: Enum ? T(0) : T <: Integer ? zero(T) :
                             T <: SVector ? T(ntuple(_ -> NaN, N_SPECIES)) : convert(T, NaN)
    return Outputs{F,E}(res, map(v, fieldtypes(Outputs{F,E})[2:end])...)
end


# Fields
# ======================================================================================================

@inline _ftype(c) = typeof(c.res.logfO2)

# --- Solve
_out(::Extra{:redox_regime}, c)  = _state(c).redox
_out(::Extra{:carbon_regime}, c) = _state(c).carbon
_out(::Extra{:inner_iters}, c)   = Int32(c.iters)
_out(::Extra{:solve_us}, c)      = convert(_ftype(c), get(c, :us, NaN))   # set by the point solve once timed

# --- Buffers: FMQ from the curve's MAGEMin QFM, SLB Gibbs where it is missing; IW from SLB Gibbs
function _out(::Extra{:FMQ}, c)
    q = c.tm.iron_solid.curve.qfm
    return isfinite(q) ? convert(_ftype(c), q) : convert(_ftype(c), logfO2_FMQ(primal(c.tr.Pbar), primal(c.tr.T)))
end
_out(::Extra{:IW}, c)   = convert(_ftype(c), logfO2_IW(primal(c.tr.Pbar), primal(c.tr.T)))
_out(::Extra{:dFMQ}, c) = c.res.logfO2 - _out(Extra{:FMQ}(), c)
_out(::Extra{:dIW}, c)  = c.res.logfO2 - _out(Extra{:IW}(), c)

# --- GPU: no Gibbs energies in the kernel (check_extras refuses IW/dIW, warns on FMQ/dFMQ)
@inline _out_lean(e::Extra, c)          = _out(e, c)
@inline _out_lean(::Extra{:FMQ}, c)     = convert(_ftype(c), c.tm.iron_solid.curve.qfm)
@inline _out_lean(::Extra{:dFMQ}, c)    = c.res.logfO2 - _out_lean(Extra{:FMQ}(), c)
@inline _out_lean(::Extra{:IW}, c)      = convert(_ftype(c), NaN)
@inline _out_lean(::Extra{:dIW}, c)     = convert(_ftype(c), NaN)
@inline _out_lean(::Extra{:solve_us}, c) = convert(_ftype(c), NaN)      # no per-point clock in a kernel

# --- Iron redox (TOex rules): metal from MAGEMin's assemblage, net oxygen from the solve
@inline function _iron(c)
    F, res = _ftype(c), c.res
    si, mi = c.tm.iron_solid, c.tm.iron_melt
    Z    = zero(F)
    nFe  = si.Ms * iron_moles(c.p.solid)                              # Fe in the solid [mol / g point]
    Rnet = nFe > 0 ? 2res.O_solid / convert(F, ATOMIC_MASS.O) / nFe : Z
    metal = si.Ms > 0 ? convert(F, _lin(si.curve.w, si.curve.metal, res.O_solid / si.Ms)) : Z
    FeM  = nFe > 0 ? metal * si.Ms / convert(F, ATOMIC_MASS.Fe) / nFe : Z
    FeMn = max(Z, -Rnet / 2)
    diss = min(FeMn, FeM)
    disp = max(Z, FeM - diss)
    dcap = max(Z, (1 - max(Rnet, Z) - diss) / 3)                      # 3 Fe²⁺ → 2 Fe³⁺ + Fe⁰
    clip = disp - min(disp, dcap) > convert(F, 1e-9)
    disp = min(disp, dcap)
    FeM  = diss + disp
    Rs   = clamp(Rnet + 2FeM, Z, one(F))
    Rm   = mi.cap > 0 ? res.O_melt / mi.cap : Z
    nFem = 2mi.cap / convert(F, ATOMIC_MASS.O)                       # Fe in the melt [mol / g point]
    Rb   = nFe + nFem > 0 ? (Rs * nFe + Rm * nFem) / (nFe + nFem) : Z
    return (FeR_solid = Rs, FeR_melt = Rm, FeR_bulk = Rb, metal_wt = metal, FeM_solid = FeM, FeM_net = FeMn,
            FeM_diss = diss, FeM_disp = disp, fe_clipped = clip)
end
for k in (:FeR_solid, :FeR_melt, :FeR_bulk, :metal_wt, :FeM_solid, :FeM_net, :FeM_diss, :FeM_disp, :fe_clipped)
    @eval _out(::Extra{$(QuoteNode(k))}, c) = _iron(c).$k
end

# --- Shares per phase
@inline _share(x, b) = b != 0 ? x / b : zero(x)
_out(::Extra{:C_solid}, c) = _share(c.res.C_graphite + c.res.C_carbonate, c.p.C)
_out(::Extra{:C_melt}, c)  = _share(c.res.C_melt, c.p.C)
_out(::Extra{:C_fluid}, c) = _share(c.res.C_fluid, c.p.C)
_out(::Extra{:H_solid}, c) = _share(c.res.H_solid, c.p.H)
_out(::Extra{:H_melt}, c)  = _share(c.res.H_melt + c.res.H_meltH2, c.p.H)
_out(::Extra{:H_fluid}, c) = _share(c.res.H_fluid, c.p.H)
_out(::Extra{:O_solid}, c) = _share(c.res.O_solid + c.res.O_carbonate, c.p.Oex)
_out(::Extra{:O_melt}, c)  = _share(c.res.O_melt + c.res.O_meltCO2 + c.res.O_meltH2, c.p.Oex)
_out(::Extra{:O_fluid}, c) = _share(c.res.O_fluid, c.p.Oex)

# --- Open system: the budget minus what the hosts hold
_out(::Extra{:C_exchange}, c) = c.p.C - (c.res.C_graphite + c.res.C_carbonate + c.res.C_melt + c.res.C_fluid)
_out(::Extra{:H_exchange}, c) = c.p.H - (c.res.H_solid + c.res.H_melt + c.res.H_meltH2 + c.res.H_fluid)

# --- Fluid
_out(::Extra{:n_fluid}, c) = c.r.n
_out(::Extra{:S_fluid}, c) = sum(species(c.tr, c.tr.hasC ? c.r.x : zero(c.r.x), c.tr.hasH ? c.r.y : zero(c.r.y), c.r.lnφ))
_out(::Extra{:X_fluid}, c) = c.r.X
for (k, i) in pairs(SP)
    @eval _out(::Extra{$(QuoteNode(Symbol(:X_, k)))}, c) = c.r.X[$i]
end
_out(::Extra{:fH2}, c)     = c.tr.hasH && !c.tr.deep ? exp(c.r.y) : convert(_ftype(c), NaN)
_out(::Extra{:V_fluid}, c) = c.r.n > 0 ? c.r.n * (zd09(c.r.X, c.tr.Pbar, c.tr.T).V + sum(c.r.X .* c.pc.dV)) :
                                          zero(_ftype(c))

# --- Water
@inline function _la(c)
    F, tr = _ftype(c), c.tr
    return !tr.hasH ? -convert(F, Inf) : tr.deep ? min(c.r.y, zero(F)) : ln_aw(c.tm.water, c.r.y, tr.f)
end
_out(::Extra{:aH2O}, c)       = exp(_la(c))
_out(::Extra{:Cw_solid}, c)   = c.tr.hasH ? capacity(c.tm.water_solid, _la(c)) : zero(_ftype(c))
_out(::Extra{:S_H2O_melt}, c) = _melt_water_wt(c).H2O
_out(::Extra{:S_OH_melt}, c)  = _melt_water_wt(c).OH

# --- Water dissolved in the melt at the root [wt% H2O], molecular and as OH: the joined melt's where there is melt (with its
#     carbon, as H_melt), else the water law's at that a_H2O
@inline function _melt_water_wt(c)
    F = _ftype(c)
    c.tr.hasH || return (H2O = zero(F), OH = zero(F))
    c.p.phi > 0 || return map(v -> convert(F, v), solubility(c.tm.water_melt, _la(c)))
    m = _melt(c.tr, c.tm, c.r)
    g = m[3] / 2 * convert(F, SPECIES_MASS.H2O) / c.p.phi; W = 100g / (1 + g); h = m[4] / m[3]
    return (H2O = convert(F, W * h), OH = convert(F, W * (1 - h)))
end

# --- Melt volatiles at the root (the terms the closure used: inner_closure.jl, volatile_partition). CO2: carbonate and
#     molecules; mole fractions over the oxides and the dissolved carbon
@inline function _melt_carbon_out(c)
    F  = _ftype(c)
    m  = _melt(c.tr, c.tm, c.r)
    r2 = m[2] / c.tm.melt.n_ox; r1 = (m[1] - m[2]) / c.tm.melt.n_ox
    return (XCO2 = convert(F, r2 / (1 + r2 + r1)), XCO = convert(F, r1 / (1 + r2 + r1)), CO = convert(F, (m[1] - m[2]) / m[1]))
end
_out(::Extra{:XCO2_melt}, c) = c.tr.hasC && c.p.phi > 0 ? _melt_carbon_out(c).XCO2 : zero(_ftype(c))
_out(::Extra{:XCO_melt}, c)  = c.tr.hasC && c.p.phi > 0 ? _melt_carbon_out(c).XCO : zero(_ftype(c))
_out(::Extra{:C_meltCO}, c)  = c.tr.hasC && c.p.phi > 0 ? _melt_carbon_out(c).CO : zero(_ftype(c))
_out(::Extra{:XH2_melt}, c)  = c.tr.hasH && !c.tr.deep && c.p.phi > 0 ?
                               convert(_ftype(c), XH2(c.tm.H2_melt, c.r.y)) : zero(_ftype(c))

# --- Regimes and flags: solid at its ferric cap / metal floor, melt at its cap / near empty, carbon hosts
@inline function _state(c)
    F, res, p = _ftype(c), c.res, c.p
    si, mi = c.tm.iron_solid, c.tm.iron_melt
    sat  = convert(F, _SAT)
    solid_absent = si.Ms <= 0 || si.stoich <= 0
    melt_absent  = mi.cap <= 0
    solid_sat    = !solid_absent && res.O_solid >= sat * si.stoich
    solid_metal  = !solid_absent && si.floor > 0 && res.O_solid <= -sat * si.floor
    melt_sat     = !melt_absent && res.O_melt >= sat * mi.cap
    melt_floor   = !melt_absent && res.O_melt <= (1 - sat) * mi.cap
    gph = p.C > 0 && res.C_graphite  >= convert(F, _PRESENT) * p.C
    cbn = p.C > 0 && res.C_carbonate >= convert(F, _PRESENT) * p.C
    redox  = solid_sat && melt_sat ? OXIDANT_EXHAUSTED : solid_sat ? SOLID_SATURATED : melt_sat ? MELT_SATURATED :
             solid_metal ? SOLID_METAL_SATURATED : melt_floor ? MELT_DEPLETED : IRON_BUFFERED
    carbon = p.C <= 0 ? NO_CARBON : cbn && gph ? CARBONATE_GRAPHITE_BUFFERED : cbn ? CARBONATE_SATURATED :
             gph ? GRAPHITE_BUFFERED : CARBON_UNDERSATURATED
    pinned = solid_sat || solid_metal || melt_sat || melt_floor || solid_absent || melt_absent
    return (redox = redox, carbon = carbon, graphite = gph, carbonate = cbn, pinned = pinned)
end
_out(::Extra{:graphite}, c)  = _state(c).graphite
_out(::Extra{:carbonate}, c) = _state(c).carbonate
_out(::Extra{:pinned}, c)    = _state(c).pinned
_out(::Extra{:has_fluid}, c) = c.r.n > 0
_out(::Extra{:deep}, c)      = c.tr.deep
_out(::Extra{:hfloor}, c)    = c.r.hfloor
_out(::Extra{:escalated}, c) = c.r.escalated
_out(::Extra{:fallback}, c)  = c.r.fallback
_out(::Extra{:out_of_grid}, c) = get(c, :oog, false)       # set by the point solve (it knows the source)
_out(::Extra{:aC_capped}, c) = c.tr.aC_capped

