# Record sources and the point solve shared by both: curves → solve_fO2, with the water curve 
# rebuilt at the solid's Fe³⁺/ΣFe at the root.
# ======================================================================================================
# ======================================================================================================

abstract type RecordSource end

"""
    LiveSource(cs = CurveSettings())

Records from live MAGEMin calls at the point (loads MAGEMin_C on first use).
"""
struct LiveSource <: RecordSource
    cs::CurveSettings               # curve settings (also used at assembly)
end
LiveSource() = LiveSource(CurveSettings())

"""
    TableSource(ts::TableSet)
    TableSource(tag; dir = GEN_DIR)
    TableSource(res, scenario; dir = GEN_DIR)

Records interpolated from a loaded table set; assembly uses the settings the set was generated with (its
harzburgite-basalt line included: compositions are placed on it by basalt fraction). A set is named by its folder
`tag`, or by resolution and scenario: `TableSource(:default)` is Earth's, `TableSource(:default, :moon)` loads
`moon_default` (see `generate_tables`).

Domain: the set's P-T sectors (default 1e-4–7 GPa at 500–2000 K, 7–25 and 25–135 GPa at 700–4000 K; the buffered
records up to 10 GPa at 500–2000 K). Outside it the records are taken at the grid's edge and the point is still
solved; `outputs(p, sol).out_of_grid` (or the extra `:out_of_grid`) flags it. Such points fail more often.
"""
struct TableSource <: RecordSource
    ts::TableSet                    # loaded table set
end
TableSource(tag::Union{Symbol,AbstractString}; dir = GEN_DIR) = TableSource(load_tables(tag; dir))
TableSource(res::Union{Symbol,AbstractString}, scenario::Union{Symbol,AbstractString}; dir = GEN_DIR) =
    TableSource(load_tables(set_tag(res, scenario); dir))

settings(src::LiveSource)  = src.cs
settings(src::TableSource) = src.ts.spec.cs

# --- Composition at basalt fraction x on a source's line (a non-Earth table set: its own end-members)
table_solid(x, src::RecordSource) = table_solid(x, settings(src))

record(p::Point, src::LiveSource)  = solid_record(p, src.cs)
record(p::Point, src::TableSource) = solid_record(p, src.ts)

refresh(rec::SolidRecord, p::Point, R, src::LiveSource)  = um_refresh(rec, p, R, src.cs)
refresh(rec::SolidRecord, p::Point, R, src::TableSource) = um_refresh(rec, p, R, src.ts)

"""
    solve_point(p::Point, src::RecordSource, s = Settings(), dev = CPUDevice(); fix = Fix())

Solid curves from `src`, then `solve_fO2`. With `R_consistent`, the water curve is rebuilt at the solid's
Fe³⁺/ΣFe at the root and the point re-solved until it settles. Returns the `solve_fO2` output plus `curves`,
`record`, the final `R`, `out_of_grid` and the inputs `point`, `settings` and `fix` (so `report(sol)` and
`outputs(sol)` need nothing else).

`fix` imposes intensive variables (`Fix`: fO2, a_C, fH2, fluid amount); each opens its budget, which becomes an
output. Where O is opened (fO2 imposed, or fO2 from fluid saturation) `point` carries the implied `Oex`.
"""
function solve_point(p::Point, src::RecordSource, s::Settings = Settings(), dev::Device = CPUDevice(); fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev; fix)
end

"""
    solve_point(p::Point, src::RecordSource, s, dev, prev; fix = Fix())

As `solve_point(p, src, s, dev)`, seeded with `prev`, the `solve_point` result of the same cell at the previous
step: the water curve is built at its Fe³⁺/ΣFe and the solve starts at its root and inner state. A `prev`
that did not converge is ignored (cold solve).
"""
function solve_point(p::Point, src::RecordSource, s::Settings, dev::Device, prev; fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev, prev; fix)
end

"""
    solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2[, dev = CPUDevice()]; fix = Fix())

State of the point `p` at an imposed log10 fO2 (buffered or sensor-measured experiments, buffered rocks): solid
curves from `src`, the water curve at the solid's Fe³⁺/ΣFe at that fO2, the inner C–H–fluid closure there and the
O / C / H partition. No outer root: `p.Oex` is not used. Same as `solve_point(p, src, s, dev; fix = Fix(fO2 =
logfO2, ...))`; `fix` adds other imposed variables (not fO2).

Returns the `solve_point` output (`result.iters = 0`; status `CONVERGED` when C and H close at `logfO2`) plus `Oex`,
the excess oxygen this fO2 implies: the budget at which `solve_point` finds this state. `point` carries that `Oex`,
so `outputs(sol)` and `report(sol)` give the O shares of it.
"""
function solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2::Real, dev::Device = CPUDevice(); fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_at_fO2(workspace(src), p, src, s, _with_fO2(fix, logfO2), dev)
end

_solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, logfO2::Real, dev::Device) =
    _solve_at_fO2(ws, p, src, s, _with_fO2(Fix(), logfO2), dev)

_solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device) =
    _fO2_point(ws, p, src, s, fix, dev, settings(src).Rsol, nothing)

# --- Seeded: curves at the previous solve's Fe³⁺/ΣFe (no refresh when the solid's R at f is within R_tol of it),
#     inner solve started from its state; cold when the previous solve did not converge
function _solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device, prev)
    prev.result.status == CONVERGED || return _solve_at_fO2(ws, p, src, s, fix, dev)
    return _fO2_point(ws, p, src, s, fix, dev, prev.R, prev.inner)
end

function _fO2_point(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device, R0, warm)
    t0  = time_ns()
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    f   = convert(float_type(p.P, p.Oex, pc.lnK[1], fix.logfO2), fix.logfO2)
    rec, fe, wc = _curves(ws, p, src, R0)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    # Water curve at the solid's Fe³⁺/ΣFe at f: one step is exact (the iron terms do not depend on the water curve)
    Rn  = solid_R(rec.scan, tm.iron_solid, f)
    go  = cs.R_consistent && abs(Rn - R0) > cs.R_tol
    R   = go ? Rn : oftype(Rn, R0)
    if go
        rec = _refresh(ws, rec, p, R, src)
        wc  = _water_curve(ws, wc, rec, R, cs)
        tm  = merge(tm, (water_solid = SolidWaterTerm(p, pc, s, wc),))
    end
    o   = _at_fO2(p, pc, s, tm, f, dev, warm)
    q, Oex = o.point, o.Oex
    oog = _out_of_grid(src, rec) | low
    res = _set_extra(_csat_at_root(ws, q, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return _timed(merge(o, (result = res, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog,
                            point = q, settings = s, fix = fix, Oex = Oex)), s, t0)
end

# --- State at the imposed log10 fO2 f with the terms tm (one inner solve, no outer root) and the point with the
#     excess oxygen it implies (generic: also the GPU kernel's fixed-fO2 path)
@inline function _at_fO2(p::Point, pc::PointConstants, s::Settings, tm, f, dev::Device, warm = nothing)
    tr  = InnerTrial(p, pc, s, tm, f)
    r   = warm === nothing ? solve_inner(tr, tm, s, dev) : solve_inner(tr, tm, s, warm, dev)
    Oex = oxygen_demand(tr, tm, r)
    q   = with_Oex(p, Oex, dev)
    o   = _root_result(q, pc, s, tm, f, r, r.iters, 0, CONVERGED, dev)
    return merge(o, (point = q, Oex = Oex))
end

# --- The point solve, records and curves built in ws (a Workspace, or nothing: allocating path)
function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device; fix::Fix = Fix())
    fO2_fixed(fix) && return _solve_at_fO2(ws, p, src, s, fix, dev)
    t0  = time_ns()
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = cs.Rsol
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    o   = solve_fO2(p, pc, s, tm, dev)
    return _timed(_R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o, low), s, t0)
end

function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device, prev; fix::Fix = Fix())
    fO2_fixed(fix) && return _solve_at_fO2(ws, p, src, s, fix, dev, prev)
    prev.result.status == CONVERGED || return _solve_point(ws, p, src, s, dev; fix)
    t0  = time_ns()
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = prev.R
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    o   = solve_fO2(p, pc, s, tm, dev, prev)
    return _timed(_R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o, low), s, t0)
end

# --- Record and curves of a point, the water curve at Fe³⁺/ΣFe R (cold: Rsol; seeded: the previous step's)
function _curves(ws, p::Point, src::RecordSource, R)
    cs  = settings(src)
    rec = _record(ws, p, src)
    R == cs.Rsol || (rec = _refresh(ws, rec, p, R, src))
    fe  = _fe_curve(ws, rec.scan)
    wc  = _water_curve(ws, nothing, rec, R, cs)
    return rec, fe, wc
end

# --- Allocating path, the default (no workspace: live and custom sources); table-mode workspace methods in source_tables_workspace.jl
_record(_, p::Point, src::RecordSource)                    = record(p, src)
_refresh(_, rec::SolidRecord, p::Point, R, src::RecordSource) = refresh(rec, p, R, src)
_fe_curve(_, scan::FeScan)                                 = fe_curve(scan)
_water_curve(_, _, rec::SolidRecord, R, cs::CurveSettings)  = water_curve(rec, R, cs)
_water_pt(_, P, T, _)                                      = water_pt(P, T)        # all laws

# --- R-consistency passes after the first solve
function _R_passes(ws, p::Point, src::RecordSource, s::Settings, dev::Device, cs, pc, rec, fe, R, wc, tm, o, low::Bool)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        st = _R_step(ws, p, src, s, cs, pc, rec, R, wc, tm, o)
        st.go || break
        R, rec, wc, tm = st.R, st.rec, st.wc, st.tm
        o = solve_fO2(p, pc, s, tm, dev, o)                          # warm: from the previous pass's root
    end
    oog = _out_of_grid(src, rec) | low
    q   = haskey(o, :point) ? o.point : p                     # fO2 from fluid saturation: the implied budget
    r   = _set_extra(_csat_at_root(ws, q, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return merge(o, (result = r, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog, point = q,
                     settings = s, fix = _fix(tm)))
end

# --- (P, T) outside the table grid (records at its edge); live and custom sources compute at the point itself
_out_of_grid(::RecordSource, rec::SolidRecord) = false
_out_of_grid(src::TableSource, rec::SolidRecord) = out_of_grid(src.ts.spec, rec)

# --- Table sources: a point below the lowest grid T of its P sector is solved at that edge (records, constants and
#     fluid at one T; flagged out_of_grid). Live and custom sources solve at the point itself
_T_floor(p::Point, ::RecordSource) = (p, false)
@inline function _T_floor(p::Point{F}, src::TableSource) where {F<:Real}
    sp = src.ts.spec
    Tl = convert(F, sp.sectors[_sector(sp, p.P)][3])
    p.T >= Tl && return (p, false)
    return (Point{F}(Val(:unchecked), p.P, Tl, p.phi, p.Oex, p.C, p.H, p.solid, p.melt), true)
end

# --- Wall time of the solve since t0 [µs] into sol: field solve_us, and the extra when selected (CPU paths only)
@inline function _timed(sol, s::Settings, t0::UInt64)
    us = (time_ns() - t0) / 1e3
    return merge(sol, (result = _set_extra(sol.result, s.extras, Extra{:solve_us}(), us), solve_us = us))
end

# --- Result with the solid water solubility (a_H2O = 1) at the solid's Fe³⁺/ΣFe at the root, not at the R the
#     water curve was built at (the curve's capacity barely moves the root, the ceiling can move a lot)
function _csat_at_root(ws, p::Point, src::RecordSource, cs, rec, tm, r::Result)
    r.status == CONVERGED || return r
    Rs = solid_R(rec.scan, tm.iron_solid, r.logfO2)
    um = _um_top(ws, rec, p, Rs, src)
    return _with_csat(r, top_capacity(rec, um, Rs, cs, _water_pt(ws, rec.P, rec.T, laws_needed(rec, cs, um))))
end

# --- Buffered record at a_H2O = 1 and Fe³⁺/ΣFe R (any record from rec where none is used: the deep-only range)
function _um_top(ws, rec::SolidRecord, p::Point, R, src::RecordSource)
    isempty(rec.um) && return rec.deep[1]
    return _refresh(ws, rec, p, R, src).um[end]
end

"""
    water_capacity(P, T, x_solid, x_melt, R, src::TableSource[, ws]) -> (solid, melt)

Water capacities at a_H2O = 1 without a solve, in wt% H2O: of the solid at basalt fraction `x_solid` of the set's line
and Fe³⁺/ΣFe `R` ∈ [-2, 1], and the solubility (H2O + OH) of the melt at basalt fraction `x_melt`, at `P` [GPa] and `T`
[K]. The same assembly as a solve's `Csat_solid` (at its Fe³⁺/ΣFe) and `Csat_melt`; below the set's lowest T of the
P sector the point is taken at it, as in a solve. Outside the grid the edge values are taken (not flagged).
`ws = Emblem.workspace(src)` reused across calls (one per task) avoids the per-call buffers: no allocation.
"""
function water_capacity(P::Real, T::Real, x_solid::Real, x_melt::Real, R::Real, src::TableSource, ws = workspace(src))
    (0 <= x_solid <= 1 && 0 <= x_melt <= 1) || throw(ArgumentError("basalt fractions must lie in [0, 1]"))
    (isfinite(R) && -2 <= R <= 1) || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $R"))
    cs = settings(src)
    p  = Point(P = P, T = T, phi = 0, Oex = 0, C = 0, H = 0, solid = table_solid(x_solid, cs), melt = table_solid(x_melt, cs))
    return _water_capacity(ws, p, R, src)
end

# --- Same for the point p (its solid and melt compositions) in the workspace ws
function _water_capacity(ws, p::Point, R, src::TableSource)
    q, _ = _T_floor(p, src)
    S    = solubility(MeltWaterTerm(q), zero(q.T))
    return (solid = _top_capacity(ws, q, R, src.ts), melt = S.H2O + S.OH)
end

const _CSAT = Base.fieldindex(Result, :Csat_solid)
@inline _with_csat(r::Result{F,E}, C) where {F,E} =
    Result{F,E}(ntuple(i -> i == _CSAT ? convert(F, C) : getfield(r, i), Val(fieldcount(Result{F,E})))...)

# --- One R-consistency decision after a solve `o` (shared by the CPU passes and the GPU host stage):
#     go = re-solve with the record, water curve and terms rebuilt at the solid's Fe³⁺/ΣFe at the root
function _R_step(ws, p::Point, src::RecordSource, s::Settings, cs, pc, rec, R, wc, tm, o)
    stay = (go = false, R = R, rec = rec, wc = wc, tm = tm)
    o.result.status == CONVERGED || return stay
    Rn = solid_R(rec.scan, tm.iron_solid, o.result.logfO2)
    abs(Rn - R) <= cs.R_tol && return stay
    recn = _refresh(ws, rec, p, Rn, src)
    wcn  = _water_curve(ws, wc, recn, Rn, cs)
    tmn  = merge(tm, (water_solid = SolidWaterTerm(p, pc, s, wcn),))   # the only term on the water curve
    # Solid water at the solution barely changes (saturated: the ingassed amount): keep this pass
    _water_change(p, s, tm, tmn, o) <= cs.R_skip && return stay
    return (go = true, R = Rn, rec = recn, wc = wcn, tm = tmn)
end

# --- Relative change of the solid water capacity at the solution's ln a_H2O between two sets of terms
#     (no hydrogen: nothing depends on the water curve)
function _water_change(p::Point, s::Settings, tm, tmn, o)
    y = o.inner.y
    isfinite(y) || return zero(y)
    la = p.P > s.fluid_Pmax ? min(y, zero(y)) : ln_aw(tm.water, y, o.result.logfO2)
    return abs(capacity(tmn.water_solid, la) / capacity(tm.water_solid, la) - 1)
end
