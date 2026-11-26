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

Records interpolated from a loaded table set; assembly uses the settings the set was generated with.

Domain: the set's P-T sectors (default 1e-4–7 GPa at 500–2000 K, 7–25 and 25–135 GPa at 700–4000 K; the buffered
records up to 10 GPa at 500–2000 K). Outside it the records are taken at the grid's edge and the point is still
solved; `outputs(p, sol).out_of_grid` (or the extra `:out_of_grid`) flags it. Such points fail more often.
"""
struct TableSource <: RecordSource
    ts::TableSet                    # loaded table set
end
TableSource(tag::Union{Symbol,AbstractString}; dir = GEN_DIR) = TableSource(load_tables(tag; dir))

settings(src::LiveSource)  = src.cs
settings(src::TableSource) = src.ts.spec.cs

record(p::Point, src::LiveSource)  = solid_record(p, src.cs)
record(p::Point, src::TableSource) = solid_record(p, src.ts)

refresh(rec::SolidRecord, p::Point, R, src::LiveSource)  = um_refresh(rec, p, R, src.cs)
refresh(rec::SolidRecord, p::Point, R, src::TableSource) = um_refresh(rec, p, R, src.ts)

"""
    solve_point(p::Point, src::RecordSource, s = Settings(), dev = CPUDevice())

Solid curves from `src`, then `solve_fO2`. With `R_consistent`, the water curve is rebuilt at the solid's
Fe³⁺/ΣFe at the root and the point re-solved until it settles. Returns the `solve_fO2` output plus `curves`,
`record`, the final `R`, `out_of_grid` and the inputs `point` and `settings` (so `report(sol)` and `outputs(sol)`
need nothing else).
"""
function solve_point(p::Point, src::RecordSource, s::Settings = Settings(), dev::Device = CPUDevice())
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev)
end

"""
    solve_point(p::Point, src::RecordSource, s, dev, prev)

As `solve_point(p, src, s, dev)`, seeded with `prev`, the `solve_point` result of the same cell at the previous
step: the water curve is built at its Fe³⁺/ΣFe and the solve starts at its root and inner state. A `prev`
that did not converge is ignored (cold solve).
"""
function solve_point(p::Point, src::RecordSource, s::Settings, dev::Device, prev)
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev, prev)
end

# --- The point solve, records and curves built in ws (a Workspace, or nothing: allocating path)
function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = cs.Rsol
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc)
    o   = solve_fO2(p, pc, s, tm, dev)
    return _R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o)
end

function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device, prev)
    prev.result.status == CONVERGED || return _solve_point(ws, p, src, s, dev)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = prev.R
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc)
    o   = solve_fO2(p, pc, s, tm, dev, prev)
    return _R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o)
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
_water_pt(_, P, T)                                         = water_pt(P, T)

# --- R-consistency passes after the first solve
function _R_passes(ws, p::Point, src::RecordSource, s::Settings, dev::Device, cs, pc, rec, fe, R, wc, tm, o)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        st = _R_step(ws, p, src, s, cs, pc, rec, R, wc, tm, o)
        st.go || break
        R, rec, wc, tm = st.R, st.rec, st.wc, st.tm
        o = solve_fO2(p, pc, s, tm, dev, o)                          # warm: from the previous pass's root
    end
    oog = _out_of_grid(src, rec)
    r   = _set_extra(_csat_at_root(ws, p, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return merge(o, (result = r, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog, point = p,
                     settings = s))
end

# --- (P, T) outside the table grid (records at its edge); live and custom sources compute at the point itself
_out_of_grid(::RecordSource, rec::SolidRecord) = false
_out_of_grid(src::TableSource, rec::SolidRecord) = out_of_grid(src.ts.spec, rec)

# --- Result with the solid water solubility (a_H2O = 1) at the solid's Fe³⁺/ΣFe at the root, not at the R the
#     water curve was built at (the curve's capacity barely moves the root, the ceiling can move a lot)
function _csat_at_root(ws, p::Point, src::RecordSource, cs, rec, tm, r::Result)
    r.status == CONVERGED || return r
    Rs = solid_R(rec.scan, tm.iron_solid, r.logfO2)
    return _with_csat(r, top_capacity(rec, _um_top(ws, rec, p, Rs, src), Rs, cs, _water_pt(ws, rec.P, rec.T)))
end

# --- Buffered record at a_H2O = 1 and Fe³⁺/ΣFe R (any record from rec where none is used: the deep-only range)
function _um_top(ws, rec::SolidRecord, p::Point, R, src::RecordSource)
    isempty(rec.um) && return rec.deep[1]
    return _refresh(ws, rec, p, R, src).um[end]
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
