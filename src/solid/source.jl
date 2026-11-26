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
`record` and the final `R`.
"""
function solve_point(p::Point, src::RecordSource, s::Settings = Settings(), dev::Device = CPUDevice())
    check_extras(s, dev)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    rec = record(p, src)
    fe  = fe_curve(rec.scan)
    R   = cs.Rsol
    wc  = water_curve(rec, R, cs)
    tm  = point_terms(p, pc, s, fe, wc)
    o   = solve_fO2(p, pc, s, tm, dev)
    return _R_passes(p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o)
end

"""
    solve_point(p::Point, src::RecordSource, s, dev, prev)

As `solve_point(p, src, s, dev)`, seeded with `prev`, the `solve_point` result of the same cell at the previous
step: the water curve is built at its Fe³⁺/ΣFe and the solve starts at its root and inner state. A `prev`
that did not converge is ignored (cold solve).
"""
function solve_point(p::Point, src::RecordSource, s::Settings, dev::Device, prev)
    prev.result.status == CONVERGED || return solve_point(p, src, s, dev)
    check_extras(s, dev)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = prev.R
    rec = record(p, src)
    R == cs.Rsol || (rec = refresh(rec, p, R, src))
    fe  = fe_curve(rec.scan)
    wc  = water_curve(rec, R, cs)
    tm  = point_terms(p, pc, s, fe, wc)
    o   = solve_fO2(p, pc, s, tm, dev, prev)
    return _R_passes(p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o)
end

# --- R-consistency passes after the first solve
function _R_passes(p::Point, src::RecordSource, s::Settings, dev::Device, cs, pc, rec, fe, R, wc, tm, o)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        o.result.status == CONVERGED || break
        Rn = solid_R(rec.scan, tm.iron_solid, o.result.logfO2)
        abs(Rn - R) <= cs.R_tol && break
        recn = refresh(rec, p, Rn, src)
        wcn  = water_curve(recn, Rn, cs)
        tmn  = point_terms(p, pc, s, fe, wcn)
        # Solid water at the solution barely changes (saturated: the ingassed amount): keep this pass
        _water_change(p, s, tm, tmn, o) <= cs.R_skip && break
        R, rec, wc, tm = Rn, recn, wcn, tmn
        o   = solve_fO2(p, pc, s, tm, dev, o)                        # warm: from the previous pass's root
    end
    return merge(o, (curves = (fe = fe, water = wc), record = rec, R = R))
end

# --- Relative change of the solid water capacity at the solution's ln a_H2O between two sets of terms
#     (no hydrogen: nothing depends on the water curve)
function _water_change(p::Point, s::Settings, tm, tmn, o)
    y = o.inner.y
    isfinite(y) || return zero(y)
    la = p.P > s.fluid_Pmax ? min(y, zero(y)) : ln_aw(tm.water, y, o.result.logfO2)
    return abs(capacity(tmn.water_solid, la) / capacity(tm.water_solid, la) - 1)
end
