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
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    rec = record(p, src)
    fe  = fe_curve(rec.scan)
    R   = cs.Rsol
    wc  = water_curve(rec, R, cs)
    tm  = point_terms(p, pc, s, fe, wc)
    o   = solve_fO2(p, pc, s, tm, dev)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        o.result.status == CONVERGED || break
        Rn = solid_R(rec.scan, tm.iron_solid, o.result.logfO2)
        abs(Rn - R) <= cs.R_tol && break
        R   = Rn
        rec = refresh(rec, p, R, src)
        wc  = water_curve(rec, R, cs)
        tm  = point_terms(p, pc, s, fe, wc)
        o   = solve_fO2(p, pc, s, tm, dev)
    end
    return merge(o, (curves = (fe = fe, water = wc), record = rec, R = R))
end
