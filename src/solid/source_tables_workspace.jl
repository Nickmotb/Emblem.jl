# Per-task buffers of the table-mode curve stage. Non-allocating workflow (TableSource only)
# One workspace per task, never shared.
# ======================================================================================================
# ======================================================================================================

"""
    Workspace(sp::TableSpec)

Buffers of one table-mode point (record, Fe curve, water curves), sized from the table set's axes. The record
and curves built in it point at its buffers and stay valid until the next point solved with it.
"""
struct Workspace
    # Redox: Fe scan and its repaired curve
    R::Vector{Float64}              # scan nodes (the set's R axis)
    w::Vector{Float64}              # excess O load at the nodes [g O g⁻¹ solid]
    f::Vector{Float64}              # log10 fO2 at the nodes
    metal::Vector{Float64}          # native Fe at the nodes [g g⁻¹ solid]
    fiso::Vector{Float64}           # isotonic repair of f
    pav::Vector{Float64}            # pool values of the repair
    paw::Vector{Int}                # pool widths of the repair
    # Water: sb24 records
    Rw::Vector{Float64}             # their Fe³⁺/ΣFe nodes
    deep::Vector{NAMRecord}
    # Water: buffered records (refresh writes into the set not in use)
    la::Vector{Float64}             # activity nodes
    um1::Vector{NAMRecord}
    um2::Vector{NAMRecord}
    none::Vector{NAMRecord}         # empty: no buffered records at this P
    nola::Vector{Float64}           # empty: no activity nodes
    # Water: curves (a new pass never overwrites the curve in use)
    wb1::WaterBuffers
    wb2::WaterBuffers
end

function Workspace(sp::TableSpec)
    nR, nRw, na = length(sp.R), length(sp.Rw), length(sp.la)
    v(n) = Vector{Float64}(undef, n)
    return Workspace(copy(sp.R), v(nR), v(nR), v(nR), v(nR), sizehint!(Float64[], nR), sizehint!(Int[], nR),
                     copy(sp.Rw), Vector{NAMRecord}(undef, nRw),
                     copy(sp.la), Vector{NAMRecord}(undef, na), Vector{NAMRecord}(undef, na), NAMRecord[], Float64[],
                     WaterBuffers(na), WaterBuffers(na))
end

# --- Workspace of a source: table mode only
workspace(src::TableSource) = Workspace(src.ts.spec)
workspace(::RecordSource)   = nothing


# Record and curves in the workspace
# ======================================================================================================

# --- solid_record(p, ts) into ws (same interpolation, same order of operations)
function solid_record!(ws::Workspace, p::Point, ts::TableSet)
    sp, cs = ts.spec, ts.spec.cs
    P, T = Float64(p.P), Float64(p.T)
    db, pb = um_database(p.solid, cs)
    s = _sector(sp, P)
    iP, tP = _uaxis(P, sp.sectors[s][1], sp.sectors[s][2], sp.nP)
    iT, tT = _uaxis(T, sp.sectors[s][3], sp.sectors[s][4], sp.nT)
    iX, tX = _vaxis(pb, sp.X)
    f, m = fill!(ws.f, 0.0), fill!(ws.metal, 0.0); q = 0.0
    for (a, wa) in ((0, 1 - tX), (1, tX)), (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
        w = wa * wb * wc
        a == 0 && (q += wb * wc * ts.qfm[iT+b, iP+c, s])
        w > 0 || continue
        for k in eachindex(f)
            f[k] += w * ts.f[k, iX+a, iT+b, iP+c, s]
            m[k] += w * ts.metal[k, iX+a, iT+b, iP+c, s]
        end
    end
    for j in eachindex(sp.Rw)
        v = zero(SVector{N_DEEP,Float64})
        for (a, wa) in ((0, 1 - tX), (1, tX)), (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
            w = wa * wb * wc
            w > 0 && (v += w * _deep_col(ts.deep, j, iX + a, iT + b, iP + c, s))
        end
        ws.deep[j] = unpack_deep(v)
    end
    for k in eachindex(ws.R)
        ws.w[k] = excess_O(sb24_bulk(p.solid, ws.R[k]), ws.R[k])
    end
    scan = FeScan(ws.R, ws.w, f, m, metal_floor(p.solid), q)
    um   = deep_weight(db, P, cs) < 1 ? table_um!(ws.um1, ts, P, T, db, pb, cs.Rsol) : ws.none
    return SolidRecord(P, T, scan, ws.Rw, ws.deep, db, pb, isempty(um) ? ws.nola : ws.la, um, cs.Rsol)
end

# --- um_refresh(rec, p, R, ts) into the buffered-record set rec does not use
function um_refresh!(ws::Workspace, rec::SolidRecord, R, ts::TableSet)
    isempty(rec.um) && return rec
    Ru  = clamp(R, 0.0, 1.0)
    buf = rec.um === ws.um1 ? ws.um2 : ws.um1
    return SolidRecord(rec.P, rec.T, rec.scan, rec.deepR, rec.deep, rec.db, rec.p, rec.la,
                       table_um!(buf, ts, rec.P, rec.T, rec.db, rec.p, Ru), Ru)
end

# --- fe_curve(scan) sharing the scan's loads and metal (both fixed until the next point)
fe_curve!(ws::Workspace, s::FeScan) =
    SolidFeCurve(s.w, issorted(s.f) ? s.f : isotonic!(ws.fiso, s.f, ws.pav, ws.paw), s.metal, s.w_floor, s.qfm)

# --- water_curve(rec, R, cs) into the buffer set the curve in use (cur) does not occupy
water_curve!(ws::Workspace, cur, rec::SolidRecord, R, cs::CurveSettings) =
    water_curve!(cur !== nothing && cur.la === ws.wb1.la ? ws.wb2 : ws.wb1, rec, R, cs)

# --- The point solve's record and curve steps in the workspace (allocating methods in point_solve.jl)
_record(ws::Workspace, p::Point, src::TableSource)                    = solid_record!(ws, p, src.ts)
_refresh(ws::Workspace, rec::SolidRecord, ::Point, R, src::TableSource)  = um_refresh!(ws, rec, R, src.ts)
_fe_curve(ws::Workspace, scan::FeScan)                                = fe_curve!(ws, scan)
_water_curve(ws::Workspace, cur, rec::SolidRecord, R, cs::CurveSettings) = water_curve!(ws, cur, rec, R, cs)
_um_top(::Workspace, rec::SolidRecord, ::Point, R, src::TableSource) =
    isempty(rec.um) ? rec.deep[1] : table_um_top(src.ts, rec.P, rec.T, rec.db, rec.p, R)
