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
    dacc::Matrix{Float64}           # their packed fields while interpolated (field, Rw node)
    # Water: buffered records (refresh writes into the set not in use)
    la::Vector{Float64}             # activity nodes
    um1::Vector{NAMRecord}
    um2::Vector{NAMRecord}
    none::Vector{NAMRecord}         # empty: no buffered records at this P
    nola::Vector{Float64}           # empty: no activity nodes
    uacc::Matrix{Float64}           # their packed fields while interpolated (field, activity node)
    umk::Base.RefValue{Tuple{Float64,Float64,Symbol,Float64}}  # (P, T, db, basalt fraction) of ump
    ump::Base.RefValue{UMPoint}     # their cell there (a refresh changes Ru only)
    # Water: curves (a new pass never overwrites the curve in use)
    wb1::WaterBuffers
    wb2::WaterBuffers
    # Water: laws at one (P, T), kept while the point is the same
    wpPT::Base.RefValue{NTuple{2,Float64}}  # (P, T) of wp
    wp::Base.RefValue{WaterPTF}             # water_pt there
    wpm::Base.RefValue{UInt32}              # NAM slots wp holds (laws_needed)
end

function Workspace(sp::TableSpec)
    nR, nRw, na = length(sp.R), length(sp.Rw), length(sp.la)
    v(n) = Vector{Float64}(undef, n)
    return Workspace(copy(sp.R), v(nR), v(nR), v(nR), v(nR), sizehint!(Float64[], nR), sizehint!(Int[], nR),
                     copy(sp.Rw), Vector{NAMRecord}(undef, nRw), Matrix{Float64}(undef, N_DEEP, nRw),
                     copy(sp.la), Vector{NAMRecord}(undef, na), Vector{NAMRecord}(undef, na), NAMRecord[], Float64[],
                     Matrix{Float64}(undef, N_UMREC, na), Ref((NaN, NaN, :none, NaN)), Ref(UMPoint((1, 0.0, 1, 0.0, 1, 0.0))),
                     WaterBuffers(na), WaterBuffers(na), Ref((1.0, 1600.0)), Ref(water_pt(1.0, 1600.0)), Ref(NAM_ALL))
end

# --- Workspace of a source: table mode only
workspace(src::TableSource) = Workspace(src.ts.spec)
workspace(::RecordSource)   = nothing


# Record and curves in the workspace
# ======================================================================================================

# --- sb24 record of no assemblage: the deep records below the hand-over (unused there, not interpolated)
const _NAM_NONE = NAMRecord(zero(SVector{N_NAM,Float64}), zero(SVector{N_NAM,Float64}), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# --- solid_record(p, ts) into ws (same interpolation, same order of operations). Exotic material (solid_position,
#     _exo_stencil): the line's corners weighted by its share, then each one-node set's P, T corners by its weight
function solid_record!(ws::Workspace, p::Point, ts::TableSet)
    sp, cs = ts.spec, ts.spec.cs
    P, T = Float64(p.P), Float64(p.T)
    db, pb, ye = solid_position(p.solid, ts)
    st   = _exo_stencil(ts, pb, ye)
    exo  = st.on
    wl   = st.wl
    wd   = exo ? _exo_deep_weight(ts, db, st, P) : deep_weight(db, P, cs)
    deep = wd > 0                                                       # sb24 records used (above the hand-over)
    s = _sector(sp, P)
    iP, tP = _uaxis(P, sp.sectors[s][1], sp.sectors[s][2], sp.nP)
    iT, tT = _uaxis(T, sp.sectors[s][3], sp.sectors[s][4], sp.nT)
    iX, tX = _vaxis(pb, sp.X)
    f, m, D = fill!(ws.f, 0.0), fill!(ws.metal, 0.0), fill!(ws.dacc, 0.0); q = 0.0; e = 0.0
    carb = !isempty(ts.emog)
    # Each corner's columns read once, contiguously; every value sums the corners in this order
    @inbounds for (a, wa) in ((0, 1 - tX), (1, tX)), (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
        w = wa * wb * wc
        a == 0 && (q += wb * wc * ts.qfm[iT+b, iP+c, s])
        exo && (w *= wl)
        w > 0 || continue
        x, y, z = iX + a, iT + b, iP + c
        carb && (e += w * ts.emog[x, y, z, s])
        for k in eachindex(f)
            f[k] += w * ts.f[k, x, y, z, s]
        end
        for k in eachindex(m)
            m[k] += w * ts.metal[k, x, y, z, s]
        end
        deep || continue
        for j in axes(D, 2), k in axes(D, 1)
            D[k, j] += w * Float64(ts.deep[k, j, x, y, z, s])
        end
    end
    for i in 1:N_STENCIL                                                # the one-node sets (no X)
        yi = st.w[i]
        yi > 0 || continue
        E = ts.nodes[st.i[i]]
        @inbounds for (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
            w = yi * (wb * wc)
            w > 0 || continue
            y, z = iT + b, iP + c
            carb && (e += w * E.emog[1, y, z, s])
            for k in eachindex(f)
                f[k] += w * E.f[k, 1, y, z, s]
            end
            for k in eachindex(m)
                m[k] += w * E.metal[k, 1, y, z, s]
            end
            deep || continue
            for j in axes(D, 2), k in axes(D, 1)
                D[k, j] += w * Float64(E.deep[k, j, 1, y, z, s])
            end
        end
    end
    for j in eachindex(ws.deep)
        ws.deep[j] = deep ? unpack_deep(SVector{N_DEEP,Float64}(ntuple(k -> D[k, j], Val(N_DEEP)))) : _NAM_NONE
    end
    wfl  = sb24_loads!(ws.w, p.solid, ws.R)
    scan = FeScan(ws.R, ws.w, f, m, wfl, q, carb ? e : NaN)
    um   = wd < 1 ? table_um!(ws.um1, ws.uacc, ts, _um_coords(ws, sp, P, T, db, pb, cs.Rsol), st) : ws.none
    return SolidRecord(P, T, scan, ws.Rw, ws.deep, db, pb, isempty(um) ? ws.nola : ws.la, um, cs.Rsol, ye,
                       exo ? wd : NaN)
end

# --- Solid water capacity at a_H2O = 1 and Fe³⁺/ΣFe R, reading only what it needs: the two sb24 columns around R
#     (above the hand-over) and the buffered record's top node at R (below it). Same corners, order and arithmetic as
#     solid_record! → deep_record / _um_top → top_capacity, so bitwise equal to them (water_capacity)
function _top_capacity(ws::Workspace, p::Point, R, ts::TableSet)
    isnan(R) && throw(DomainError(R, "Fe³⁺/ΣFe is NaN"))                # would index past the R axes
    sp, cs = ts.spec, ts.spec.cs
    P, T = Float64(p.P), Float64(p.T)
    db, pb, ye = solid_position(p.solid, ts)
    st = _exo_stencil(ts, pb, ye)
    wd = st.on ? _exo_deep_weight(ts, db, st, P) : deep_weight(db, P, cs)
    r  = wd > 0 ? _deep_at!(ws, ts, P, T, pb, R, st) : _NAM_NONE
    um = wd < 1 ? _um_node(ts, length(sp.la), _um_coords(ws, sp, P, T, db, pb, R), st) : _NAM_NONE
    wp = _water_pt(ws, P, T, slot_mask(r) | ko_mask(r, P, T, cs) | slot_mask(um))
    Cd = wd > 0 ? deep_capacity(r, wp, 1.0, cs) : 0.0
    wd >= 1 && return max(Cd, 1e-10)
    return max((1 - wd) * max(um_capacity(um, wp, 1.0, cs), 1e-10) + wd * Cd, 1e-10)
end

# --- sb24 record at (P, T, basalt fraction pb) and Fe³⁺/ΣFe R: deep_record over solid_record!'s columns, only the one
#     or two columns around R interpolated (one contiguous pass per corner, corners summed in solid_record!'s order)
function _deep_at!(ws::Workspace, ts::TableSet, P, T, pb, R, st::ExoStencil = NOSTENCIL)
    sp, Rs = ts.spec, ts.spec.Rw
    exo, wl = st.on, st.wl
    j  = R <= Rs[1] ? 1 : R >= Rs[end] ? length(Rs) : searchsortedlast(Rs, R)
    nc = (R <= Rs[1] || R >= Rs[end]) ? 1 : 2
    s = _sector(sp, P)
    iP, tP = _uaxis(P, sp.sectors[s][1], sp.sectors[s][2], sp.nP)
    iT, tT = _uaxis(T, sp.sectors[s][3], sp.sectors[s][4], sp.nT)
    iX, tX = _vaxis(pb, sp.X)
    D = ws.dacc
    @inbounds for c in 1:nc, k in axes(D, 1)
        D[k, c] = 0.0
    end
    @inbounds for (a, wa) in ((0, 1 - tX), (1, tX)), (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
        w = wa * wb * wc
        exo && (w *= wl)
        w > 0 || continue
        x, y, z = iX + a, iT + b, iP + c
        for q in 1:nc, k in axes(D, 1)
            D[k, q] += w * Float64(ts.deep[k, j+q-1, x, y, z, s])
        end
    end
    for i in 1:N_STENCIL                                                # the one-node sets, as solid_record!
        yi = st.w[i]
        yi > 0 || continue
        E = ts.nodes[st.i[i]].deep
        @inbounds for (b, wb) in ((0, 1 - tT), (1, tT)), (c, wc) in ((0, 1 - tP), (1, tP))
            w = yi * (wb * wc)
            w > 0 || continue
            y, z = iT + b, iP + c
            for q in 1:nc, k in axes(D, 1)
                D[k, q] += w * Float64(E[k, j+q-1, 1, y, z, s])
            end
        end
    end
    col(q) = @inbounds unpack_deep(SVector{N_DEEP,Float64}(ntuple(k -> D[k, q], Val(N_DEEP))))
    nc == 1 && return col(1)
    return _mix(col(1), col(2), (R - Rs[j]) / (Rs[j+1] - Rs[j]))
end

# --- um_refresh(rec, p, R, ts) into the buffered-record set rec does not use
function um_refresh!(ws::Workspace, rec::SolidRecord, R, ts::TableSet)
    isempty(rec.um) && return rec
    Ru  = clamp(R, 0.0, 1.0)
    buf = rec.um === ws.um1 ? ws.um2 : ws.um1
    return _with_um(rec, table_um!(buf, ws.uacc, ts, _um_coords(ws, ts.spec, rec.P, rec.T, rec.db, rec.p, Ru),
                                   _exo_stencil(ts, rec.p, rec.y)), Ru)
end

# --- _um_coords with the point's cell kept while (P, T, db, basalt fraction) is the same
function _um_coords(ws::Workspace, sp::TableSpec, P, T, db::Symbol, pb, R)
    k = (Float64(P), Float64(T), db, Float64(pb))
    ws.umk[] === k || (ws.ump[] = _um_point(sp, P, T, db, pb); ws.umk[] = k)
    return merge(ws.ump[], _um_Ru(sp, R))
end

# --- fe_curve(scan) sharing the scan's loads and metal (both fixed until the next point)
fe_curve!(ws::Workspace, s::FeScan) =
    SolidFeCurve(s.w, issorted(s.f) ? s.f : isotonic!(ws.fiso, s.f, ws.pav, ws.paw), s.metal, s.w_floor, s.qfm, s.emog)

# --- water_curve(rec, R, cs) into the buffer set the curve in use (cur) does not occupy
water_curve!(ws::Workspace, cur, rec::SolidRecord, R, cs::CurveSettings) =
    water_curve!(cur !== nothing && cur.la === ws.wb1.la ? ws.wb2 : ws.wb1, rec, R, cs,
                 _water_pt(ws, rec.P, rec.T, laws_needed(rec, cs)))

# --- water_pt(P, T) holding at least the NAM slots in need: kept while (P, T) is the same, grown to the union when a
#     record needs a law not yet evaluated (each law is the same whatever the mask)
function _water_pt(ws::Workspace, P, T, need::UInt32)
    k = (Float64(P), Float64(T))
    if ws.wpPT[] === k
        need & ~ws.wpm[] == 0 && return ws.wp[]
        need |= ws.wpm[]
    end
    ws.wp[] = water_pt(P, T, need); ws.wpPT[] = k; ws.wpm[] = need
    return ws.wp[]
end

# --- The point solve's record and curve steps in the workspace (allocating methods in point_solve.jl)
_record(ws::Workspace, p::Point, src::TableSource)                    = solid_record!(ws, p, src.ts)
_refresh(ws::Workspace, rec::SolidRecord, ::Point, R, src::TableSource)  = um_refresh!(ws, rec, R, src.ts)
_fe_curve(ws::Workspace, scan::FeScan)                                = fe_curve!(ws, scan)
_water_curve(ws::Workspace, cur, rec::SolidRecord, R, cs::CurveSettings) = water_curve!(ws, cur, rec, R, cs)
_um_top(ws::Workspace, rec::SolidRecord, ::Point, R, src::TableSource) =
    isempty(rec.um) ? rec.deep[1] :
                      _um_node(src.ts, length(src.ts.spec.la), _um_coords(ws, src.ts.spec, rec.P, rec.T, rec.db, rec.p, R),
                               _exo_stencil(src.ts, rec.p, rec.y))
