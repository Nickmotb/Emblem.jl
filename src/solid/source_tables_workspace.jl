# Per-task buffers of the table-mode curve stage. Non-allocating workflow (TableSource only)
# One workspace per task, never shared.
# ======================================================================================================
# ======================================================================================================

"""
    Workspace{F}(sp::TableSpec)

Buffers of one table-mode point (record, Fe curve, water curves), sized from the table set's axes. The record
and curves built in it point at its buffers and stay valid until the next point solved with it. `F` is the number
type of the values: Float64 (`Workspace(sp)`), or a ForwardDiff dual type for differentiated solves.
"""
struct Workspace{F<:Real}
    # Redox: Fe scan and its repaired curve
    R::Vector{Float64}              # scan nodes (the set's R axis)
    w::Vector{F}                    # excess O load at the nodes [g O g⁻¹ solid]
    f::Vector{F}                    # log10 fO2 at the nodes
    metal::Vector{F}                # native Fe at the nodes [g g⁻¹ solid]
    fiso::Vector{F}                 # isotonic repair of f
    pav::Vector{F}                  # pool values of the repair
    paw::Vector{Int}                # pool widths of the repair
    # Water: sb24 records
    Rw::Vector{Float64}             # their Fe³⁺/ΣFe nodes
    deep::Vector{NAMRecord{F}}
    dacc::Matrix{F}                 # their packed fields while interpolated (field, Rw node)
    # Water: buffered records (refresh writes into the set not in use)
    la::Vector{Float64}             # activity nodes
    um1::Vector{NAMRecord{F}}
    um2::Vector{NAMRecord{F}}
    none::Vector{NAMRecord{F}}      # empty: no buffered records at this P
    nola::Vector{Float64}           # empty: no activity nodes
    uacc::Matrix{F}                 # their packed fields while interpolated (field, activity node)
    umk::Base.RefValue{Tuple{F,F,Symbol,F}}  # (P, T, db, basalt fraction) of ump
    ump::Base.RefValue{UMPoint{F}}  # their cell there (a refresh changes Ru only)
    # Water: curves (a new pass never overwrites the curve in use)
    wb1::WaterBuffers{F}
    wb2::WaterBuffers{F}
    # Water: laws at one (P, T), kept while the point is the same
    wpPT::Base.RefValue{NTuple{2,F}}    # (P, T) of wp
    wp::Base.RefValue{WaterPT{F}}       # water_pt there
    wpm::Base.RefValue{UInt32}          # NAM slots wp holds (laws_needed)
    # Slopes: a second workspace for the solve at the other temperature (made when first asked: Settings.slopes)
    spare::Base.RefValue{Union{Nothing,Workspace{F}}}
end

Workspace(sp::TableSpec) = Workspace{Float64}(sp)
function Workspace{F}(sp::TableSpec) where {F<:Real}
    nR, nRw, na = length(sp.R), length(sp.Rw), length(sp.la)
    v(n) = Vector{F}(undef, n)
    z, n = zero(F), convert(F, NaN)
    return Workspace{F}(copy(sp.R), v(nR), v(nR), v(nR), v(nR), sizehint!(F[], nR), sizehint!(Int[], nR),
                        copy(sp.Rw), Vector{NAMRecord{F}}(undef, nRw), Matrix{F}(undef, N_DEEP, nRw),
                        copy(sp.la), Vector{NAMRecord{F}}(undef, na), Vector{NAMRecord{F}}(undef, na), NAMRecord{F}[],
                        Float64[], Matrix{F}(undef, N_UMREC, na), Ref((n, n, :none, n)), Ref(UMPoint{F}((1, z, 1, z, 1, z))),
                        WaterBuffers{F}(na), WaterBuffers{F}(na), Ref((n, n)), Ref(_wp_blank(F)), Ref(UInt32(0)),
                        Ref{Union{Nothing,Workspace{F}}}(nothing))
end

# --- The spare workspace of ws (none without a workspace: the allocating path builds its curves anew)
@inline function _spare(ws::Workspace{F}, src::TableSource) where {F}
    w = ws.spare[]
    w === nothing || return w
    return ws.spare[] = Workspace{F}(src.ts.spec)
end
@inline _spare(ws, ::RecordSource) = ws

# --- Workspace of a source: table mode only
"""
    Emblem.workspace(src[, T]) -> Workspace or nothing

A fresh `Workspace` for a `TableSource` (`nothing` for other sources), for points of number type `T` (default
Float64; a ForwardDiff dual type for differentiated solves). One per task, reused across its points, makes
`solve_point`, `water_capacity` and the bulk drivers allocation-free in table mode; never share one between tasks.
"""
workspace(src::TableSource, ::Type{T} = Float64) where {T<:Real} = Workspace{_rec_type(T)}(src.ts.spec)
workspace(::RecordSource, ::Type{<:Real} = Float64) = nothing

# --- Number type of the records of a solve with inputs of type T: at least Float64 (Float32 points interpolate in
#     Float64, as the tables are); a dual type keeps its partials
_rec_type(::Type{T}) where {T<:Real} = promote_type(Float64, T)

# --- The workspace a solve with values of type T uses: ws when it holds T, else a new one (a differentiated solve
#     given a Float64 workspace: allocates). Live and custom sources: none
#     (one method, F === T folded at compile time: a diagonal Workspace{F}/Type{F} method is not reliably picked)
@inline _ws_for(ws::Workspace{F}, src::TableSource, ::Type{T}) where {F,T} = F === T ? ws : Workspace{T}(src.ts.spec)
@inline _ws_for(ws, ::RecordSource, ::Type) = ws


# Record and curves in the workspace
# ======================================================================================================

# --- sb24 record of no assemblage: the deep records below the hand-over (unused there, not interpolated)
const _NAM_NONE = NAMRecord(zero(SVector{N_NAM,Float64}), zero(SVector{N_NAM,Float64}), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# --- solid_record(p, ts) into ws (same interpolation, same order of operations). Exotic material (solid_position,
#     _exo_stencil): the line's corners weighted by its share, then each one-node set's P, T corners by its weight
function solid_record!(ws::Workspace{F}, p::Point, ts::TableSet) where {F}
    sp, cs = ts.spec, ts.spec.cs
    P, T = convert(F, p.P), convert(F, p.T)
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
    z = zero(F)
    f, m, D = fill!(ws.f, z), fill!(ws.metal, z), fill!(ws.dacc, z); q = z; e = z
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
        ws.deep[j] = deep ? unpack_deep(SVector{N_DEEP,F}(ntuple(k -> D[k, j], Val(N_DEEP)))) : _NAM_NONE
    end
    wfl  = sb24_loads!(ws.w, p.solid, ws.R)
    scan = FeScan{F}(ws.R, ws.w, f, m, wfl, q, carb ? e : convert(F, NaN))
    um   = wd < 1 ? table_um!(ws.um1, ws.uacc, ts, _um_coords(ws, sp, P, T, db, pb, cs.Rsol), st) : ws.none
    return SolidRecord{F}(P, T, scan, ws.Rw, ws.deep, db, pb, isempty(um) ? ws.nola : ws.la, um, ye,
                          exo ? wd : convert(F, NaN))
end

# --- Solid water capacity at a_H2O = 1 and Fe³⁺/ΣFe R, reading only what it needs: the two sb24 columns around R
#     (above the hand-over) and the buffered record's top node at R (below it). Same corners, order and arithmetic as
#     solid_record! → deep_record / _um_top → top_capacity, so bitwise equal to them (water_capacity)
function _top_capacity(ws::Workspace{F}, p::Point, R, ts::TableSet) where {F}
    isnan(R) && throw(DomainError(R, "Fe³⁺/ΣFe is NaN"))                # would index past the R axes
    sp, cs = ts.spec, ts.spec.cs
    P, T = convert(F, p.P), convert(F, p.T)
    db, pb, ye = solid_position(p.solid, ts)
    st = _exo_stencil(ts, pb, ye)
    wd = st.on ? _exo_deep_weight(ts, db, st, P) : deep_weight(db, P, cs)
    G  = float_type(wd, pb, R, zero(F))                                 # the records' number type
    r  = wd > 0 ? _deep_at!(ws, ts, P, T, pb, R, st) : NAMRecord{G}(_NAM_NONE)
    um = wd < 1 ? _um_node(ts, length(sp.la), _um_coords(ws, sp, P, T, db, pb, R), st) : NAMRecord{G}(_NAM_NONE)
    wp = _water_pt(ws, P, T, slot_mask(r) | ko_mask(r, P, T, cs) | slot_mask(um))
    Cd = wd > 0 ? deep_capacity(r, wp, 1.0, cs) : zero(G)
    wd >= 1 && return max(Cd, 1e-10)
    return max((1 - wd) * max(um_capacity(um, wp, 1.0, cs), 1e-10) + wd * Cd, 1e-10)
end

# --- sb24 record at (P, T, basalt fraction pb) and Fe³⁺/ΣFe R: deep_record over solid_record!'s columns, only the one
#     or two columns around R interpolated (one contiguous pass per corner, corners summed in solid_record!'s order)
function _deep_at!(ws::Workspace{F}, ts::TableSet, P, T, pb, R, st::ExoStencil = NOSTENCIL) where {F}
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
        D[k, c] = zero(F)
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
    col(q) = @inbounds unpack_deep(SVector{N_DEEP,F}(ntuple(k -> D[k, q], Val(N_DEEP))))
    nc == 1 && return NAMRecord{float_type(R, zero(F))}(col(1))
    return _mix(col(1), col(2), (R - Rs[j]) / (Rs[j+1] - Rs[j]))
end

# --- um_refresh(rec, p, R, ts) into the buffered-record set rec does not use
function um_refresh!(ws::Workspace, rec::SolidRecord, R, ts::TableSet)
    isempty(rec.um) && return rec
    Ru  = clamp(R, 0.0, 1.0)
    buf = rec.um === ws.um1 ? ws.um2 : ws.um1
    return _with_um(rec, table_um!(buf, ws.uacc, ts, _um_coords(ws, ts.spec, rec.P, rec.T, rec.db, rec.p, Ru),
                                   _exo_stencil(ts, rec.p, rec.y)))
end

# --- _um_coords with the point's cell kept while (P, T, db, basalt fraction) is the same
function _um_coords(ws::Workspace{F}, sp::TableSpec, P, T, db::Symbol, pb, R) where {F}
    k = (convert(F, P), convert(F, T), db, convert(F, pb))              # a dual key compares its partials too
    ws.umk[] === k || (ws.ump[] = _um_point(sp, k[1], k[2], db, k[4]); ws.umk[] = k)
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
function _water_pt(ws::Workspace{F}, P, T, need::UInt32) where {F}
    k = (convert(F, P), convert(F, T))
    if ws.wpPT[] === k
        need & ~ws.wpm[] == 0 && return ws.wp[]
        need |= ws.wpm[]
    end
    ws.wp[] = water_pt(k[1], k[2], need); ws.wpPT[] = k; ws.wpm[] = need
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
