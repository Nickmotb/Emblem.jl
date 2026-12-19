# GPU bulk solves, the curve stage on the device: what _stage! (gpu_stage.jl) builds per point on the host, built in a
# kernel from the table set's arrays on the device. Generic code: it runs in the kernels, and on the host in tests.
#   - Curve stage (_slot_prepare!): the point's place in the set (exotic slices included), P-T constants, Fe curve,
#     water curve. A cold slot's water curve starts at Rsol, as in the CPU solve (the host stage starts at an estimate).
#   - Consistency passes (_slot_again!): the CPU's decision after each solve; the slots that go again get their water
#     curve at the root's Fe³⁺/ΣFe. With them the device gives the CPU's answer.
#   - Solubility at the root (_slot_capacity).
# Records, laws and every Fe³⁺/ΣFe are in Float64 whatever the batch's precision: backends with Float64 only.
# ======================================================================================================
# ======================================================================================================


# The table set on the device
# ======================================================================================================

"""
    DeviceTables

A table set's arrays where the kernels read them (device arrays; the host's own in tests), with what the curve stage
derives from the axes once: the activities of the nodes and their powers, and the NAM laws each table node weighs.
"""
struct DeviceTables{A5,B5,A3,D6,U6,A4,V,A2,MD,MU}
    f::A5                           # log10 fO2 (R, X, T, P, sector)
    metal::B5                       # metal mass fraction (R, X, T, P, sector)
    qfm::A3                         # log10 fO2 of QFM (T, P, sector)
    deep::D6                        # packed sb24 records (field, Rw, X, T, P, sector)
    um::U6                          # packed buffered records (field, Ru, a, X, T, P)
    emog::A4                        # carbonate-graphite buffer (X, T, P, sector); one element without the carb table
    X::V                            # basalt fractions
    R::V                            # Fe scan nodes
    Rw::V                           # Fe³⁺/ΣFe of the sb24 records
    la::V                           # ln a_H2O nodes
    ea::V                           # a_H2O at the nodes
    Ru::V                           # Fe³⁺/ΣFe of the buffered records
    an::A2                          # a .^ NAM_N at the nodes (slot, node)
    # NAM slots each table node weighs (_law_masks): sb24 nodes (Rw, X, T, P, sector), with NAM_DHMS where the node
    # has MSH-type phases; buffered nodes at any activity (Ru, X, T, P)
    dmask::MD
    umask::MU
    # The set's one-node sets (exotic slices, then their edge slices: TableSet.nodes), stacked on a last axis,
    # without X (one element each in a set without slices)
    nf::A5                          # (R, T, P, sector, node)
    nmetal::B5                      # (R, T, P, sector, node)
    ndeep::D6                       # (field, Rw, T, P, sector, node)
    num::U6                         # (field, Ru, a, T, P, node)
    nemog::A4                       # (T, P, sector, node)
    ndmask::MD                      # (Rw, T, P, sector, node)
    numask::MU                      # (Ru, T, P, node)
end
Adapt.@adapt_structure DeviceTables

# --- One-node sets a table set can hold: its exotic slices and their edge slices
const MAX_NODES = MAX_EXOTIC * (1 + 2MAX_EDGES)

"""
    ExoNumbers

The exotic slices of a table set as the curve stage reads them in a kernel (isbits): their compositions, the edge
levels of each with the one-node sets on the two edges (indices into `TableSet.nodes`), each one-node set's database.
"""
struct ExoNumbers
    K::Int                                                  # loaded slices
    comp::NTuple{MAX_EXOTIC,SVector{N_OXIDES,Float64}}      # their compositions
    nt::NTuple{MAX_EXOTIC,Int}                              # edge levels of each
    t::NTuple{MAX_EXOTIC,NTuple{MAX_EDGES,Float64}}         # the levels, increasing
    a::NTuple{MAX_EXOTIC,NTuple{MAX_EDGES,Int}}             # em0-edge sets at the levels
    b::NTuple{MAX_EXOTIC,NTuple{MAX_EDGES,Int}}             # em1-edge sets
    mbe::NTuple{MAX_NODES,Bool}                             # one-node sets on mbe
end

function ExoNumbers(ts::TableSet)
    K  = length(ts.exotic)
    z  = zero(SVector{N_OXIDES,Float64})
    ed = k -> k <= length(ts.edges) ? ts.edges[k] : ExoEdges()
    pad(v, x) = ntuple(i -> i <= length(v) ? v[i] : x, Val(MAX_EDGES))
    return ExoNumbers(K, ntuple(k -> k <= K ? _slice_comp(ts.exotic[k]) : z, Val(MAX_EXOTIC)),
                      ntuple(k -> length(ed(k).t), Val(MAX_EXOTIC)), ntuple(k -> pad(ed(k).t, 0.0), Val(MAX_EXOTIC)),
                      ntuple(k -> pad(ed(k).a, 0), Val(MAX_EXOTIC)), ntuple(k -> pad(ed(k).b, 0), Val(MAX_EXOTIC)),
                      ntuple(i -> i <= length(ts.nodes) && ts.nodes[i].spec.cs.um_db === :mbe, Val(MAX_NODES)))
end

"""
    CurveNumbers

The numbers of a table set and its settings the curve stage reads in a kernel (isbits).
"""
struct CurveNumbers
    # Grids (TableSpec)
    sectors::NTuple{3,NTuple{4,Float64}}
    nP::Int
    nT::Int
    um::NTuple{4,Float64}           # UM grid
    xume::NTuple{2,Int}             # X nodes of the buffered records on ume ((0, 0): none)
    xmbe::NTuple{2,Int}             # and on mbe
    # Curve settings (CurveSettings, same names)
    umdb::Int8                      # upper-mantle database: 0 auto, 1 ume, 2 mbe
    pmbe::Float64
    Rsol::Float64
    R_consistent::Bool
    R_tol::Float64
    R_maxpass::Int
    R_skip::Float64
    Phand::NTuple{2,Float64}
    Pmbe::NTuple{2,Float64}
    alpv::Bool
    dhms::Bool
    dhms_breaks::Bool
    dhms_ramp::Float64
    PDmax::Float64
    PHmax::Float64
    TDmax::Float64
    Thyd_max::Float64
    Thyd_ramp::Float64
    # The set
    em0::SVector{N_OXIDES,Float64}  # line end-members (line_endmembers)
    em1::SVector{N_OXIDES,Float64}
    span_tol::Float64
    carb::Bool                      # the set has the carbonate-graphite table
    exo::ExoNumbers                 # its exotic slices
end

function CurveNumbers(ts::TableSet)
    sp, cs = ts.spec, ts.spec.cs
    cs.um_db in (:auto, :ume, :mbe) || throw(ArgumentError("um_db must be :auto, :ume or :mbe, got :$(cs.um_db)"))
    on(db) = x -> (cs.um_db === :auto ? (x >= cs.pmbe ? :mbe : :ume) : cs.um_db) === db
    xr(db) = (lo = findfirst(on(db), sp.X); lo === nothing ? (0, 0) : (lo, findlast(on(db), sp.X)::Int))
    umdb   = Int8(cs.um_db === :auto ? 0 : cs.um_db === :ume ? 1 : 2)
    H, B   = line_endmembers(cs)
    return CurveNumbers(sp.sectors, sp.nP, sp.nT, sp.um, xr(:ume), xr(:mbe),
                        umdb, cs.pmbe, cs.Rsol, cs.R_consistent, cs.R_tol, cs.R_maxpass, cs.R_skip,
                        cs.Phand, cs.Pmbe, cs.alpv, cs.dhms, cs.dhms_breaks, cs.dhms_ramp,
                        cs.PDmax, cs.PHmax, cs.TDmax, cs.Thyd_max, cs.Thyd_ramp,
                        H, B, ts.span_tol, !isempty(ts.emog), ExoNumbers(ts))
end

# --- Switch (tests and timings): false keeps the curve stage on the host
const DEVICE_STAGE = Ref(true)

# --- Whether the curve stage of a set can run on a device: the curve's nodes those of the records, its one-node sets
#     (exotic and edge slices) within the fixed counts and on the set's axes
device_stage(ts::TableSet) =
    ts.spec.la == ts.spec.cs.la && length(ts.exotic) <= MAX_EXOTIC && length(ts.nodes) <= MAX_NODES &&
    all(e -> length(e.t) <= MAX_EDGES, ts.edges) &&
    all(e -> size(e.f) == (size(ts.f, 1), 1, size(ts.f, 3), size(ts.f, 4), size(ts.f, 5)) && size(e.um, 4) == 1 &&
             isempty(e.emog) == isempty(ts.emog), ts.nodes)

"""
    device_tables(ts::TableSet, put = identity) -> DeviceTables

The set's arrays through `put` (a device upload; `identity`: the host's arrays).
"""
function device_tables(ts::TableSet, put::P = identity) where {P}
    device_stage(ts) || throw(ArgumentError("the curve stage on a device cannot take this table set (device_stage)"))
    sp, nd = ts.spec, ts.nodes
    la     = sp.la
    an     = [(exp(la[k]) .^ NAM_N)[q] for q in 1:N_NAM, k in eachindex(la)]
    dm, um = _law_masks(ts)
    nm     = map(_law_masks, nd)
    carb   = !isempty(ts.emog)
    none   = zeros(1, 1, 1, 1)                                  # no carbonate-graphite table: one element
    nodes(field, x, like) = put(_node_stack(map(field, nd), x, like))
    return DeviceTables(put(ts.f), put(ts.metal), put(ts.qfm), put(ts.deep), put(ts.um), put(carb ? ts.emog : none),
                        put(sp.X), put(sp.R), put(sp.Rw), put(la), put(exp.(la)), put(sp.Ru), put(an), put(dm), put(um),
                        nodes(e -> e.f, 2, ts.f), nodes(e -> e.metal, 2, ts.metal), nodes(e -> e.deep, 3, ts.deep),
                        nodes(e -> e.um, 4, ts.um), carb ? nodes(e -> e.emog, 1, ts.emog) : put(none),
                        put(_node_stack(map(first, nm), 2, dm)), put(_node_stack(map(last, nm), 2, um)))
end

# --- The arrays A of the one-node sets without their X dimension x (one node), stacked on a last axis; like: an
#     array of the line set of the same kind (no one-node set: one element of its type)
function _node_stack(A, x::Int, like::AbstractArray{E,N}) where {E,N}
    isempty(A) && return zeros(E, ntuple(_ -> 1, Val(N)))
    return stack([dropdims(a; dims = x) for a in A])
end

# --- NAM slots each table node weighs (slot_mask of its record; the buffered records: at any activity node), with
#     NAM_DHMS on the sb24 nodes holding MSH-type phases (ko_mask's condition on the record). A record interpolated
#     between nodes weighs no slot outside the union of its corners'
function _law_masks(ts::TableSet)
    D, U = ts.deep, ts.um
    dm = Array{UInt32}(undef, size(D)[2:end])
    Threads.@threads for I in CartesianIndices(dm)
        m = UInt32(0)
        @inbounds for q in 1:N_NAM
            (D[q, I] != 0 || D[N_NAM+q, I] != 0) && (m |= nam_bit(q))
        end
        @inbounds D[2N_NAM+5, I] != 0 && (m |= NAM_DHMS)
        dm[I] = m
    end
    um = Array{UInt32}(undef, size(U, 2), size(U, 4), size(U, 5), size(U, 6))
    Threads.@threads for I in CartesianIndices(um)
        m = UInt32(0)
        @inbounds for ia in axes(U, 3), q in 1:N_NAM
            U[q, I[1], ia, I[2], I[3], I[4]] != 0 && (m |= nam_bit(q))
        end
        um[I] = m
    end
    return dm, um
end


# The solid's position in the set (solid_position and the exotic stencil of source_tables.jl, on the set's numbers)
# ======================================================================================================

# --- Upper-mantle database at basalt fraction p (_um_db), as a flag
@inline _on_mbe(p, cn::CurveNumbers) = cn.umdb == 0 ? p >= cn.pmbe : cn.umdb == 2

# --- _exotic_fractions on the set's numbers: the solid's fractions in the slices (least squares, non-negative)
@inline function _exotic_fractions(w::SVector{N_OXIDES,Float64}, H0, B0, en::ExoNumbers)
    H, B = H0 / sum(H0), B0 / sum(B0)
    K   = en.K
    z0  = zero(SVector{N_OXIDES,Float64})
    C   = (B - H, ntuple(j -> j <= K ? en.comp[j] - H : z0, Val(MAX_EXOTIC))...)
    d   = w - H
    act = ntuple(j -> j <= K, Val(MAX_EXOTIC))
    ye  = NOEXO
    for _ in 0:K
        ye = _exo_take(act, _exo_solve(C, d, act))
        _exo_dropping(act, ye) || break
        act = _exo_keep(act, ye)
    end
    return _exo_final(act, ye)
end

# --- Where the solid w sits in the set (solid_position): on mbe, its basalt fraction, its fractions in the slices,
#     and whether the set cannot hold it (the host's throw)
@inline function _slot_position(w::SVector{N_OXIDES,Float64}, cn::CurveNumbers)
    en = cn.exo
    H, B = cn.em0, cn.em1
    ye = en.K == 0 ? NOEXO : _exotic_fractions(w, H, B, en)
    s  = sum(ye)
    if s == 0                                                   # the line alone
        p, r = basalt_fraction(w, (H, B))
        return _on_mbe(p, cn), p, NOEXO, !(r <= cn.span_tol)
    end
    d = w
    for j in 1:en.K
        d = d - ye[j] * en.comp[j]
    end
    if s >= 1 - EXO_TOL                                         # no line material
        r = sqrt(sum(abs2, d))
        return cn.umdb == 2, 0.0, ye ./ s, !(r <= cn.span_tol)
    end
    l = max.(d, 0.0)
    p, _ = basalt_fraction(l ./ sum(l), (H, B))
    r = sqrt(sum(abs2, d - (1 - s) * (H + p * (B - H))))
    return _on_mbe(p, cn), p, ye, !(r <= cn.span_tol)
end

# --- _exo_stencil on the set's numbers: the line point's weight and the one-node sets read, with their weights
@inline function _exo_stencil(en::ExoNumbers, cn::CurveNumbers, x, ye::NTuple{MAX_EXOTIC,Float64})
    ye === NOEXO && return NOSTENCIL
    K, z = en.K, 0.0
    if !any(ntuple(k -> k <= K && ye[k] > 0 && en.nt[k] > 0, Val(MAX_EXOTIC)))       # no edges: the slices themselves
        return ExoStencil{Float64}(true, _line_weight(ye),
                                   ntuple(m -> m <= MAX_EXOTIC && m <= K ? m : 0, Val(N_STENCIL)),
                                   ntuple(m -> m <= MAX_EXOTIC && m <= K ? ye[m] : z, Val(N_STENCIL)))
    end
    Y  = sum(ye)
    Yc = Y >= 1 - EXO_TOL ? one(Y) : Y
    xm = x * sum(cn.em1) / ((1 - x) * sum(cn.em0) + x * sum(cn.em1))
    parts = ntuple(k -> _exo_part(en, k, xm, ye, Y, Yc, z), Val(MAX_EXOTIC))
    i = ntuple(m -> parts[(m - 1) >> 2 + 1][2][(m - 1) & 3 + 1], Val(N_STENCIL))
    w = ntuple(m -> parts[(m - 1) >> 2 + 1][3][(m - 1) & 3 + 1], Val(N_STENCIL))
    return ExoStencil{Float64}(true, Yc >= 1 ? z : sum(q -> q[1], parts), i, w)
end

# --- Slice k's part of the stencil (_exo_part): (line weight, 4 node indices, their weights)
@inline function _exo_part(en::ExoNumbers, k, x, ye, Y, Yc, z)
    (k <= en.K && ye[k] > 0) || return z, (0, 0, 0, 0), (z, z, z, z)
    α = ye[k] / Y
    n = en.nt[k]
    n == 0 && return α * (1 - Yc), (k, 0, 0, 0), (α * Yc, z, z, z)
    t, a, b = en.t[k], en.a[k], en.b[k]
    j = 0                                                       # searchsortedlast(t[1:n], Yc)
    while j < n && t[j+1] <= Yc
        j += 1
    end
    lo = j == 0 ? 0.0 : t[j]
    hi = j == n ? 1.0 : t[j+1]
    f  = (Yc - lo) / (hi - lo)
    wb, wt = α * (1 - f), α * f
    i1, w1, i2, w2 = j == 0 ? (0, z, 0, z) : (a[j], wb * (1 - x), b[j], wb * x)
    i3, w3, i4, w4 = j == n ? (k, wt, 0, z) : (a[j+1], wt * (1 - x), b[j+1], wt * x)
    return (j == 0 ? wb : z), (i1, i2, i3, i4), (w1, w2, w3, w4)
end

# --- sb24 weight of a mixture at P (_exo_deep_weight)
@inline function _exo_deep_weight(cn::CurveNumbers, mbe::Bool, st::ExoStencil, P)
    w = st.wl * deep_weight(mbe, P, cn)
    for m in 1:N_STENCIL
        st.w[m] > 0 && (w += st.w[m] * deep_weight(cn.exo.mbe[st.i[m]], P, cn))
    end
    return clamp(w, 0.0, 1.0)
end


# A slot's place on the grids
# ======================================================================================================

# --- Slot states the curve stage leaves: built (inside the grid, or at its edge), left to the CPU (a composition the
#     set does not hold: the CPU solve reports it), failed on the host before the launch
const SLOT_OK, SLOT_EDGE, SLOT_CPU, SLOT_OFF = Int8(0), Int8(1), Int8(2), Int8(3)

# --- Weight of the sb24 capacity against the buffered one (deep_weight, the database as a flag)
@inline function deep_weight(mbe::Bool, P, cn::CurveNumbers)
    lo, hi = mbe ? cn.Pmbe : cn.Phand
    return clamp((P - lo) / (hi - lo), 0.0, 1.0)
end

# --- Where the point p lies: its (P, T) on the grid (T raised to the sector's lowest: _T_floor), basalt fraction,
#     database and exotic stencil (solid_position, _exo_stencil), hand-over weight, cells and weights in the sb24
#     sector and the UM grid, whether outside the grid, and whether the set cannot hold it (the host's throws)
@inline function _slot_place(p::Point{F}, cn::CurveNumbers, tb::DeviceTables) where {F}
    P   = Float64(p.P)
    s   = P < cn.sectors[2][1] ? 1 : P < cn.sectors[3][1] ? 2 : 3
    sec = cn.sectors[s]
    Tl  = convert(F, sec[3])
    low = !(p.T >= Tl)
    Tp  = low ? Tl : p.T
    T   = Float64(Tp)
    mbe, pb, ye, off = _slot_position(SVector{N_OXIDES,Float64}(p.solid.w), cn)
    st  = _exo_stencil(cn.exo, cn, pb, ye)
    wd  = st.on ? _exo_deep_weight(cn, mbe, st, P) : deep_weight(mbe, P, cn)
    iP, tP = _uaxis(P, sec[1], sec[2], cn.nP)
    iT, tT = _uaxis(T, sec[3], sec[4], cn.nT)
    iX, tX = _vaxis(pb, tb.X)
    x0, x1 = mbe ? cn.xmbe : cn.xume
    uP, vP = _uaxis(P, cn.um[1], cn.um[2], cn.nP)
    uT, vT = _uaxis(T, cn.um[3], cn.um[4], cn.nT)
    uX, vX = x0 == x1 ? (x0, 0.0) : _vaxis_in(pb, tb.X, x0, x1)
    out = !(cn.sectors[1][1] <= P <= cn.sectors[3][2] && sec[3] <= T <= sec[4])
    wd < 1 && (out |= !(cn.um[1] <= P <= cn.um[2] && cn.um[3] <= T <= cn.um[4]))
    bad = off || (wd < 1 && x0 == 0)
    return (P = P, T = T, Tp = Tp, low = low, s = s, wd = wd, iP = iP, tP = tP, iT = iT, tT = tT, iX = iX, tX = tX,
            uP = uP, vP = vP, uT = uT, vT = vT, uX = uX, vX = vX, out = out | low, bad = bad, st = st)
end

# --- _vaxis on the nodes x0:x1 of v (the index in v)
@inline function _vaxis_in(x, v, x0, x1)
    @inbounds begin
        x <= v[x0] && return x0, 0.0
        x >= v[x1] && return x1 - 1, 1.0
        i = x0
        while i < x1 - 1 && v[i+1] <= x
            i += 1
        end
        return i, (x - v[i]) / (v[i+1] - v[i])
    end
end

# --- Weight of corner (a, b, c) of a cell (0: the lower node)
@inline _corner(a, b, c, tX, tT, tP) = (a == 0 ? 1 - tX : tX) * (b == 0 ? 1 - tT : tT) * (c == 0 ? 1 - tP : tP)

# --- The point in the kernel precision (as _to: compositions normalised in their own precision, then converted)
@inline _comp_to(::Type{T}, c::Composition) where {T} =
    Composition{T}(Val(:unchecked), SVector{N_OXIDES,T}(c.w ./ sum(c.w)))
@inline _point_to(::Type{T}, p::Point, Tp) where {T} =
    Point{T}(Val(:unchecked), convert(T, p.P), convert(T, Tp), convert(T, p.phi), convert(T, p.Oex), convert(T, p.C),
             convert(T, p.H), _comp_to(T, p.solid), _comp_to(T, p.melt))


# Fe curve
# ======================================================================================================

# --- Weight of corner (b, c) of a one-node set's (T, P) cell
@inline _corner2(b, c, tT, tP) = (b == 0 ? 1 - tT : tT) * (c == 0 ? 1 - tP : tP)

# --- log10 fO2 and metal rows of slot k (solid_record!'s interpolation: each value sums the corners in its order:
#     the line's, by the line's share with exotic material, then each one-node set's of the stencil); QFM and the
#     carbonate-graphite buffer there
@inline function _fe_rows!(Fv, M, k, tb::DeviceTables, pl, carb::Bool)
    s, iX, iT, iP, tX, tT, tP = pl.s, pl.iX, pl.iT, pl.iP, pl.tX, pl.tT, pl.tP
    st = pl.st; exo = st.on; wl = st.wl
    q = 0.0; e = 0.0
    @inbounds for a in 0:1, b in 0:1, c in 0:1
        a == 0 && (q += _corner2(b, c, tT, tP) * tb.qfm[iT+b, iP+c, s])
        w = _corner(a, b, c, tX, tT, tP)
        exo && (w *= wl)
        w > 0 || continue
        carb && (e += w * tb.emog[iX+a, iT+b, iP+c, s])
    end
    if exo && carb
        @inbounds for i in 1:N_STENCIL
            yi = st.w[i]
            yi > 0 || continue
            nd = st.i[i]
            for b in 0:1, c in 0:1
                w = yi * _corner2(b, c, tT, tP)
                w > 0 && (e += w * tb.nemog[iT+b, iP+c, s, nd])
            end
        end
    end
    @inbounds for r in axes(Fv, 2)
        f = 0.0; m = 0.0
        for a in 0:1, b in 0:1, c in 0:1
            w = _corner(a, b, c, tX, tT, tP)
            exo && (w *= wl)
            w > 0 || continue
            f += w * tb.f[r, iX+a, iT+b, iP+c, s]
            m += w * tb.metal[r, iX+a, iT+b, iP+c, s]
        end
        if exo
            for i in 1:N_STENCIL
                yi = st.w[i]
                yi > 0 || continue
                nd = st.i[i]
                for b in 0:1, c in 0:1
                    w = yi * _corner2(b, c, tT, tP)
                    w > 0 || continue
                    f += w * tb.nf[r, iT+b, iP+c, s, nd]
                    m += w * tb.nmetal[r, iT+b, iP+c, s, nd]
                end
            end
        end
        Fv[k, r] = f; M[k, r] = m
    end
    return q, e
end

# --- Whether row k of A never decreases (a Fe curve needing no repair)
@inline function _row_sorted(A, k)
    @inbounds for r in 2:size(A, 2)
        A[k, r-1] <= A[k, r] || return false
    end
    return true
end

# --- isotonic! on the row y in place; w: the pool widths (a row of the same length)
@inline function _isotonic_row!(y, w)
    n = length(y); len = 0
    @inbounds for i in 1:n
        yi = y[i]; len += 1; y[len] = yi; w[len] = 1
        while len > 1 && y[len-1] > y[len]
            nw = w[len-1] + w[len]
            nv = (w[len-1] * y[len-1] + w[len] * y[len]) / nw
            len -= 1; y[len] = nv; w[len] = nw
        end
    end
    k = n
    @inbounds for j in len:-1:1                     # pool j fills places ≥ j: the pools below it are still whole
        vj = y[j]; wj = w[j]
        for _ in 1:wj
            y[k] = vj; k -= 1
        end
    end
    if n > 1
        @inbounds span = max(y[n] - y[1], 1.0)
        @inbounds for i in 1:n
            y[i] += 1e-6span * (i - 1) / (n - 1)
        end
    end
    return y
end

# --- Solid Fe³⁺/ΣFe where the water curve of a cold slot is first built, as the CPU solve: Rsol (the passes after
#     the solve move it: _slot_again!); at an imposed fO2, there (exact; Rsol within R_tol, as solve_at_fO2).
#     Rax: the scan nodes
@inline function _slot_R0(p::Point, pc, s::Settings, cn::CurveNumbers, Rax, fe::SolidFeCurve, fix::Fix)
    fO2_fixed(fix) || return cn.Rsol
    f  = convert(float_type(p.P, p.Oex, pc.lnK[1], fix.logfO2), fix.logfO2)
    Rn = Float64(solid_R(Rax, fe.w, SolidIronTerm(p, pc, s, fe), f))
    return cn.R_consistent && abs(Rn - cn.Rsol) > cn.R_tol ? Rn : cn.Rsol
end

# --- Solid Fe³⁺/ΣFe of slot k at log10 fO2 f, on the Fe curve's Float64 rows (sc: the row's last place holds the
#     all-metal load); p: the point on the grid, pc: its constants (any precision: the iron term reads none)
@inline function _slot_root_R(k, wk, sc, p::Point, pc, s::Settings, f, tb::DeviceTables)
    fe = @inbounds SolidFeCurve(view(wk.W, k, :), view(wk.Fv, k, :), view(wk.M, k, :), sc[k, size(sc, 2)])
    return Float64(solid_R(tb.R, fe.w, SolidIronTerm(p, pc, s, fe), convert(Float64, f)))
end


# Records
# ======================================================================================================

# --- sb24 record at node j of the Rw axis (solid_record!'s sums), and the laws its corners weigh
@inline function _deep_col(tb::DeviceTables, j, pl)
    s, iX, iT, iP = pl.s, pl.iX, pl.iT, pl.iP
    st = pl.st; exo = st.on
    v = zero(SVector{N_DEEP,Float64}); m = UInt32(0)
    @inbounds for a in 0:1, b in 0:1, c in 0:1
        w = _corner(a, b, c, pl.tX, pl.tT, pl.tP)
        exo && (w *= st.wl)
        w > 0 || continue
        x, y, z = iX + a, iT + b, iP + c
        v += w * SVector{N_DEEP,Float64}(ntuple(q -> Float64(tb.deep[q, j, x, y, z, s]), Val(N_DEEP)))
        m |= tb.dmask[j, x, y, z, s]
    end
    if exo                                                              # the one-node sets, as solid_record!
        @inbounds for i in 1:N_STENCIL
            yi = st.w[i]
            yi > 0 || continue
            nd = st.i[i]
            for b in 0:1, c in 0:1
                w = yi * _corner2(b, c, pl.tT, pl.tP)
                w > 0 || continue
                y, z = iT + b, iP + c
                v += w * SVector{N_DEEP,Float64}(ntuple(q -> Float64(tb.ndeep[q, j, y, z, s, nd]), Val(N_DEEP)))
                m |= tb.ndmask[j, y, z, s, nd]
            end
        end
    end
    return unpack_deep(v), m
end

# --- sb24 record at Fe³⁺/ΣFe R (deep_record), its laws; with the K&O partner laws where a DHMS can form (ko_mask)
@inline function _deep_at(tb::DeviceTables, pl, R, cn::CurveNumbers)
    Rs = tb.Rw; n = length(Rs)
    r, m = @inbounds if R <= Rs[1]
        _deep_col(tb, 1, pl)
    elseif R >= Rs[n]
        _deep_col(tb, n, pl)
    else
        j = 1
        while j < n - 1 && Rs[j+1] <= R
            j += 1
        end
        (a, ma), (b, mb) = _deep_col(tb, j, pl), _deep_col(tb, j + 1, pl)
        _mix(a, b, (R - Rs[j]) / (Rs[j+1] - Rs[j])), ma | mb
    end
    ko = (m & NAM_DHMS) != 0 && cn.dhms && pl.P <= cn.PHmax && pl.T <= cn.TDmax
    return r, ko ? (m | KO_PARTNER_MASK) : (m & ~NAM_DHMS)
end

# --- Cell of the buffered records at Fe³⁺/ΣFe R (_um_coords), with the point's exotic stencil
@inline function _um_cell(tb::DeviceTables, pl, R)
    iR, tR = _vaxis(clamp(R, 0.0, 1.0), tb.Ru)
    return (iR = iR, tR = tR, iX = pl.uX, tX = pl.vX, iT = pl.uT, tT = pl.vT, iP = pl.uP, tP = pl.vP, st = pl.st)
end

# --- Weight of corner (r, b, d) of a one-node set's (Ru, T, P) cell
@inline _um_w3(r, b, d, c) = (r == 0 ? 1 - c.tR : c.tR) * (b == 0 ? 1 - c.tT : c.tT) * (d == 0 ? 1 - c.tP : c.tP)

@inline _um_w(r, a, b, d, c) = (r == 0 ? 1 - c.tR : c.tR) * (a == 0 ? 1 - c.tX : c.tX) * (b == 0 ? 1 - c.tT : c.tT) *
                               (d == 0 ? 1 - c.tP : c.tP)

# --- Buffered record at activity node ia of the cell c (_um_node)
@inline function _um_rec(tb::DeviceTables, ia, c)
    st = c.st
    v  = zero(SVector{N_UMREC,Float64})
    @inbounds for r in 0:1, a in 0:1, b in 0:1, d in 0:1
        w = _um_w(r, a, b, d, c) * st.wl
        w > 0 && (v += w * _um_col(tb.um, c.iR + r, ia, c.iX + a, c.iT + b, c.iP + d))
    end
    if st.on
        @inbounds for m in 1:N_STENCIL
            yj = st.w[m]
            yj > 0 || continue
            nd = st.i[m]
            for r in 0:1, b in 0:1, d in 0:1
                w = yj * _um_w3(r, b, d, c)
                w > 0 && (v += w * _um_col(tb.num, c.iR + r, ia, c.iT + b, c.iP + d, nd))
            end
        end
    end
    return unpack_um(v)
end

# --- The laws the buffered records of the cell weigh
@inline function _um_laws(tb::DeviceTables, c)
    st = c.st
    m  = UInt32(0)
    @inbounds for r in 0:1, a in 0:1, b in 0:1, d in 0:1
        _um_w(r, a, b, d, c) * st.wl > 0 && (m |= tb.umask[c.iR+r, c.iX+a, c.iT+b, c.iP+d])
    end
    if st.on
        @inbounds for q in 1:N_STENCIL
            yj = st.w[q]
            yj > 0 || continue
            nd = st.i[q]
            for r in 0:1, b in 0:1, d in 0:1
                yj * _um_w3(r, b, d, c) > 0 && (m |= tb.numask[c.iR+r, c.iT+b, c.iP+d, nd])
            end
        end
    end
    return m
end

@inline _node_powers(tb::DeviceTables, j) = SVector{N_NAM,Float64}(ntuple(q -> @inbounds(tb.an[q, j]), Val(N_NAM)))


# Water curve
# ======================================================================================================

# --- The record's MSH system along the curve, without buffers. Each pair of K&O phases that can hold the record's MgO
#     and SiO2 has Σ n G = A − H μ, a line in μ_H2O; the stable pair is the lowest line, so along the curve it follows
#     the lines' lower envelope and changes at its breakpoints (msh_envelope!). A line here: the pair, its moles as
#     msh_min returns them, A and H (msh_pairs!, _msh_lines!: their arithmetic); noD: no phase D (above PDmax)
const _MSH_NONE = (i = 0, j = 0, ni = 0.0, nj = 0.0, A = 0.0, H = 0.0)

@inline _line_pair(e) = (e.i, e.j, e.ni, e.nj)
@inline _line_key(e)  = _dhms_key(_line_pair(e))

@inline function _msh_line(i, j, r::NAMRecord, wp::WaterPT, noD::Bool)
    @inbounds begin
        mi, si, mj, sj = KO17[i].m, KO17[i].s, KO17[j].m, KO17[j].s
        det = mi * sj - mj * si
        abs(det) < 1e-12 && return false, _MSH_NONE
        ni = (r.nM * sj - r.nS * mj) / det
        nj = (mi * r.nS - si * r.nM) / det
        (ni < -1e-12 || nj < -1e-12) && return false, _MSH_NONE
        Gi, hi = i == 4 && noD ? (1e12, 0.0) : (wp.G[i], KO17[i].h)
        Gj, hj = j == 4 && noD ? (1e12, 0.0) : (wp.G[j], KO17[j].h)
        return true, (i = i, j = j, ni = max(ni, 0.0), nj = max(nj, 0.0), A = ni * Gi + nj * Gj, H = ni * hi + nj * hj)
    end
end

# --- The envelope's line at μ: the stable pair there (of equal lines the one holding less water, stable below μ)
@inline function _msh_at(r::NAMRecord, wp::WaterPT, μ, noD::Bool)
    e, g = _MSH_NONE, Inf
    for i in 1:17, j in i+1:17
        ok, c = _msh_line(i, j, r, wp, noD)
        ok || continue
        gc = c.A - c.H * μ
        (gc < g || (gc == g && c.H < e.H)) && ((e, g) = (c, gc))
    end
    return e
end

# --- The envelope below μ, where the line e is stable: the line that takes over and its crossing with e, the next
#     breakpoint (−Inf: none). Of the lines holding less water than e, the one crossing it highest below μ; of equal
#     crossings the one holding less water (msh_envelope!'s step, walked from the top)
@inline function _msh_below(e, r::NAMRecord, wp::WaterPT, μ, noD::Bool)
    d, x = e, -Inf
    for i in 1:17, j in i+1:17
        ok, c = _msh_line(i, j, r, wp, noD)
        (ok && c.H < e.H) || continue
        y = (c.A - e.A) / (c.H - e.H)
        (y < μ && (y > x || (y == x && c.H < d.H))) && ((d, x) = (c, y))
    end
    return d, x
end

# --- ln a_H2O of the DHMS pair change between two nodes lo, hi (pairs klo, khi): the envelope's crossing b where it
#     is the interval's one change and the minimiser gives the two pairs 1e-11 either side; else (nearly parallel
#     lines, several changes) bisection on the pair (_dhms_breaks!)
@inline function _dhms_break(b, one::Bool, klo, khi, lo, hi, r::NAMRecord, wp::WaterPT, cn::CurveNumbers)
    key(l) = _dhms_key(_msh_pair(r, wp, exp(l), cn))
    one && key(b - 1e-11) == klo && key(b + 1e-11) == khi && return b
    for _ in 1:50
        mid = (lo + hi) / 2
        key(mid) == klo ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# --- Capacity at ln a_H2O l before the monotone pass (water_curve!'s node): a settings node j (base), or a ramp node
#     above node j. sc: the ln buffered capacities on the settings nodes; pair: the stable MSH pair there (without a
#     DHMS in it the capacity is the NAM one)
@inline function _water_node(sc, k, l, j, base::Bool, r::NAMRecord, wp::WaterPT, wd, pair, tb::DeviceTables,
                             cn::CurveNumbers)
    na = length(tb.la)
    Cd = 0.0
    if wd > 0
        a   = base ? @inbounds(tb.ea[j]) : exp(l)
        anl = base ? _node_powers(tb, j) : a .^ NAM_N
        Cd  = _deep_capacity(r, wp, a, cn, anl, pair)
    end
    wd >= 1 && return Cd
    q  = base ? min(j, na - 1) : j
    Cu = @inbounds exp(sc[k, q] + (sc[k, q+1] - sc[k, q]) * (l - tb.la[q]) / (tb.la[q+1] - tb.la[q]))
    return (1 - wd) * Cu + wd * Cd
end

# --- The water curve of slot k at Fe³⁺/ΣFe R into rows LA, LC (water_curve!); its node count. sc: scratch row (the
#     ln buffered capacities on the nodes; its last place is not written here: _slot_prepare! keeps the Fe curve's
#     all-metal load there).
#     DHMS: one walk down the envelope of the pair lines, from the top node to the bottom one, gives the stable pair
#     at each node and the pair changes in between (the host takes the pairs from the minimiser and the changes from
#     the same envelope); a change becomes ramp nodes as on the host (_dhms_break). The nodes are written from the
#     row's end (their count is known at the bottom only), then moved to its start
@inline function _water_rows!(LA, LC, sc, k, pl, R, tb::DeviceTables, cn::CurveNumbers)
    P, T, wd = pl.P, pl.T, pl.wd
    na = length(tb.la)
    r, m = wd > 0 ? _deep_at(tb, pl, R, cn) : (_NAM_NONE, UInt32(0))
    c = _um_cell(tb, pl, R)
    wd < 1 && (m |= _um_laws(tb, c))
    wp = water_pt(P, T, m)
    if wd < 1
        @inbounds for ia in 1:na
            sc[k, ia] = log(max(um_capacity(_um_rec(tb, ia, c), wp, tb.ea[ia], cn, _node_powers(tb, ia)), 1e-10))
        end
    end
    dh   = wd > 0 && cn.dhms && _dhms_range(r, wp, cn)
    noD  = P > cn.PDmax
    RT   = R_GAS * T
    μtop = wp.μ0 + RT * @inbounds(tb.la[na])
    e    = dh ? _msh_at(r, wp, μtop, noD) : _MSH_NONE                   # the envelope's line at the node
    d, x = dh ? _msh_below(e, r, wp, μtop, noD) : (e, -Inf)             # the next one down, from x
    nm   = size(LA, 2)
    i    = nm; run = Inf                                                # from the top: never rises as a falls
    @inbounds for j in na:-1:1
        l = tb.la[j]
        run = min(_water_node(sc, k, l, j, true, r, wp, wd, _line_pair(e), tb, cn), run)
        LA[k, i] = l; LC[k, i] = log(max(run, 1e-10)); i -= 1
        (dh && j > 1) || continue

        # Down the envelope to the node below: the DHMS pair changes among its breakpoints in between
        lo, khi, nch, b = tb.la[j-1], _line_key(e), 0, NaN
        lx = (x - wp.μ0) / RT
        while lx > lo
            _line_key(d) == _line_key(e) || (nch += 1; b = lx)
            e    = d
            d, x = _msh_below(e, r, wp, x, noD)
            lx   = (x - wp.μ0) / RT
        end
        klo = _line_key(e)
        (cn.dhms_breaks && klo != khi) || continue
        b = _dhms_break(b, nch == 1, klo, khi, lo, l, r, wp, cn)
        for lr in (b + cn.dhms_ramp, b - cn.dhms_ramp)
            lo < lr < l || continue
            run = min(_water_node(sc, k, lr, j - 1, false, r, wp, wd, _msh_pair(r, wp, exp(lr), cn), tb, cn), run)
            LA[k, i] = lr; LC[k, i] = log(max(run, 1e-10)); i -= 1
        end
    end
    n = nm - i
    i == 0 && return n
    @inbounds for q in 1:n
        LA[k, q] = LA[k, q+i]; LC[k, q] = LC[k, q+i]
    end
    return n
end


# The slot: curve stage
# ======================================================================================================

# --- Slot k from its point raw[k]: what _stage! writes (o: the batch rows pts, pcs, W, Fv, M, wfl, qfm, emog, LA,
#     LC, nw in the kernel precision; R: in, the seed's Fe³⁺/ΣFe (NaN: cold), out, the one the water curve is built
#     at; flag: in, SLOT_OFF skips the slot, out, its state; grp: GROUP_READY when built; sc, paw: scratch rows).
#     wk: the Fe curve's rows W, Fv, M in Float64, where the stage builds them and every Fe³⁺/ΣFe is taken (a load
#     on a flat stretch of the curve is not resolved in Float32); o's own rows in a Float64 batch. s: the call's
#     settings
@inline function _slot_prepare!(k, o, wk, raw, fix, tb::DeviceTables, cn::CurveNumbers, s::Settings)
    T = eltype(o.wfl)
    @inbounds begin
        o.flag[k] == SLOT_OFF && return nothing
        p0 = raw[k]
        pl = _slot_place(p0, cn, tb)
        if pl.bad
            o.flag[k] = SLOT_CPU
            return nothing
        end
        p  = _floored(p0, pl.Tp)
        pc = point_constants(p0.P * GPA_TO_BAR, pl.Tp)

        # Fe curve, in the Float64 rows
        q, e = _fe_rows!(wk.Fv, wk.M, k, tb, pl, cn.carb)
        wfl  = _sb24_loads!(view(wk.W, k, :), p0.solid, tb.R)
        _row_sorted(wk.Fv, k) || _isotonic_row!(view(wk.Fv, k, :), view(o.paw, k, :))
        fe = SolidFeCurve(view(wk.W, k, :), view(wk.Fv, k, :), view(wk.M, k, :), wfl, q, cn.carb ? e : NaN)

        # Fe³⁺/ΣFe of the water curve: the seed's, or the cold start
        Rk = o.R[k]
        R  = isnan(Rk) ? _slot_R0(p, pc, s, cn, tb.R, fe, _slot_fix(fix, k)) : Rk
        if isnan(R)
            o.flag[k] = SLOT_CPU
            return nothing
        end

        # The batch rows
        _rows_to!(o, wk, k)
        o.sc[k, size(o.sc, 2)] = wfl                                    # kept for _slot_root_R
        o.wfl[k], o.qfm[k], o.emog[k] = fe.w_floor, fe.qfm, fe.emog
        o.nw[k]   = _water_rows!(o.LA, o.LC, o.sc, k, pl, R, tb, cn)
        o.pts[k]  = _point_to(T, p0, pl.Tp)
        o.pcs[k]  = _to(T, pc)
        o.R[k]    = R
        o.flag[k] = pl.out ? SLOT_EDGE : SLOT_OK
        o.grp[k]  = GROUP_READY
    end
    return nothing
end

# --- The point at the grid's lowest T (_T_floor)
@inline _floored(p::Point{F}, Tp::F) where {F} =
    Point{F}(Val(:unchecked), p.P, Tp, p.phi, p.Oex, p.C, p.H, p.solid, p.melt)

# --- The Fe curve's rows of slot k into the batch's (nothing to do where they are the batch's own: a Float64 batch)
@inline function _rows_to!(o, wk, k)
    o.W === wk.W && return nothing
    @inbounds for r in axes(o.W, 2)
        o.W[k, r] = wk.W[k, r]; o.Fv[k, r] = wk.Fv[k, r]; o.M[k, r] = wk.M[k, r]
    end
    return nothing
end


# The slot: consistency passes and the solubility at the root
# ======================================================================================================

# --- One consistency decision of slot k after its solve (the CPU's _R_step): where the solid's Fe³⁺/ΣFe at the root
#     is further than R_tol from the one the water curve was built at, the curve there (rows LA2, LC2); where that
#     moves the solid's water capacity at the solution's a_H2O by more than R_skip, the slot goes again: the new
#     curve, its Fe³⁺/ΣFe, the solve just made as the seed, grp = GROUP_READY. sT: the settings in the kernel
#     precision
@inline function _slot_again!(k, o, wk, raw, res, inn, seedr, seedi, fix, tb::DeviceTables, cn::CurveNumbers,
                              s::Settings, sT::Settings)
    @inbounds begin
        r = res[k]
        (r.status == CONVERGED && !fO2_fixed(_slot_fix(fix, k))) || return nothing

        # The solid's Fe³⁺/ΣFe at the root against the curve's
        p0 = raw[k]
        pl = _slot_place(p0, cn, tb)
        p, pc = o.pts[k], o.pcs[k]
        Rn = _slot_root_R(k, wk, o.sc, _floored(p0, pl.Tp), pc, s, r.logfO2, tb)
        abs(Rn - o.R[k]) <= cn.R_tol && return nothing
        y = inn[k].y
        isfinite(y) || return nothing                       # no hydrogen: nothing depends on the water curve

        # The curve there, and what it changes of the capacity at the solution's a_H2O
        n1 = Int(o.nw[k])
        n2 = _water_rows!(o.LA2, o.LC2, o.sc, k, pl, Rn, tb, cn)
        la = p.P > sT.fluid_Pmax ? min(y, zero(y)) : ln_aw(WaterActivity(p, pc, sT), y, r.logfO2)
        c1 = _curve_capacity(p, pc, sT, o.LA, o.LC, k, n1, la)
        c2 = _curve_capacity(p, pc, sT, o.LA2, o.LC2, k, n2, la)
        abs(c2 / c1 - 1) <= cn.R_skip && return nothing

        # The slot goes again: the new curve, seeded with this solve
        for i in 1:n2
            o.LA[k, i] = o.LA2[k, i]
            o.LC[k, i] = o.LC2[k, i]
        end
        o.nw[k]  = n2
        o.R[k]   = Rn
        seedr[k] = r
        seedi[k] = inn[k]
        o.grp[k] = GROUP_READY
    end
    return nothing
end

# --- Solid water capacity at ln a_H2O la on the water curve in the first n places of row k of LA, LC
@inline _curve_capacity(p, pc, s, LA, LC, k, n, la) =
    capacity(SolidWaterTerm(p, pc, s, SolidWaterCurve(view(LA, k, 1:n), view(LC, k, 1:n))), la)

# --- Solid solubility at a_H2O = 1 [wt%] of slot k at the solid's Fe³⁺/ΣFe at its root (NaN: not converged), as
#     _csat_at_root on the CPU; pcs: the slots' constants
@inline function _slot_capacity(k, raw, res, pcs, wk, sc, tb::DeviceTables, cn::CurveNumbers, s::Settings)
    r = @inbounds res[k]
    r.status == CONVERGED || return NaN
    p0 = @inbounds raw[k]
    pl = _slot_place(p0, cn, tb)
    R  = _slot_root_R(k, wk, sc, _floored(p0, pl.Tp), @inbounds(pcs[k]), s, r.logfO2, tb)
    return _capacity_at(pl, R, tb, cn)
end

# --- Same at the Fe³⁺/ΣFe R, for the point at pl (_slot_csat's arithmetic)
@inline function _capacity_at(pl, R, tb::DeviceTables, cn::CurveNumbers)
    isnan(R) && return NaN
    wd = pl.wd
    r, m = wd > 0 ? _deep_at(tb, pl, R, cn) : (_NAM_NONE, UInt32(0))
    um = _NAM_NONE
    if wd < 1
        um = _um_rec(tb, length(tb.la), _um_cell(tb, pl, R))
        m |= slot_mask(um)
    end
    wp = water_pt(pl.P, pl.T, m)
    Cd = wd > 0 ? deep_capacity(r, wp, 1.0, cn) : 0.0
    C  = wd >= 1 ? Cd : (1 - wd) * max(um_capacity(um, wp, 1.0, cn), 1e-10) + wd * Cd
    return max(C, 1e-10)
end


# Host side of a batch whose curves are built on the device
# ======================================================================================================

# --- Slot k ← point i: the point as given, its imposed intensives, the seed and its Fe³⁺/ΣFe (NaN: cold)
function _slot_in!(b::GPUBatch{T,F,RT,FX}, k, i, p::Point, s::Settings, prev, fix::Fix = Fix()) where {T,F,RT,FX}
    _check_point_fix(p, s, fix)
    seeded = !fO2_fixed(fix) && prev !== nothing && prev.result.status == CONVERGED
    b.idx[k], b.raw[k], b.fix[k] = i, p, convert(FX, fix)
    b.R[k] = seeded ? Float64(prev.R) : NaN
    b.seedr[k], b.seedi[k] = seeded ? (_to(T, prev.result), _to(T, prev.inner)) : (b.coldr, b.coldi)
    b.flag[k] = SLOT_OK
    return nothing
end

# --- Same, a throw marks the point unsolved and is recorded (_stage_slot!)
function _slot_in_try!(b::GPUBatch, k, i, out, state, pts, s, errs, fix = Fix())
    try
        _slot_in!(b, k, i, pts[i], s, state === nothing ? nothing : state[i], _fix_at(fix, i))
    catch err
        err isa InterruptException && rethrow()
        b.flag[k] = SLOT_OFF
        b.idx[k]  = i
        out[i]    = _unsolved(eltype(out), s)
        state === nothing || (state[i] = _unsolved(eltype(state), s))
        _bulk_error!(errs, i, err)
    end
    return nothing
end

# --- Results of slot k in the points' precision (_write_slot!, the solubility and the grid flag from the device)
function _write_slot_dev!(out, state, b::GPUBatch{T,F}, k, tags::Tuple) where {T,F}
    i = b.idx[k]
    r = _to(F, b.res[k])
    r.status == CONVERGED && (r = _with_csat(r, b.csat[k]))
    r = _set_extra(r, tags, Extra{:out_of_grid}(), b.flag[k] == SLOT_EDGE)
    out[i] = r
    state === nothing || (state[i] = PointState(r, _to(F, b.inn[k]), b.R[k]))
    return nothing
end
