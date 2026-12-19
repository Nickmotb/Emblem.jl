# Synthetic table set and reproducible points shared by the bulk tests.
using Emblem
using Emblem: table_spec, table_arrays, nodes_sb24, nodes_um, grid_P, _write_header, load_tables, pack_deep, pack_um,
              NAMRecord, N_NAM, NAM_SLOT, SVector, Point, Composition, BASALT, table_solid, CurveSettings

# --- Scan axis pinned (Rmax = 0.4): the fixture's nodes, and the dip at node 7, do not move with CurveSettings defaults
function synthetic_set(dir)
    sp   = table_spec((nP = 4, nT = 4, nX = 3); fe = (nR = 10,), water = (na = 4, nRw = 3, nRu = 3),
                      cs = CurveSettings(Rmax = 0.4))
    path = joinpath(dir, "bulk"); mkpath(path)
    W(ol, opx) = SVector{N_NAM}(ntuple(k -> k == NAM_SLOT.ol ? ol : k == NAM_SLOT.opx ? opx : k == NAM_SLOT.pv ? 0.1 : 0.0, N_NAM))
    rec(ol, opx, hyd) = NAMRecord(W(ol, opx), W(ol, opx), 4.0, 0.0, 0.0, hyd, 2ol / 140.7 + opx / 100.4,
                                  ol / 140.7 + opx / 100.4, ol + opx)
    f, metal, ok, qfm = table_arrays(path, sp, :fe; write = true)
    deep, um, umok    = table_arrays(path, sp, :water; write = true)
    for s in 1:3, iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X)
        P = grid_P(sp, s)[iP]
        f[:, iX, iT, iP, s] .= -8 .+ 20 .* sp.R .+ 0.1P .- 3 .* (eachindex(sp.R) .== 7)     # dip at node 7
        ok[:, iX, iT, iP, s] .= 1
        qfm[iT, iP, s] = -6 + 0.1P
        for j in eachindex(sp.Rw)
            deep[:, j, iX, iT, iP, s] .= pack_deep(rec(0.6 + 0.1iT / sp.nT - 0.15j / length(sp.Rw), 0.3 + 0.1j / length(sp.Rw), 0.0))
        end
    end
    for iP in 1:sp.nP, iT in 1:sp.nT, iX in eachindex(sp.X), ia in eachindex(sp.la), iR in eachindex(sp.Ru)
        um[:, iR, ia, iX, iT, iP] .= pack_um(rec(0.7, 0.3, 0.01 * iX * (1 + iR) * exp(sp.la[ia])))
        umok[iR, ia, iX, iT, iP] = 1
    end
    _write_header(path, sp, Dict(:fe => nodes_sb24(sp), :water_deep => nodes_sb24(sp), :water_um => nodes_um(sp)))
    return load_tables("bulk"; dir)
end

# --- Points without a Random dependency (xorshift64, uniform in [0, 1)); the same cells one step later
function synthetic_points(n; state = 0x9e3779b97f4a7c15)
    rstate = Ref(state)
    u() = (x = rstate[]; x ⊻= x << 13; x ⊻= x >> 7; x ⊻= x << 17; rstate[] = x; (x >> 11) * 2.0^-53)
    pts = map(1:n) do _
        P = (0.5 + 6u(), 7 + 18u(), 25 + 100u())[1 + floor(Int, 3u())]
        Point(P = P, T = 1000 + 2000u(), phi = u() < 0.4 ? 0.0 : 0.1u(),
              Oex = 10.0^(-4 + 2u()) * (u() < 0.5 ? -1 : 1), C = 10.0^(-4 + 1.5u()), H = 10.0^(-3.5 + 2u()),
              solid = table_solid(u()), melt = Composition(BASALT))
    end
    moved = [Point(P = 1.002p.P, T = p.T + 2, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = p.solid, melt = p.melt)
             for p in pts]
    return pts, moved
end

# --- Every field equal (NaN equal to NaN)
same(a, b) = all(isequal(getfield(a, k), getfield(b, k)) for k in fieldnames(typeof(a)))

# --- One solve of slot k of the batch hb with the kernels' code, in the batch's precision: the closed system in its
#     stages (_slot_first, _slot_run while a run is due, _slot_result), imposed intensives by _slot_solve. Rax: the Fe
#     scan nodes, jm: the batch's melt memory; new = false: a later consistency pass of the same point
function slot_solve!(hb, k, sT, Rax, jm, new::Bool = true)
    cv = (hb.W, hb.Fv, hb.M, hb.wfl, hb.qfm, hb.emog, hb.LA, hb.LC, hb.nw)
    if Emblem._staged(eltype(hb.fix))
        j, g = Emblem._slot_first(k, hb.pts, hb.pcs, sT, hb.seedr, hb.seedi, cv..., hb.fix, jm, new)
        while g != Emblem.GROUP_NONE
            j, g = Emblem._slot_run(k, j, hb.pts, hb.pcs, sT, cv..., hb.fix, jm)
        end
        hb.res[k], hb.inn[k], hb.Rs[k] = Emblem._slot_result(k, j, hb.pts, hb.pcs, sT, cv..., Rax, hb.fix, jm)
    else
        hb.res[k], hb.inn[k], hb.Rs[k] =
            Emblem._slot_solve(k, hb.pts, hb.pcs, sT, hb.seedr, hb.seedi, cv..., Rax, hb.fix, jm, new)
    end
    return nothing
end

# --- The GPU bulk path on the host, serially: host stage, one solve per slot with the kernels' code in precision T
#     (slot_solve!), the finish (CPU re-solves, the solubility at the root); fix: one Fix or one per point; returns
#     (out, batch)
function host_bulk(pts, src, s, ::Type{T}; state = nothing, fix = Emblem.Fix()) where {T}
    sp, n = src.ts.spec, length(pts)
    sT, FX = Emblem._to(T, s), Emblem._fix_type(T, fix)
    hb = Emblem.GPUBatch(T, Float64, sT, sp, n, FX); ws = Emblem.workspace(src); errs = Emblem._BulkErrors()
    out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, n)
    foreach(k -> Emblem._stage_slot!(hb, k, ws, k, out, state, pts, src, s, errs, fix), 1:n)
    Rax = T.(sp.R); jm = Emblem.MeltMemory(T, n)
    for k in 1:n
        hb.ok[k] && slot_solve!(hb, k, sT, Rax, jm)
    end
    for k in 1:n
        hb.ok[k] || continue
        Emblem._cpu_redo(hb.res[k].status) ?
            Emblem._bulk_point!(out, state, ws, pts, k, src, s, Emblem.CPUDevice(), errs, fix) :
            Emblem._write_slot!(out, state, hb, k, s.extras, src.ts)
    end
    return out, hb
end

# --- What the curve stage on a device works on, for the host batch hb (what the launcher allocates on the device):
#     o, the batch rows it writes with its scratch rows and the slots' groups; wk, the Fe curve's rows in Float64 (the
#     batch's own in a Float64 batch)
function device_rows(hb::Emblem.GPUBatch{T}, sp) where {T}
    n, na, nR = length(hb.pts), length(sp.la), length(sp.R)
    wk = T === Float64 ? (W = hb.W, Fv = hb.Fv, M = hb.M) : (W = zeros(n, nR), Fv = zeros(n, nR), M = zeros(n, nR))
    o  = (pts = hb.pts, pcs = hb.pcs, W = hb.W, Fv = hb.Fv, M = hb.M, wfl = hb.wfl, qfm = hb.qfm, emog = hb.emog,
          LA = hb.LA, LC = hb.LC, nw = hb.nw, R = hb.R, flag = hb.flag, grp = zeros(Int8, n), sc = zeros(n, na + 1),
          paw = zeros(Int32, n, nR), LA2 = similar(hb.LA), LC2 = similar(hb.LC))
    return o, wk
end

# --- The GPU bulk path with the curves built on the device (backends with Float64), on the host, serially: per slot
#     the point as given, the curve stage (_slot_prepare!), the solve (slot_solve!), the CPU's consistency passes
#     (_slot_again!, the slot solved again while its water curve moves), the solubility at the root, then the finish;
#     returns (out, batch, solves per slot)
function device_bulk(pts, src, s, ::Type{T}; state = nothing, fix = Emblem.Fix()) where {T}
    ts, sp, n = src.ts, src.ts.spec, length(pts)
    sT, FX = Emblem._to(T, s), Emblem._fix_type(T, fix)
    hb = Emblem.GPUBatch(T, Float64, sT, sp, n, FX); ws = Emblem.workspace(src); errs = Emblem._BulkErrors()
    out = Vector{typeof(Emblem.Result{Float64}(s))}(undef, n)
    tb, cn = Emblem.device_tables(ts), Emblem.CurveNumbers(ts)
    o, wk  = device_rows(hb, sp)
    Rax = T.(sp.R); jm = Emblem.MeltMemory(T, n)
    solves = zeros(Int, n)
    foreach(k -> Emblem._slot_in_try!(hb, k, k, out, state, pts, s, errs, fix), 1:n)
    for k in 1:n
        hb.flag[k] == Emblem.SLOT_OFF && continue
        Emblem._slot_prepare!(k, o, wk, hb.raw, hb.fix, tb, cn, s)
        o.grp[k] == Emblem.GROUP_READY || continue
        slot_solve!(hb, k, sT, Rax, jm); solves[k] = 1
        for _ in 2:(cn.R_consistent ? cn.R_maxpass : 1)
            o.grp[k] = Emblem.GROUP_NONE
            Emblem._slot_again!(k, o, wk, hb.raw, hb.res, hb.inn, hb.seedr, hb.seedi, hb.fix, tb, cn, s, sT)
            o.grp[k] == Emblem.GROUP_READY || break
            slot_solve!(hb, k, sT, Rax, jm, false); solves[k] += 1
        end
        hb.csat[k] = Emblem._slot_capacity(k, hb.raw, hb.res, hb.pcs, wk, o.sc, tb, cn, s)
    end
    for k in 1:n
        f = hb.flag[k]
        f == Emblem.SLOT_OFF && continue
        f == Emblem.SLOT_CPU || Emblem._cpu_redo(hb.res[k].status) ?
            Emblem._bulk_point!(out, state, ws, pts, k, src, s, Emblem.CPUDevice(), errs, fix) :
            Emblem._write_slot_dev!(out, state, hb, k, s.extras)
    end
    return out, hb, solves
end
