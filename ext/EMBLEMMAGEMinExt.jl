# Live MAGEMin calls for one point: the sb24 Fe scan (with its assemblages) and the aH2O-buffered ume/mbe runs.
# ======================================================================================================
# ======================================================================================================
module EMBLEMMAGEMinExt

using EMBLEM, MAGEMin_C
using EMBLEM: Point, Composition, SVector, CurveSettings, NAMRecord, FeScan, SolidRecord, N_NAM, NAM_SLOT,
              NAM_PHASE, DRY_PHASES, FLUID_PHASES, MSH_PHASES, METAL_PHASES, MAGEMIN_MASS, SB24_OXIDES, UM_OXIDES,
              H2O_EXCESS, sb24_bulk, um_bulk, excess_O, metal_floor, rasinh_space, um_database, deep_weight,
              TableSpec, N_DEEP, N_UMREC, nodes_sb24, nodes_um, grid_P, grid_T, um_P, um_T, table_solid,
              table_arrays, pack_deep, pack_um, _read_header, _write_header, _hms
import Mmap


# Workspace
# ======================================================================================================

# --- One initialised MAGEMin per database, created on first use and finalised at exit (not shared across threads)
const WORKSPACE = Dict{Symbol,Any}()
const RM_LIST   = Dict{Symbol,Any}()

function _data(db::Symbol)
    get!(WORKSPACE, db) do
        isempty(WORKSPACE) && atexit(() -> foreach(Finalize_MAGEMin, values(WORKSPACE)))
        db === :sb24 ? Initialize_MAGEMin("sb24", verbose = false) :
                       Initialize_MAGEMin(String(db), verbose = false, buffer = "aH2O")
    end
end

# --- Buffered runs without melt, DEW and the database fluid ("fl" undercuts the buffer at a ≈ 1)
function _rm_list(db::Symbol)
    get!(RM_LIST, db) do
        inf = retrieve_solution_phase_information(String(db))
        remove_phases([n for n in ("liq", "DEW", "fl") if n in inf.ss_name || n in inf.data_pp], String(db))
    end
end


# Assemblage → NAM record
# ======================================================================================================

# --- `unknown`: a Set to collect unclassified phases into instead of throwing (table generation)
function _nam_record(o; unknown = nothing)
    ox  = o.oxides
    iH  = findfirst(==("H2O"), ox); iAl = findfirst(==("Al2O3"), ox)
    iSi = findfirst(==("SiO2"), ox); iMg = findfirst(==("MgO"), ox)
    iFe = findfirst(x -> x == "Fe" || x == "FeO", ox)
    mFe = ox[iFe] == "Fe" ? MAGEMIN_MASS.Fe : MAGEMIN_MASS.FeO
    nss = length(o.SS_vec)
    ms  = sum(o.ph_frac_wt[j] for j in eachindex(o.ph) if !(o.ph[j] in FLUID_PHASES); init = 0.0)
    W = zeros(N_NAM); Wm = zeros(N_NAM)
    pv_al = 0.0; ppv_al = 0.0; ppv_xal = 0.0; hyd = 0.0; nM = 0.0; nS = 0.0; mMS = 0.0
    for j in eachindex(o.ph)
        ph = o.ph[j]
        ph in FLUID_PHASES && continue
        x   = o.ph_frac_wt[j] / ms
        ss  = j <= nss
        cwt = ss ? o.SS_vec[j].Comp_wt : o.PP_vec[j-nss].Comp_wt
        msh = ph in MSH_PHASES
        add!(slot, v) = (W[slot] += v; msh && (Wm[slot] += v))
        if iH !== nothing && cwt[iH] > 1e-6                                   # hydrous: its own water
            hyd += 100cwt[iH] * x
        elseif haskey(NAM_PHASE, Symbol(ph))
            law = NAM_PHASE[Symbol(ph)]
            if law === :cpx
                em = o.SS_vec[j].emNames; ef = o.SS_vec[j].emFrac
                ij = findfirst(e -> e == "jd" || e == "jdm", em); xjd = ij === nothing ? 0.0 : ef[ij]
                add!(NAM_SLOT.di, x * (1 - xjd)); add!(NAM_SLOT.jd, x * xjd)
            elseif law === :opx
                add!(NAM_SLOT.opx, x); add!(NAM_SLOT.opxAl, x * min(o.SS_vec[j].Comp[iAl] / 0.1005, 1.0))
            elseif law === :pv
                add!(NAM_SLOT.pv, x); pv_al += x * 100cwt[iAl]
            elseif law === :ppv
                add!(NAM_SLOT.ppv, x); ppv_al += x * 100cwt[iAl]; ppv_xal += x * o.SS_vec[j].Comp[iAl]
            else
                add!(getfield(NAM_SLOT, law), x)
            end
        elseif !(ph in DRY_PHASES)
            unknown === nothing || (push!(unknown, ph); return nothing)
            error("MAGEMin phase \"$ph\" is neither a NAM, hydrous, dry nor fluid phase: classify it in water_nam_laws.jl")
        end
        if msh
            nM += x * (cwt[iMg] / MAGEMIN_MASS.MgO + cwt[iFe] / mFe); nS += x * cwt[iSi] / MAGEMIN_MASS.SiO2; mMS += x
        end
    end
    mpv, mppv = W[NAM_SLOT.pv], W[NAM_SLOT.ppv]
    return NAMRecord(SVector{N_NAM}(W), SVector{N_NAM}(Wm), mpv > 0 ? pv_al / mpv : 0.0,
                     mppv > 0 ? ppv_al / mppv : 0.0, mppv > 0 ? ppv_xal / mppv : 0.0, hyd, nM, nS, mMS)
end

_metal(o) = sum(o.ph_frac_wt[i] for i in eachindex(o.ph) if lowercase(o.ph[i]) in METAL_PHASES; init = 0.0)


# Runs
# ======================================================================================================

# --- Buffered upper-mantle records along the activity nodes, at Fe³⁺/ΣFe R
function EMBLEM._um_records(p::Point, db::Symbol, pb, R, cs::CurveSettings)
    h2o = H2O_EXCESS[1] + (H2O_EXCESS[2] - H2O_EXCESS[1]) * pb
    x, ox = collect(um_bulk(p.solid, R, h2o)), collect(UM_OXIDES)
    if db === :mbe # mbe has no Cr2O3
        keep = ox .!= "Cr2O3"; x = x[keep]; ox = ox[keep]
    end
    n   = length(cs.la)
    out = multi_point_minimization(fill(10p.P, n), fill(p.T - 273.15, n), _data(db); X = [x for _ in 1:n],
                                   Xoxides = ox, sys_in = "wt", B = exp.(cs.la), rm_list = _rm_list(db),
                                   name_solvus = true, progressbar = false)
    return [_nam_record(o) for o in out]
end

# --- Full record: sb24 scan over R (assemblages kept) + the buffered runs at Rsol where they apply
function EMBLEM._solid_record(p::Point, cs::CurveSettings)
    c   = p.solid
    Rs  = sort!(unique!(vcat(rasinh_space(cs.Rmin, cs.Rmax, cs.nR; R0 = cs.R0), cs.Rsol)))
    n   = length(Rs)
    bk  = [sb24_bulk(c, R) for R in Rs]
    out = multi_point_minimization(fill(10p.P, n), fill(p.T - 273.15, n), _data(:sb24); X = [collect(b) for b in bk],
                                   Xoxides = collect(SB24_OXIDES), sys_in = "wt", name_solvus = true, progressbar = false)
    ok  = [isfinite(o.fO2) for o in out]
    qfm = sort!([o.fO2 - o.dQFM for o in out if isfinite(o.fO2 - o.dQFM)])
    scan = FeScan(Rs[ok], [excess_O(bk[i], Rs[i]) for i in 1:n if ok[i]], [o.fO2 for o in out[ok]],
                  [_metal(o) for o in out[ok]], metal_floor(c), isempty(qfm) ? NaN : qfm[(length(qfm) + 1) ÷ 2])
    deep = [_nam_record(o) for o in out[ok]]
    db, pb = um_database(c, cs)
    um  = deep_weight(db, p.P, cs) < 1 ? EMBLEM._um_records(p, db, pb, cs.Rsol, cs) : NAMRecord[]
    return SolidRecord(p.P, p.T, scan, copy(scan.R), deep, db, pb, isempty(um) ? Float64[] : copy(cs.la), um, cs.Rsol)
end


# Table generation
# ======================================================================================================

_median(v) = isempty(v) ? NaN : sort(v)[(length(v) + 1) ÷ 2]

function _progress(name, done, total, t0, n0)
    el  = time() - t0
    eta = done > n0 ? el / (done - n0) * (total - done) : NaN
    println("  $name: $done / $total nodes, $(_hms(el)) elapsed", isfinite(eta) ? ", ~$(_hms(eta)) left" : "")
end

# --- sb24 pass: Fe scan (fe) and the dry records at the Rw nodes (water_deep), from the same minimizations
function _gen_sb24!(sp::TableSpec, path, pr, do_fe, do_w, chunk, unknown)
    ns    = nodes_sb24(sp)
    start = min(do_fe ? pr[:fe] : ns, do_w ? pr[:water_deep] : ns)
    start >= ns && return 0
    f, metal, ok, qfm = do_fe ? table_arrays(path, sp, :fe; write = true) : (nothing, nothing, nothing, nothing)
    deep  = do_w ? table_arrays(path, sp, :water; write = true)[1] : nothing
    nR    = length(sp.R)
    iw    = [findfirst(==(r), sp.R) for r in sp.Rw]
    bulks = [collect(sb24_bulk(table_solid(x), R)) for R in sp.R, x in sp.X]
    CI    = CartesianIndices((length(sp.X), sp.nT, sp.nP, 3))
    per   = max(1, chunk ÷ nR)
    ox    = collect(SB24_OXIDES)
    t0    = time(); runs = 0
    println("sb24 pass: $(ns - start) nodes × $nR R in chunks of $per nodes")
    for c0 in start+1:per:ns
        c1 = min(c0 + per - 1, ns)
        nodes = CI[c0:c1]
        Pv = Float64[]; Tv = Float64[]; Xv = Vector{Vector{Float64}}()
        for I in nodes, iR in 1:nR
            iX, iT, iP, s = Tuple(I)
            push!(Pv, 10grid_P(sp, s)[iP]); push!(Tv, grid_T(sp, s)[iT] - 273.15); push!(Xv, bulks[iR, iX])
        end
        out = multi_point_minimization(Pv, Tv, _data(:sb24); X = Xv, Xoxides = ox, sys_in = "wt", name_solvus = true,
                                       progressbar = false)
        runs += length(out)
        for (n, I) in enumerate(nodes)
            iX, iT, iP, s = Tuple(I)
            o    = view(out, (n-1)*nR+1:n*nR)
            good = [isfinite(x.fO2) for x in o]
            if do_fe
                for iR in 1:nR
                    f[iR, I] = good[iR] ? o[iR].fO2 : NaN
                    metal[iR, I] = good[iR] ? _metal(o[iR]) : NaN
                    ok[iR, I] = good[iR]
                end
                iX == 1 && (qfm[iT, iP, s] = _median([x.fO2 - x.dQFM for x in o if isfinite(x.fO2 - x.dQFM)]))
            end
            if do_w
                for (j, k) in enumerate(iw)
                    kk  = any(good) ? argmin(abs(i - k) + (good[i] ? 0 : 10^6) for i in 1:nR) : 0
                    rec = kk > 0 ? _nam_record(o[kk]; unknown) : nothing
                    deep[:, j, I] .= rec === nothing ? NaN32 : pack_deep(rec)
                end
            end
        end
        foreach(A -> A === nothing || Mmap.sync!(A), (f, metal, ok, qfm, deep))
        do_fe && (pr[:fe] = c1); do_w && (pr[:water_deep] = c1)
        _write_header(path, sp, pr)
        _progress("sb24", c1, ns, t0, start)
    end
    return runs
end

# --- UM pass: buffered ume/mbe records over activity × Ru; chunks never cross a composition
function _gen_um!(sp::TableSpec, path, pr, chunk, unknown)
    nu    = nodes_um(sp)
    start = pr[:water_um]
    start >= nu && return 0
    _, um, umok = table_arrays(path, sp, :water; write = true)
    na, nRu = length(sp.la), length(sp.Ru)
    per   = max(1, chunk ÷ (na * nRu))
    CI    = CartesianIndices((sp.nT, sp.nP, length(sp.X)))
    block = sp.nT * sp.nP
    t0    = time(); runs = 0
    println("UM pass: $(nu - start) nodes × $na a × $nRu Ru in chunks of ≤ $per nodes")
    c0 = start + 1
    while c0 <= nu
        iX  = CI[c0][3]
        c1  = min(c0 + per - 1, iX * block)
        c   = table_solid(sp.X[iX])
        db  = um_database(c, sp.cs)[1]
        h2o = H2O_EXCESS[1] + (H2O_EXCESS[2] - H2O_EXCESS[1]) * sp.X[iX]
        ox  = collect(EMBLEM.UM_OXIDES); keep = db === :mbe ? ox .!= "Cr2O3" : trues(length(ox))
        bk  = [collect(um_bulk(c, R, h2o))[keep] for R in sp.Ru]
        Pv = Float64[]; Tv = Float64[]; Xv = Vector{Vector{Float64}}(); Bv = Float64[]
        for I in CI[c0:c1], ia in 1:na, iR in 1:nRu
            iT, iP, _ = Tuple(I)
            push!(Pv, 10um_P(sp)[iP]); push!(Tv, um_T(sp)[iT] - 273.15); push!(Xv, bk[iR]); push!(Bv, exp(sp.la[ia]))
        end
        out = multi_point_minimization(Pv, Tv, _data(db); X = Xv, Xoxides = ox[keep], sys_in = "wt", B = Bv,
                                       rm_list = _rm_list(db), name_solvus = true, progressbar = false)
        runs += length(out)
        k = 0
        for I in CI[c0:c1], ia in 1:na, iR in 1:nRu
            k += 1
            iT, iP, _ = Tuple(I)
            rec = out[k].status <= 1 ? _nam_record(out[k]; unknown) : nothing
            um[:, iR, ia, iX, iT, iP] .= rec === nothing ? NaN32 : pack_um(rec)
            umok[iR, ia, iX, iT, iP] = rec !== nothing
        end
        Mmap.sync!(um); Mmap.sync!(umok)
        pr[:water_um] = c1
        _write_header(path, sp, pr)
        _progress("UM", c1, nu, t0, start)
        c0 = c1 + 1
    end
    return runs
end

# --- Nearest node (in index distance over T, P) for which good(jT, jP) holds
function _nearest(good, iT, iP, nT, nP)
    best = (0, 0); bd = typemax(Int)
    for jP in 1:nP, jT in 1:nT
        good(jT, jP) || continue
        d = (jT - iT)^2 + (jP - iP)^2
        d < bd && (bd = d; best = (jT, jP))
    end
    return best
end

# --- Gap filling: fe along R at a node, then whole nodes from the nearest good node (same X, sector)
function _fill!(sp::TableSpec, path, tables)
    nR, nX = length(sp.R), length(sp.X)
    n = (fe_R = 0, fe_node = 0, qfm = 0, deep = 0, um = 0)
    if :fe in tables
        f, metal, ok, qfm = table_arrays(path, sp, :fe; write = true)
        for s in 1:3, iP in 1:sp.nP, iT in 1:sp.nT, iX in 1:nX
            g = findall(==(1), view(ok, :, iX, iT, iP, s))
            (isempty(g) || length(g) == nR) && continue
            for iR in 1:nR
                ok[iR, iX, iT, iP, s] == 1 && continue
                lo = findlast(<(iR), g); hi = findfirst(>(iR), g)
                a = lo === nothing ? g[hi] : g[lo]; b = hi === nothing ? g[lo] : g[hi]
                t = a == b ? 0.0 : (sp.R[iR] - sp.R[a]) / (sp.R[b] - sp.R[a])
                for A in (f, metal)
                    A[iR, iX, iT, iP, s] = (1 - t) * A[a, iX, iT, iP, s] + t * A[b, iX, iT, iP, s]
                end
                ok[iR, iX, iT, iP, s] = 2; n = merge(n, (fe_R = n.fe_R + 1,))
            end
        end
        for s in 1:3, iX in 1:nX, iP in 1:sp.nP, iT in 1:sp.nT
            any(!=(0), view(ok, :, iX, iT, iP, s)) && continue
            jT, jP = _nearest((a, b) -> any(==(1), view(ok, :, iX, a, b, s)), iT, iP, sp.nT, sp.nP)
            jT == 0 && continue
            f[:, iX, iT, iP, s] .= view(f, :, iX, jT, jP, s); metal[:, iX, iT, iP, s] .= view(metal, :, iX, jT, jP, s)
            ok[:, iX, iT, iP, s] .= 2; n = merge(n, (fe_node = n.fe_node + 1,))
        end
        for s in 1:3, iP in 1:sp.nP, iT in 1:sp.nT
            isfinite(qfm[iT, iP, s]) && continue
            jT, jP = _nearest((a, b) -> isfinite(qfm[a, b, s]), iT, iP, sp.nT, sp.nP)
            jT == 0 || (qfm[iT, iP, s] = qfm[jT, jP, s]; n = merge(n, (qfm = n.qfm + 1,)))
        end
        foreach(Mmap.sync!, (f, metal, ok, qfm))
    end
    if :water in tables
        deep, um, umok = table_arrays(path, sp, :water; write = true)
        for s in 1:3, iX in 1:nX, j in eachindex(sp.Rw), iP in 1:sp.nP, iT in 1:sp.nT
            isnan(deep[1, j, iX, iT, iP, s]) || continue
            jT, jP = _nearest((a, b) -> !isnan(deep[1, j, iX, a, b, s]), iT, iP, sp.nT, sp.nP)
            jT == 0 || (deep[:, j, iX, iT, iP, s] .= view(deep, :, j, iX, jT, jP, s); n = merge(n, (deep = n.deep + 1,)))
        end
        for iX in 1:nX, ia in eachindex(sp.la), iR in eachindex(sp.Ru), iP in 1:sp.nP, iT in 1:sp.nT
            umok[iR, ia, iX, iT, iP] == 0 || continue
            jT, jP = _nearest((a, b) -> umok[iR, ia, iX, a, b] == 1, iT, iP, sp.nT, sp.nP)
            jT == 0 && continue
            um[:, iR, ia, iX, iT, iP] .= view(um, :, iR, ia, iX, jT, jP); umok[iR, ia, iX, iT, iP] = 2
            n = merge(n, (um = n.um + 1,))
        end
        foreach(Mmap.sync!, (deep, um, umok))
    end
    return n
end

function EMBLEM._generate(sp::TableSpec, path, tables, chunk)
    pr = _read_header(path)[2]
    unknown = Set{String}()
    t0 = time()
    rs = (:fe in tables || :water in tables) ? _gen_sb24!(sp, path, pr, :fe in tables, :water in tables, chunk, unknown) : 0
    ru = :water in tables ? _gen_um!(sp, path, pr, chunk, unknown) : 0
    filled = _fill!(sp, path, tables)
    el = time() - t0
    println("done in $(_hms(el)): $rs sb24 + $ru buffered minimizations",
            rs + ru > 0 ? " ($(round(1e3el / (rs + ru); sigdigits = 3)) ms each on $(Threads.nthreads()) threads)" : "")
    println("filled: $(filled.fe_R) fe R-values, $(filled.fe_node) fe nodes, $(filled.qfm) QFM, $(filled.deep) sb24 ",
            "records, $(filled.um) buffered records")
    isempty(unknown) || @warn "unclassified MAGEMin phases (nodes filled from neighbours): $(collect(unknown)); " *
                              "classify them in water_nam_laws.jl"
    return nothing
end

end # module EMBLEMMAGEMinExt
