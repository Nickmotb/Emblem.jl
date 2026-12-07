# Live MAGEMin calls for one point: the sb24 Fe scan (with its assemblages) and the aH2O-buffered ume/mbe runs.
# ======================================================================================================
# ======================================================================================================
module EmblemMAGEMinExt

using Emblem, MAGEMin_C
using Emblem: Point, Composition, SVector, CurveSettings, NAMRecord, FeScan, SolidRecord, N_NAM, NAM_SLOT,
              NAM_PHASE, DRY_PHASES, FLUID_PHASES, MSH_PHASES, METAL_PHASES, MAGEMIN_MASS, SB24_OXIDES, UM_OXIDES,
              um_h2o_excess, sb24_bulk, um_bulk, excess_O, metal_floor, rasinh_space, um_database, deep_weight,
              TableSpec, N_DEEP, N_UMREC, nodes_sb24, nodes_um, grid_P, grid_T, um_P, um_T, table_solid,
              table_arrays, pack_deep, pack_um, _read_header, _write_header, _hms
import Mmap


# Workspace
# ======================================================================================================

# --- One initialised MAGEMin per database, created on first use and finalised at exit (not shared across threads)
const WORKSPACE = Dict{Symbol,Any}()
const RM_LIST   = Dict{Tuple{Symbol,Bool},Any}()

function _data(db::Symbol)
    get!(WORKSPACE, db) do
        isempty(WORKSPACE) && atexit(() -> foreach(Finalize_MAGEMin, values(WORKSPACE)))
        db === :sb24 ? Initialize_MAGEMin("sb24", verbose = false) :
                       Initialize_MAGEMin(String(db), verbose = false, buffer = "aH2O")
    end
end

# --- Hydrous phases of the buffered databases (solution and pure phases holding H2O)
const HYDROUS_PHASES = ("br", "ch", "atg", "ta", "chl", "anth", "amp", "oamp", "mu", "bi", "ep", "law", "zo")

# --- Buffered runs without melt, DEW and the database fluid ("fl" undercuts the buffer at a ≈ 1); hydrous = false
#     (CurveSettings): also without the hydrous phases, so the assemblage is anhydrous
function _rm_list(db::Symbol, hydrous::Bool = true)
    get!(RM_LIST, (db, hydrous)) do
        inf  = retrieve_solution_phase_information(String(db))
        drop = hydrous ? ("liq", "DEW", "fl") : ("liq", "DEW", "fl", HYDROUS_PHASES...)
        remove_phases([n for n in drop if n in inf.ss_name || n in inf.data_pp], String(db))
    end
end

# --- Records of runs that must be anhydrous: a phase holding water is a classification gap, not a result
function _check_anhydrous(recs, hydrous::Bool, where)
    hydrous && return recs
    any(r -> r !== nothing && r.hyd > 0, recs) &&
        error("$where: a hydrous phase formed with hydrous = false: add it to HYDROUS_PHASES (EmblemMAGEMinExt)")
    return recs
end


# Assemblage → NAM record
# ======================================================================================================

# --- Tetrahedral Al of a pyroxene p.f.u. (4 cations, 6 O): 2 − Si, at most its Al (cations per formula unit `a`
#     over the oxide list `ox`; the "O" and H2O entries are not cations)
function _px_ivAl(a, ox, iSi, iAl)
    n = sum(a[k] for k in eachindex(ox) if !(ox[k] in ("O", "H2O")); init = 0.0)
    n > 0 || return 0.0
    c = 4 / n
    return clamp(2 - c * a[iSi], 0.0, c * a[iAl])
end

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
            if law === :cpx && !ss                                            # pure-phase pyroxene
                add!(ph == "jd" ? NAM_SLOT.jd : NAM_SLOT.di, x)
            elseif law === :cpx
                em = o.SS_vec[j].emNames; ef = o.SS_vec[j].emFrac
                ij = findfirst(e -> e == "jd" || e == "jdm", em); xjd = ij === nothing ? 0.0 : ef[ij]
                add!(NAM_SLOT.di, x * (1 - xjd)); add!(NAM_SLOT.jd, x * xjd)
                add!(NAM_SLOT.cpxAl, x * _px_ivAl(o.SS_vec[j].Comp_apfu, ox, iSi, iAl))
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

# Carbonate-graphite buffer of the solid
# ======================================================================================================
#   x MgO + y CaO + z FeO (oxide potentials Γ of the assemblage) + n C + n O2 = carbonate (pure end member)
#   log10 fO2 = [G_carb − (x Γ_MgO + y Γ_CaO + z Γ_FeO) − n (μ_C + G°_O2)] / (n RT ln10), the lowest over the
#   carbonates: EMOG/D where olivine + opx fix Γ_MgO, dolomite + coesite = diopside + 2C + 2O2 type reactions in
#   silica-saturated eclogite. Carbonates and graphite/diamond: Holland & Powell ds633 (the ume dataset).
#   sb24 (SLB) has no carbonates: its Γ are carried into the HP frame through pure reference end members of both
#   datasets, Γ_HP = Γ_SLB − ref_SLB + ref_HP (silica-based when a silica phase is present, else the fo-en pair).
const CARBONATES = (("mag", 1, 0, 0, 1), ("dol", 1, 1, 0, 2), ("arag", 0, 1, 0, 1), ("cc", 0, 1, 0, 1),
                    ("sid", 0, 0, 1, 1), ("ank", 0, 1, 1, 2))           # (name, MgO, CaO, FeO, C)
const SILICA_PHASES = ("q", "coe", "stv", "qtz", "st", "crst", "trd")

# --- G of a pure end member of database db at P [GPa], T [K] [J/mol]
function _gem(db::Symbol, name, P, T)
    d = _data(db); gv, zb = d.gv[1], d.z_b[1]
    return 1e3MAGEMin_C.LibMAGEMin.G_EM_function(gv.research_group, gv.EM_dataset, gv.len_ox, zb.id, zb.bulk_rock,
                                                 zb.apo, 10P, T, name, "equilibrium").gbase
end

# --- Oxide potentials of a pure reference assemblage of database db (MgO, CaO, FeO)
function _oxide_refs(db::Symbol, P, T, silica::Bool)
    if silica
        si = minimum(_gem(db, n, P, T) for n in (db === :sb24 ? ("qtz", "coe", "st") : ("q", "coe", "stv")))
        mg = _gem(db, "en", P, T) / 2 - si
        return (MgO = mg, CaO = _gem(db, "di", P, T) - mg - 2si, FeO = _gem(db, "fs", P, T) / 2 - si)
    end
    fo, en = _gem(db, "fo", P, T), _gem(db, "en", P, T)
    mg = fo - en / 2; si = en - fo
    return (MgO = mg, CaO = _gem(db, "di", P, T) - mg - 2si, FeO = _gem(db, "fa", P, T) - _gem(db, "fs", P, T) / 2)
end

# --- The buffer of one MAGEMin assemblage (db: the database it came from), NaN if it cannot be formed
function _carb_emog(o, db::Symbol, P, T)
    0 <= o.status <= 1 || return NaN                                      # -1 and > 1: not an equilibrium
    ix(n) = findfirst(==(n), o.oxides)
    Γ(n) = (i = ix(n); i === nothing ? NaN : 1e3o.Gamma[i])
    has(n) = (i = ix(n); i !== nothing && o.bulk[i] > 1e-6)
    sb = db === :sb24
    G  = (MgO = Γ("MgO"), CaO = Γ("CaO"), FeO = sb ? Γ("Fe") + Γ("O") : Γ("FeO"))
    if sb
        sil = any(n -> lowercase(n) in SILICA_PHASES, o.ph)
        a, b = _oxide_refs(:sb24, P, T, sil), _oxide_refs(:ume, P, T, sil)
        G = map((g, x, y) -> g - x + y, G, a, b)
    end
    ok  = (MgO = has("MgO"), CaO = has("CaO"), FeO = sb ? has("Fe") : has("FeO"))
    μC  = min(_gem(:ume, "gph", P, T), _gem(:ume, "diam", P, T))
    gO2 = Emblem.gibbs(T, Emblem.O2_DATA) - Emblem.T_REF * Emblem.O2_DATA.S     # H − TS, as the datasets
    RTl = Emblem.R_GAS * T * log(10)
    best = Inf
    for (n, x, y, z, c) in CARBONATES
        ((x > 0 && !ok.MgO) || (y > 0 && !ok.CaO) || (z > 0 && !ok.FeO)) && continue
        f = (_gem(:ume, n, P, T) - x * G.MgO - y * G.CaO - z * G.FeO - c * (μC + gO2)) / (c * RTl)
        isfinite(f) && (best = min(best, f))
    end
    return isfinite(best) ? best : NaN
end

# --- Buffered (ume/mbe) and sb24 values joined by the hand-over weight of the water records
_blend_emog(eu, es, w) = w >= 1 || !isfinite(eu) ? es : (w <= 0 || !isfinite(es) ? eu : (1 - w) * eu + w * es)


# --- Buffered upper-mantle runs along the activity nodes, at Fe³⁺/ΣFe R (MAGEMin outputs)
function _um_outs(p::Point, db::Symbol, pb, R, cs::CurveSettings)
    h2o = um_h2o_excess(cs, pb)
    x, ox = collect(um_bulk(p.solid, R, h2o)), collect(UM_OXIDES)
    if db === :mbe # mbe has no Cr2O3
        keep = ox .!= "Cr2O3"; x = x[keep]; ox = ox[keep]
    end
    n   = length(cs.la)
    return multi_point_minimization(fill(10p.P, n), fill(p.T - 273.15, n), _data(db); X = [x for _ in 1:n],
                                    Xoxides = ox, sys_in = "wt", B = exp.(cs.la), rm_list = _rm_list(db, cs.hydrous),
                                    name_solvus = true, progressbar = false)
end
Emblem._um_records(p::Point, db::Symbol, pb, R, cs::CurveSettings) =
    _check_anhydrous([_nam_record(o) for o in _um_outs(p, db, pb, R, cs)], cs.hydrous, "buffered records")

# --- Full record: sb24 scan over R (assemblages kept) + the buffered runs at Rsol where they apply
function Emblem._solid_record(p::Point, cs::CurveSettings)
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
    wd  = deep_weight(db, p.P, cs)
    uo  = wd < 1 ? _um_outs(p, db, pb, cs.Rsol, cs) : nothing
    um  = uo === nothing ? NAMRecord{Float64}[] : _check_anhydrous([_nam_record(o) for o in uo], cs.hydrous, "buffered records")
    # Carbonate-graphite buffer: sb24 at Rsol, the driest buffered run below the hand-over
    es  = _carb_emog(out[findfirst(==(cs.Rsol), Rs)], :sb24, p.P, p.T)
    eu  = uo === nothing ? NaN : _carb_emog(uo[1], db, p.P, p.T)
    scan = FeScan(scan.R, scan.w, scan.f, scan.metal, scan.w_floor, scan.qfm, _blend_emog(eu, es, wd))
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
    bulks = [collect(sb24_bulk(table_solid(x, sp.cs), R)) for R in sp.R, x in sp.X]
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

# --- carb pass: the carbonate-graphite buffer per sb24 node (sb24 at Rsol; the driest buffered run below the hand-over)
function _gen_carb!(sp::TableSpec, path, pr, chunk)
    ns    = nodes_sb24(sp)
    start = get(pr, :carb, 0)
    start >= ns && return 0
    E     = table_arrays(path, sp, :carb; write = true)[1]
    start == 0 && fill!(E, NaN)
    cs, R = sp.cs, sp.cs.Rsol
    sols  = [table_solid(x, cs) for x in sp.X]
    dbs   = [um_database(c, cs) for c in sols]
    CI    = CartesianIndices((length(sp.X), sp.nT, sp.nP, 3))
    t0    = time(); runs = 0
    println("carb pass: $(ns - start) nodes (one sb24 run each, one buffered run below the hand-over)")
    for c0 in start+1:chunk:ns
        nodes = CI[c0:min(c0 + chunk - 1, ns)]
        Pn = [grid_P(sp, I[4])[I[3]] for I in nodes]; Tn = [grid_T(sp, I[4])[I[2]] for I in nodes]
        osb = multi_point_minimization(10Pn, Tn .- 273.15, _data(:sb24); X = [collect(sb24_bulk(sols[I[1]], R)) for I in nodes],
                                       Xoxides = collect(SB24_OXIDES), sys_in = "wt", name_solvus = true, progressbar = false)
        runs += length(osb)
        wd  = [deep_weight(dbs[I[1]][1], Pn[n], cs) for (n, I) in enumerate(nodes)]
        eu  = fill(NaN, length(nodes))
        for db in (:ume, :mbe)
            sel = [n for (n, I) in enumerate(nodes) if dbs[I[1]][1] === db && wd[n] < 1]
            isempty(sel) && continue
            ox  = collect(UM_OXIDES); keep = db === :mbe ? ox .!= "Cr2O3" : trues(length(ox))
            h2o(pb) = um_h2o_excess(cs, pb)
            Xu  = [collect(um_bulk(sols[nodes[n][1]], R, h2o(dbs[nodes[n][1]][2])))[keep] for n in sel]
            ou  = multi_point_minimization(10Pn[sel], Tn[sel] .- 273.15, _data(db); X = Xu, Xoxides = ox[keep], sys_in = "wt",
                                           B = fill(exp(sp.la[1]), length(sel)), rm_list = _rm_list(db, cs.hydrous),
                                           name_solvus = true, progressbar = false)
            runs += length(ou)
            for (j, n) in enumerate(sel)
                eu[n] = _carb_emog(ou[j], db, Pn[n], Tn[n])
            end
        end
        for (n, I) in enumerate(nodes)
            E[I] = _blend_emog(eu[n], _carb_emog(osb[n], :sb24, Pn[n], Tn[n]), wd[n])
        end
        Mmap.sync!(E)
        pr[:carb] = last(c0:min(c0 + chunk - 1, ns))
        _write_header(path, sp, pr)
        _progress("carb", pr[:carb], ns, t0, start)
    end
    return runs
end

# --- carb gaps: from the nearest finite node (same X, sector)
function _fill_carb!(sp::TableSpec, path)
    E = table_arrays(path, sp, :carb; write = true)[1]
    n = 0
    for s in 1:3, iX in eachindex(sp.X), iP in 1:sp.nP, iT in 1:sp.nT
        isfinite(E[iX, iT, iP, s]) && continue
        jT, jP = _nearest((a, b) -> isfinite(E[iX, a, b, s]), iT, iP, sp.nT, sp.nP)
        jT == 0 || (E[iX, iT, iP, s] = E[iX, jT, jP, s]; n += 1)
    end
    Mmap.sync!(E)
    return n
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
        c   = table_solid(sp.X[iX], sp.cs)
        db  = um_database(c, sp.cs)[1]
        h2o = um_h2o_excess(sp.cs, sp.X[iX])
        ox  = collect(Emblem.UM_OXIDES); keep = db === :mbe ? ox .!= "Cr2O3" : trues(length(ox))
        bk  = [collect(um_bulk(c, R, h2o))[keep] for R in sp.Ru]
        Pv = Float64[]; Tv = Float64[]; Xv = Vector{Vector{Float64}}(); Bv = Float64[]
        for I in CI[c0:c1], ia in 1:na, iR in 1:nRu
            iT, iP, _ = Tuple(I)
            push!(Pv, 10um_P(sp)[iP]); push!(Tv, um_T(sp)[iT] - 273.15); push!(Xv, bk[iR]); push!(Bv, exp(sp.la[ia]))
        end
        out = multi_point_minimization(Pv, Tv, _data(db); X = Xv, Xoxides = ox[keep], sys_in = "wt", B = Bv,
                                       rm_list = _rm_list(db, sp.cs.hydrous), name_solvus = true, progressbar = false)
        runs += length(out)
        k = 0
        for I in CI[c0:c1], ia in 1:na, iR in 1:nRu
            k += 1
            iT, iP, _ = Tuple(I)
            rec = out[k].status <= 1 ? _nam_record(out[k]; unknown) : nothing
            _check_anhydrous((rec,), sp.cs.hydrous, "UM pass")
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

function Emblem._generate(sp::TableSpec, path, tables, chunk)
    pr = _read_header(path)[2]
    unknown = Set{String}()
    t0 = time()
    rs = (:fe in tables || :water in tables) ? _gen_sb24!(sp, path, pr, :fe in tables, :water in tables, chunk, unknown) : 0
    ru = :water in tables ? _gen_um!(sp, path, pr, chunk, unknown) : 0
    rc = :carb in tables ? _gen_carb!(sp, path, pr, chunk) : 0
    rs += rc
    filled = _fill!(sp, path, tables)
    fc = :carb in tables ? _fill_carb!(sp, path) : 0
    el = time() - t0
    println("done in $(_hms(el)): $rs sb24 + $ru buffered minimizations",
            rs + ru > 0 ? " ($(round(1e3el / (rs + ru); sigdigits = 3)) ms each on $(Threads.nthreads()) threads)" : "")
    println("filled: $(filled.fe_R) fe R-values, $(filled.fe_node) fe nodes, $(filled.qfm) QFM, $(filled.deep) sb24 ",
            "records, $(filled.um) buffered records, $fc carbonate buffers")
    isempty(unknown) || @warn "unclassified MAGEMin phases (nodes filled from neighbours): $(collect(unknown)); " *
                              "classify them in water_nam_laws.jl"
    return nothing
end


# Edge scout (scout_edges)
# ======================================================================================================

# --- Levels of an exotic composition E's edge slices against the line of cs: sb24 probe along both edges
#     (Emblem.SCOUT_PROBE), linear-interpolation misfit between the nodes 0, levels, 1 (RMS log10 fO2 + mode_weight ×
#     RMS phase-mode distance, each scaled by the vertex-only misfit, arcsine weights along y); the n levels (with the
#     fixed ones) of least misfit over the probe's y nodes, by exhaustive search
function Emblem._scout(cs::CurveSettings, E::SVector, n::Int, fixed::Vector{Float64})
    pb = Emblem.SCOUT_PROBE
    ys = sort(unique(vcat(collect(pb.y), fixed)))
    wy = [0 < y < 1 ? 1 / sqrt(y * (1 - y)) : 0.0 for y in ys]
    wy ./= sum(wy)
    probe = Dict(x => _scout_probe(table_solid(x, cs).w, E, ys, pb) for x in (0.0, 1.0))
    node(lv) = sort!(vcat(1, [findfirst(==(t), ys)::Int for t in lv], length(ys)))
    m0 = Dict(x => _scout_misfit(probe[x]..., wy, ys, node(Float64[])) for x in (0.0, 1.0))
    M0 = max(m0[0.0][1] + m0[1.0][1], eps()); F0 = max(m0[0.0][2] + m0[1.0][2], eps())
    J(lv) = sum(x -> (m = _scout_misfit(probe[x]..., wy, ys, node(lv)); pb.mode_weight * m[1] / M0 + m[2] / F0), (0.0, 1.0))
    cand = [y for y in pb.y if 0 < y < 1 && !(y in fixed)]
    best, Jb = Float64[], Inf
    for c in _combos(cand, n)
        j = J(vcat(fixed, c))
        j < Jb && (best = c; Jb = j)
    end
    return (levels = best, J = Jb, J_vertex = J(Float64[]), J_fixed = J(fixed))
end

# --- Phase modes (y node, P-T-R point, phase; fluids out, normalised) and log10 fO2 (y node, point) along the edge from
#     the line point L to E
function _scout_probe(L, E, ys, pb)
    Pv, Tv, Xv = Float64[], Float64[], Vector{Vector{Float64}}()
    for R in pb.R, P in pb.P, T in pb.T, y in ys
        push!(Pv, 10P); push!(Tv, T - 273.15)
        push!(Xv, collect(sb24_bulk(Composition((1 - y) * L + y * E), R)))
    end
    o = multi_point_minimization(Pv, Tv, _data(:sb24); X = Xv, Xoxides = collect(SB24_OXIDES), sys_in = "wt",
                                 name_solvus = true, progressbar = false)
    names = sort(unique(ph for r in o for ph in r.ph if !(ph in FLUID_PHASES)))
    ny = length(ys)
    M  = zeros(ny, length(o) ÷ ny, length(names))
    for (k, r) in enumerate(o)
        i, j = mod1(k, ny), (k - 1) ÷ ny + 1
        for (q, ph) in enumerate(r.ph)
            ph in FLUID_PHASES || (M[i, j, findfirst(==(ph), names)] += r.ph_frac_wt[q])
        end
        s = sum(view(M, i, j, :))
        s > 0 && (M[i, j, :] ./= s)
    end
    return M, reshape([r.fO2 for r in o], ny, :)
end

# --- Misfit of linear interpolation between the y nodes nd (indices): (RMS mode distance, RMS Δlog10 fO2), weights wy
function _scout_misfit(M, F, wy, ys, nd)
    em = ef = 0.0; nf = 0
    for i in eachindex(ys)
        k = clamp(searchsortedlast(nd, i), 1, length(nd) - 1)
        a, b = nd[k], nd[k+1]
        f = (ys[i] - ys[a]) / (ys[b] - ys[a])
        for j in axes(M, 2)
            d = 0.0
            for q in axes(M, 3)
                d += abs(M[i, j, q] - ((1 - f) * M[a, j, q] + f * M[b, j, q]))
            end
            em += wy[i] * (0.5d)^2
            e = F[i, j] - ((1 - f) * F[a, j] + f * F[b, j])
            isfinite(e) && (ef += wy[i] * e^2; nf += 1)
        end
    end
    return sqrt(em / size(M, 2)), nf == 0 ? 0.0 : sqrt(ef / (nf / length(ys)))
end

_combos(v, n) = n == 0 ? [Float64[]] : [vcat(v[i], c) for i in eachindex(v) for c in _combos(v[i+1:end], n - 1)]

end # module EmblemMAGEMinExt
