# Live MAGEMin calls for one point: the sb24 Fe scan (with its assemblages) and the aH2O-buffered ume/mbe runs.
# ======================================================================================================
# ======================================================================================================
module EMBLEMMAGEMinExt

using EMBLEM, MAGEMin_C
using EMBLEM: Point, Composition, SVector, CurveSettings, NAMRecord, FeScan, SolidRecord, N_NAM, NAM_SLOT,
              NAM_PHASE, DRY_PHASES, FLUID_PHASES, MSH_PHASES, METAL_PHASES, MAGEMIN_MASS, SB24_OXIDES, UM_OXIDES,
              H2O_EXCESS, sb24_bulk, um_bulk, excess_O, metal_floor, rasinh_space, um_database, deep_weight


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

function _nam_record(o)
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
            error("MAGEMin phase \"$ph\" is neither a NAM, hydrous, dry nor fluid phase: classify it in water_laws.jl")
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
    return SolidRecord(p.P, p.T, scan, deep, db, pb, isempty(um) ? Float64[] : copy(cs.la), um, cs.Rsol)
end

end # module EMBLEMMAGEMinExt
