# Curve assembly: raw records → SolidFeCurve and SolidWaterCurve, and the Fe³⁺/ΣFe of a solution.
# ======================================================================================================
# ======================================================================================================


# Redox
# ======================================================================================================

"""
    fe_curve(scan::FeScan) -> SolidFeCurve

Oxybarometer curve per gram of solid; log10 fO2 repaired to non-decreasing (isotonic) where MAGEMin dips.
"""
fe_curve(s::FeScan) = SolidFeCurve(copy(s.w), issorted(s.f) ? copy(s.f) : isotonic(s.f), copy(s.metal), s.w_floor, s.qfm, s.emog)

"""
    solid_R(scan::FeScan, t::SolidIronTerm, f) -> R

Signed Fe³⁺/ΣFe of the solid at log10 fO2 `f`: inverse of the scan inside it, O/stoich on the continuation above.
"""
solid_R(scan::FeScan, t::SolidIronTerm, f) = solid_R(scan.R, scan.w, t, f)

# --- On the scan's nodes R and loads w (any vectors: also a GPU batch's host copy of the curve)
function solid_R(Rn::AbstractVector, wn::AbstractVector, t::SolidIronTerm, f)
    s = oxygen(t, f)                                     # [g O g⁻¹ point]
    w = s / t.Ms
    w > wn[end] && return clamp(s / t.stoich, Rn[end], one(w))       # no Float64 literal: also runs in kernels
    w <= wn[1] && return Rn[1]
    k = searchsortedlast(wn, w)
    return Rn[k] + (Rn[k+1] - Rn[k]) * (w - wn[k]) / (wn[k+1] - wn[k])
end


# Water: per (P, T) layer
# ======================================================================================================

# --- Everything composition- and activity-free at one (P, T): NAM laws, K&O G*, μ_H2O on the a_H2O map
struct WaterPT{L}
    P::Float64
    T::Float64
    L::L                                  # nam_laws(P, T)
    Lslot::SVector{N_NAM,Float64}         # law per slot (pv, ppv set per record)
    G::NTuple{17,Float64}                 # K&O apparent G [J mol⁻¹]
    μ0::Float64                           # μ_H2O of the map at a = 1 [J mol⁻¹]
end

function water_pt(P, T)
    L = nam_laws(P, T)
    Lslot = SVector{N_NAM,Float64}(L.ol, L.opx, L.opxAl, L.di, L.jd, L.cpxAl, L.grt, L.coe, L.pl, L.wa, L.ri, L.hpx,
                                   L.ak, L.st, L.apbo, 0.0, 0.0, L.mw, L.cf, L.capv, L.crst)
    G = ntuple(i -> g_ko(KO17[i], P, T), Val(17))
    μ0 = mu_h2o(P, T) + R_GAS * T * ln_ah2o(P, T, AH2O_MAP)
    return WaterPT(Float64(P), Float64(T), L, Lslot, G, μ0)
end
const WaterPTF = typeof(water_pt(1.0, 1600.0))     # concrete type (workspace cache)


# Water: per record and activity
# ======================================================================================================

# --- NAM water [wt%] of the weights W at activity a (an: a .^ NAM_N, precomputed at fixed nodes)
function nam_water(r::NAMRecord, wp::WaterPT, a, alpv, W = r.W, an = a .^ NAM_N)
    L = wp.L
    C = sum(W .* wp.Lslot .* an)
    pv  = alpv ? bdg_h2o(r.pv_al) : L.pv
    ppv = (alpv ? bdg_h2o(r.ppv_al) : L.pv) * (r.ppv_xal * L.rAl + (1 - r.ppv_xal) * L.rNo)
    return C + (W[NAM_SLOT.pv] * pv + W[NAM_SLOT.ppv] * ppv) * sqrt(a)
end

# --- NAM law (value, exponent) of the anhydrous K&O phases (hen: opx below 8 GPa, hpx above)
function _ko_law(q, wp::WaterPT, alpv)
    L = wp.L
    q == 6  || q == 11 ? (L.wa, 1.0) :
    q == 7  || q == 12 ? (L.ri, 1.0) :
    q == 9             ? (L.ol, 1.0) :
    q == 10            ? (wp.P < 8 ? (L.opx, 1.0) : (L.hpx, 0.5)) :
    q == 13            ? (L.ak, 1.0) :
    q == 14            ? (alpv ? BDG_W[1] : L.pv, 0.5) :
    q == 15            ? (L.mw, 1.0) :
    q == 16            ? (L.st, 0.5) : (0.0, 1.0)
end

# --- Stable MSH pair at activity a (0, 0 outside the DHMS range)
function _msh_pair(r::NAMRecord, wp::WaterPT, a, cs::CurveSettings)
    (wp.P > cs.PHmax || wp.T > cs.TDmax || r.nM <= 0) && return 0, 0, 0.0, 0.0
    μ = wp.μ0 + R_GAS * wp.T * log(a)
    G = ntuple(i -> (i == 4 && wp.P > cs.PDmax) ? 1e12 : wp.G[i] - KO17[i].h * μ, Val(17))
    return msh_min(r.nM, r.nS, G, KO17)
end

@inline _has_dhms(i, j, ni, nj) = (i > 0 && KO_DHMS[i] && ni > 0) || (j > 0 && KO_DHMS[j] && nj > 0)

# --- sb24 capacity [wt%] at activity a: NAM laws, the MSH-type phases rebuilt where a DHMS forms
function deep_capacity(r::NAMRecord, wp::WaterPT, a, cs::CurveSettings, an = a .^ NAM_N)
    C = nam_water(r, wp, a, cs.alpv, r.W, an)
    cs.dhms || return C
    i, j, ni, nj = _msh_pair(r, wp, a, cs)
    _has_dhms(i, j, ni, nj) || return C
    Mb = (r.mMS - MAGEMIN_MASS.SiO2 * r.nS) / r.nM                    # (Mg,Fe)O-part molar mass
    W = 0.0; wN = 0.0
    for (q, n) in ((i, ni), (j, nj))
        p = KO17[q]
        if KO_DHMS[q]
            W += n * p.h * MAGEMIN_MASS.H2O
        else
            v, e = _ko_law(q, wp, cs.alpv)
            wN += n * (p.m * Mb + MAGEMIN_MASS.SiO2 * p.s) * v * a^e
        end
    end
    return (100W + wN + C - nam_water(r, wp, a, cs.alpv, r.Wmsh, an)) / (1 + W)
end

# --- Weight of the hydrous phases' water at T: 1 below Thyd_max − Thyd_ramp, 0 above Thyd_max + Thyd_ramp (C¹
#     smoothstep). The buffered runs exclude melt, so MAGEMin keeps humite-group phases and amphiboles stable far
#     above their breakdown; their stoichiometric water would floor the capacity at any a_H2O
@inline function hyd_weight(T, cs::CurveSettings)
    cs.Thyd_ramp > 0 || return T > cs.Thyd_max ? zero(T) : one(T)
    t = clamp((T - (cs.Thyd_max - cs.Thyd_ramp)) / (2cs.Thyd_ramp), zero(T), one(T))
    return 1 - t^2 * (3 - 2t)
end

# --- Buffered capacity [wt%] at node k (hydrous phases from the run itself, below their temperature limit)
@inline um_capacity(r::NAMRecord, wp::WaterPT, a, cs::CurveSettings, an = a .^ NAM_N) =
    hyd_weight(wp.T, cs) * r.hyd + nam_water(r, wp, a, cs.alpv, r.W, an)


# Water: curve
# ======================================================================================================

# --- Weight of the sb24 capacity against the buffered one (hand-over)
function deep_weight(db::Symbol, P, cs::CurveSettings)
    lo, hi = db === :mbe ? cs.Pmbe : cs.Phand
    return clamp((P - lo) / (hi - lo), 0.0, 1.0)
end

# --- sb24 record at Fe³⁺/ΣFe R (linear between scan nodes, clamped)
function deep_record(rec::SolidRecord, R)
    Rs = rec.deepR
    R <= Rs[1] && return rec.deep[1]
    R >= Rs[end] && return rec.deep[end]
    k = searchsortedlast(Rs, R)
    return _mix(rec.deep[k], rec.deep[k+1], (R - Rs[k]) / (Rs[k+1] - Rs[k]))
end

# --- Solid water capacity at a_H2O = 1 [wt%], the assemblage at Fe³⁺/ΣFe R: the top node of water_curve
#     (um: the buffered record at a = 1 and R, unused above the hand-over)
function top_capacity(rec::SolidRecord, um::NAMRecord, R, cs::CurveSettings, wp::WaterPT = water_pt(rec.P, rec.T))
    wd = deep_weight(rec.db, rec.P, cs)
    Cd = wd > 0 ? deep_capacity(deep_record(rec, R), wp, 1.0, cs) : 0.0
    C  = wd >= 1 ? Cd : (1 - wd) * max(um_capacity(um, wp, 1.0, cs), 1e-10) + wd * Cd
    return max(C, 1e-10)
end

# --- Exact DHMS pair changes between adjacent nodes, as ramp nodes la* ± dhms_ramp
function _dhms_breaks!(out::Vector{Float64}, r::NAMRecord, wp::WaterPT, la, cs::CurveSettings)
    empty!(out)
    key(l) = (p = _msh_pair(r, wp, exp(l), cs); _has_dhms(p...) ? (p[1], p[2]) : (0, 0))
    for k in 1:length(la)-1
        lo, hi = la[k], la[k+1]
        klo, khi = key(lo), key(hi)
        klo == khi && continue
        for _ in 1:50 # bisection on the pair
            mid = (lo + hi) / 2
            key(mid) == klo ? (lo = mid) : (hi = mid)
        end
        b = (lo + hi) / 2
        for l in (b - cs.dhms_ramp, b + cs.dhms_ramp)
            la[k] < l < la[k+1] && push!(out, l)
        end
    end
    return out
end

# --- Sorts a short vector in place (insertion sort, no scratch)
function _isort!(v::Vector{Float64})
    for i in 2:length(v)
        x = v[i]; j = i - 1
        while j >= 1 && v[j] > x
            v[j+1] = v[j]; j -= 1
        end
        v[j+1] = x
    end
    return v
end

# --- Buffers of one water curve: its nodes and values, the DHMS break nodes, the buffered capacity on its nodes
struct WaterBuffers
    la::Vector{Float64}             # ln a_H2O nodes of the curve
    lC::Vector{Float64}             # ln capacity at the nodes
    brk::Vector{Float64}            # DHMS ramp nodes
    lCu::Vector{Float64}            # ln buffered capacity on the record's activity nodes
    an::Vector{SVector{N_NAM,Float64}}  # a .^ NAM_N at the settings' activity nodes
    anla::Vector{Float64}           # the nodes an was built at
end
function WaterBuffers(n::Integer)  # n activity nodes
    m = n + 2(n - 1)               # at most 2 ramp nodes per interval
    return WaterBuffers(sizehint!(Float64[], m), sizehint!(Float64[], m), sizehint!(Float64[], 2(n - 1)),
                        sizehint!(Float64[], n), sizehint!(SVector{N_NAM,Float64}[], n), sizehint!(Float64[], n))
end

# --- a .^ NAM_N at the activity nodes la, rebuilt only when la changes (the same for every point)
function _node_powers!(wb::WaterBuffers, la)
    wb.anla == la && return wb.an
    resize!(wb.an, length(la))
    for k in eachindex(la)
        wb.an[k] = exp(la[k]) .^ NAM_N
    end
    copyto!(resize!(wb.anla, length(la)), la)
    return wb.an
end

"""
    water_curve(rec::SolidRecord, R, cs::CurveSettings) -> SolidWaterCurve

Solid water capacity C(a_H2O) at the record's (P, T) with the sb24 assemblage taken at Fe³⁺/ΣFe `R`.
"""
water_curve(rec::SolidRecord, R, cs::CurveSettings) = water_curve!(WaterBuffers(length(cs.la)), rec, R, cs)

# --- Same, built in the buffers wb; wp: water_pt at the record's (P, T)
function water_curve!(wb::WaterBuffers, rec::SolidRecord, R, cs::CurveSettings, wp::WaterPT = water_pt(rec.P, rec.T))
    wd = deep_weight(rec.db, rec.P, cs)
    wd < 1 && rec.la != cs.la && throw(ArgumentError("record activity nodes differ from the settings"))
    r  = deep_record(rec, R)
    la = copyto!(resize!(wb.la, length(cs.la)), cs.la)
    if wd > 0 && cs.dhms && cs.dhms_breaks
        _isort!(append!(la, _dhms_breaks!(wb.brk, r, wp, cs.la, cs)))
    end
    an = _node_powers!(wb, cs.la)
    # Buffered capacity on its own nodes (= the settings' nodes), log-log in between
    lCu = resize!(wb.lCu, wd < 1 ? length(rec.la) : 0)
    for k in eachindex(lCu)
        lCu[k] = log(max(um_capacity(rec.um[k], wp, exp(rec.la[k]), cs, an[k]), 1e-10))
    end
    C = resize!(wb.lC, length(la))
    j = 1                                                               # next settings node in la
    for (i, l) in enumerate(la)
        base = j <= length(cs.la) && l == cs.la[j]                      # ramp nodes lie strictly between them
        Cd = wd > 0 ? deep_capacity(r, wp, exp(l), cs, base ? an[j] : exp(l) .^ NAM_N) : 0.0
        j += base
        if wd >= 1
            C[i] = Cd
        else
            k  = clamp(searchsortedlast(rec.la, l), 1, length(rec.la) - 1)
            Cu = exp(lCu[k] + (lCu[k+1] - lCu[k]) * (l - rec.la[k]) / (rec.la[k+1] - rec.la[k]))
            C[i] = (1 - wd) * Cu + wd * Cd
        end
    end
    for k in length(C)-1:-1:1                                           # never rises as a falls
        C[k] = min(C[k], C[k+1])
    end
    for k in eachindex(C)
        C[k] = log(max(C[k], 1e-10))
    end
    return SolidWaterCurve(la, C)
end
