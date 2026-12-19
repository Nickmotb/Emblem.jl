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

# --- Everything composition- and activity-free at one (P, T): NAM laws (the slots in the mask m; 0 elsewhere), and with
#     NAM_DHMS in m the DHMS terms K&O G* and μ_H2O on the a_H2O map (NaN without: only _msh_pair reads them)
const NAM_LAW_KEYS = keys(nam_laws(1.0, 1600.0))
struct WaterPT{F<:Real}
    P::F
    T::F
    L::NamedTuple{NAM_LAW_KEYS,NTuple{length(NAM_LAW_KEYS),F}}  # nam_laws(P, T), in F
    Lslot::SVector{N_NAM,F}               # law per slot (pv, ppv set per record)
    G::NTuple{17,F}                       # K&O apparent G [J mol⁻¹]
    μ0::F                                 # μ_H2O of the map at a = 1 [J mol⁻¹]
end

#     Laws per slot, NAM_SLOTS order, in the laws' own number type (pv and ppv 0: set per record or per call)
@inline function nam_lslot(L)
    z = zero(L.ol)
    return SVector{N_NAM}(promote(L.ol, L.opx, L.opxAl, L.di, L.jd, L.cpxAl, L.grt, L.coe, L.pl, L.wa, L.ri, L.hpx,
                                  L.ak, L.st, L.apbo, z, z, L.mw, L.cf, L.capv, L.crst)...)
end

function water_pt(P, T, m::UInt32 = NAM_ALL)
    F  = float_type(P, T, 1.0)                     # Float64, or the duals of a dual (P, T)
    L  = NamedTuple{NAM_LAW_KEYS}(map(v -> convert(F, v), values(nam_laws(P, T, m))))
    Lslot = SVector{N_NAM,F}(nam_lslot(L))
    dh = (m & NAM_DHMS) != 0
    G  = dh ? ntuple(i -> convert(F, g_ko(KO17[i], P, T)), Val(17)) : ntuple(_ -> convert(F, NaN), Val(17))
    μ0 = convert(F, dh ? mu_h2o(P, T) + R_GAS * T * ln_ah2o(P, T, AH2O_MAP) : NaN)
    return WaterPT{F}(P, T, L, Lslot, G, μ0)
end
const WaterPTF = WaterPT{Float64}                  # Float64 type (workspace cache, GPU host stage)

# --- Placeholder (all NaN; no law evaluated): an empty workspace cache
function _wp_blank(::Type{F}) where {F}
    n = convert(F, NaN)
    return WaterPT{F}(n, n, NamedTuple{NAM_LAW_KEYS}(ntuple(_ -> n, Val(length(NAM_LAW_KEYS)))),
                      SVector{N_NAM,F}(ntuple(_ -> n, Val(N_NAM))), ntuple(_ -> n, Val(17)), n)
end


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
function _ko_law(q, wp::WaterPT{F}, alpv) where {F}
    L = wp.L
    q == 6  || q == 11 ? (L.wa, 1.0) :
    q == 7  || q == 12 ? (L.ri, 1.0) :
    q == 9             ? (L.ol, 1.0) :
    q == 10            ? (wp.P < 8 ? (L.opx, 1.0) : (L.hpx, 0.5)) :
    q == 13            ? (L.ak, 1.0) :
    q == 14            ? (alpv ? convert(F, BDG_W[1]) : L.pv, 0.5) :
    q == 15            ? (L.mw, 1.0) :
    q == 16            ? (L.st, 0.5) : (zero(F), 1.0)
end

# --- Stable MSH pair at activity a (0, 0 outside the DHMS range); ps: the record's pairs (msh_pairs!), same result.
#     cs, here and in the capacities below: the CurveSettings, or their numbers in a kernel (CurveNumbers)
@inline _dhms_range(r::NAMRecord, wp::WaterPT, cs) = !(wp.P > cs.PHmax || wp.T > cs.TDmax || r.nM <= 0)

@inline function _msh_G(wp::WaterPT, a, cs)
    μ = wp.μ0 + R_GAS * wp.T * log(a)
    return ntuple(i -> (i == 4 && wp.P > cs.PDmax) ? oftype(μ, 1e12) : wp.G[i] - KO17[i].h * μ, Val(17))
end

function _msh_pair(r::NAMRecord, wp::WaterPT, a, cs)
    _dhms_range(r, wp, cs) || return 0, 0, zero(r.nM), zero(r.nM)
    return msh_min(r.nM, r.nS, _msh_G(wp, a, cs), KO17)
end

function _msh_pair(ps::MSHPairs{F}, r::NAMRecord, wp::WaterPT, a, cs::CurveSettings) where {F}
    _dhms_range(r, wp, cs) || return 0, 0, zero(F), zero(F)
    return msh_min(ps, _msh_G(wp, a, cs))
end

@inline _has_dhms(i, j, ni, nj) = (i > 0 && KO_DHMS[i] && ni > 0) || (j > 0 && KO_DHMS[j] && nj > 0)
@inline _dhms_key(p) = _has_dhms(p...) ? (p[1], p[2]) : (0, 0)          # what the curve sees of a pair

# --- sb24 capacity [wt%] at activity a: NAM laws, the MSH-type phases rebuilt where a DHMS forms
function deep_capacity(r::NAMRecord, wp::WaterPT, a, cs, an = a .^ NAM_N)
    cs.dhms || return nam_water(r, wp, a, cs.alpv, r.W, an)
    return _deep_capacity(r, wp, a, cs, an, _msh_pair(r, wp, a, cs))
end

# --- Same, with the stable pair at a given
function _deep_capacity(r::NAMRecord, wp::WaterPT, a, cs, an, pair)
    C = nam_water(r, wp, a, cs.alpv, r.W, an)
    i, j, ni, nj = pair
    _has_dhms(i, j, ni, nj) || return C
    Mb = (r.mMS - MAGEMIN_MASS.SiO2 * r.nS) / r.nM                    # (Mg,Fe)O-part molar mass
    W = zero(C); wN = zero(C)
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
@inline function hyd_weight(T, cs)
    cs.Thyd_ramp > 0 || return T > cs.Thyd_max ? zero(T) : one(T)
    t = clamp((T - (cs.Thyd_max - cs.Thyd_ramp)) / (2cs.Thyd_ramp), zero(T), one(T))
    return 1 - t^2 * (3 - 2t)
end

# --- Buffered capacity [wt%] at node k (hydrous phases from the run itself, below their temperature limit)
@inline um_capacity(r::NAMRecord, wp::WaterPT, a, cs, an = a .^ NAM_N) =
    hyd_weight(wp.T, cs) * r.hyd + nam_water(r, wp, a, cs.alpv, r.W, an)


# Water: curve
# ======================================================================================================

# --- Weight of the sb24 capacity against the buffered one (hand-over)
function deep_weight(db::Symbol, P, cs::CurveSettings)
    lo, hi = db === :mbe ? cs.Pmbe : cs.Phand
    return clamp((P - lo) / (hi - lo), 0.0, 1.0)
end
# --- Of a record: its database's, or the exotic mixture's (the fractions' mix of each part's hand-over)
@inline deep_weight(rec::SolidRecord, cs::CurveSettings) = has_exotic(rec) ? rec.wd : deep_weight(rec.db, rec.P, cs)

# --- NAM slots a record weighs: its NAM terms and its MSH-type phases (the DHMS term's NAM part)
@inline function slot_mask(r::NAMRecord)
    m = UInt32(0)
    @inbounds for k in 1:N_NAM
        (r.W[k] != 0 || r.Wmsh[k] != 0) && (m |= nam_bit(k))
    end
    return m
end

# --- Laws of the K&O phases a DHMS pair can hold besides the DHMS (_ko_law)
const KO_PARTNER_MASK = nam_bit(NAM_SLOT.wa) | nam_bit(NAM_SLOT.ri) | nam_bit(NAM_SLOT.ol) | nam_bit(NAM_SLOT.opx) |
                        nam_bit(NAM_SLOT.hpx) | nam_bit(NAM_SLOT.ak) | nam_bit(NAM_SLOT.mw) | nam_bit(NAM_SLOT.st)

# --- DHMS terms and K&O partner laws where a record with MSH-type phases can form a DHMS (_msh_pair's range)
@inline ko_mask(r::NAMRecord, P, T, cs::CurveSettings) =
    cs.dhms && r.nM > 0 && P <= cs.PHmax && T <= cs.TDmax ? (KO_PARTNER_MASK | NAM_DHMS) : UInt32(0)

# --- NAM slots the curves and capacities of rec can read: the sb24 records above the hand-over (with the K&O partner
#     laws where a DHMS can form), the buffered records below it, and extra records (a buffered record at another
#     Fe³⁺/ΣFe). A law outside it has no weight anywhere, so water_pt(P, T, laws_needed(...)) gives the same results
function laws_needed(rec::SolidRecord, cs::CurveSettings, extra::NAMRecord...)
    wd = deep_weight(rec, cs)
    m  = UInt32(0)
    if wd > 0
        for r in rec.deep
            m |= slot_mask(r) | ko_mask(r, rec.P, rec.T, cs)
        end
    end
    if wd < 1
        for r in rec.um
            m |= slot_mask(r)
        end
    end
    for r in extra
        m |= slot_mask(r)
    end
    return m
end

# --- sb24 record at Fe³⁺/ΣFe R (linear between scan nodes, clamped): of a record, or of records deep on nodes Rs
deep_record(rec::SolidRecord, R) = deep_record(rec.deepR, rec.deep, R)
function deep_record(Rs, deep, R)
    R <= Rs[1] && return deep[1]
    R >= Rs[end] && return deep[end]
    k = searchsortedlast(Rs, R)
    return _mix(deep[k], deep[k+1], (R - Rs[k]) / (Rs[k+1] - Rs[k]))
end

# --- Solid water capacity at a_H2O = 1 [wt%], the assemblage at Fe³⁺/ΣFe R: the top node of water_curve
#     (um: the buffered record at a = 1 and R, unused above the hand-over); or from the record's parts (P, database,
#     sb24 records deep on nodes Rs)
top_capacity(rec::SolidRecord, um::NAMRecord, R, cs::CurveSettings, wp::WaterPT = water_pt(rec.P, rec.T)) =
    top_capacity(rec.P, deep_weight(rec, cs), rec.deepR, rec.deep, um, R, cs, wp)

top_capacity(P, db::Symbol, Rs, deep, um::NAMRecord, R, cs::CurveSettings, wp::WaterPT) =
    top_capacity(P, deep_weight(db, P, cs), Rs, deep, um, R, cs, wp)

# --- Same with the hand-over weight wd given (an exotic mixture's)
function top_capacity(P, wd::Real, Rs, deep, um::NAMRecord, R, cs::CurveSettings, wp::WaterPT)
    Cd = wd > 0 ? deep_capacity(deep_record(Rs, deep, R), wp, 1.0, cs) : zero(wd * um.hyd * wp.T)
    C  = wd >= 1 ? Cd : (1 - wd) * max(um_capacity(um, wp, 1.0, cs), 1e-10) + wd * Cd
    return max(C, 1e-10)
end

# --- Each pair's Σ n G = A − H μ at the curve's (P, T) (phase D above PDmax: G = 1e12, no μ term, as _msh_G)
function _msh_lines!(ps::MSHPairs, wp::WaterPT{F}, cs::CurveSettings) where {F}
    noD = wp.P > cs.PDmax
    @inbounds for k in 1:ps.n[]
        i, j = ps.i[k], ps.j[k]
        Gi, hi = i == 4 && noD ? (convert(F, 1e12), 0.0) : (wp.G[i], KO17[i].h)
        Gj, hj = j == 4 && noD ? (convert(F, 1e12), 0.0) : (wp.G[j], KO17[j].h)
        ps.A[k] = ps.ri[k] * Gi + ps.rj[k] * Gj
        ps.H[k] = ps.ri[k] * hi + ps.rj[k] * hj
        ps.D[k] = (KO_DHMS[i] && ps.ci[k] > 0) || (KO_DHMS[j] && ps.cj[k] > 0)
    end
    return ps
end

# --- No DHMS anywhere on the curve: every DHMS pair stays above the envelope of the others by a margin over the
#     curve's μ range, so the minimiser never picks one at any activity (the curve is the DHMS-free one, exactly).
#     DHMS line − envelope is convex, its minimum at an envelope breakpoint or an end: those are checked
function _dhms_absent(wb, ps::MSHPairs, wp::WaterPT, la)
    any(k -> ps.D[k], 1:ps.n[]) || return true
    μa, μb = wp.μ0 + R_GAS * wp.T * la[1], wp.μ0 + R_GAS * wp.T * la[end]
    msh_envelope!(wb.ept, wb.eact, ps, μa, μb, k -> !ps.D[k]) == 0 && return false
    @inbounds for μ in wb.ept
        N = convert(promote_type(eltype(ps.A), typeof(μ)), Inf)
        for k in 1:ps.n[]
            ps.D[k] || (N = min(N, ps.A[k] - ps.H[k] * μ))
        end
        tol = 1e-9 * (abs(N) + 1)
        for k in 1:ps.n[]
            ps.D[k] && ps.A[k] - ps.H[k] * μ <= N + tol && return false
        end
    end
    return true
end

# --- DHMS pair changes between adjacent nodes, as ramp nodes la* ± dhms_ramp (np: the pair at each node). A change
#     is the crossing of two pair lines (the envelope's breakpoint), accepted when it is the interval's only change
#     and the minimiser gives the expected pairs 1e-11 on either side; else (nearly parallel lines) bisection
function _dhms_breaks!(wb, ps::MSHPairs, r::NAMRecord, wp::WaterPT, la, cs::CurveSettings)
    out, np, pts, act = wb.brk, wb.np, wb.ept, wb.eact
    empty!(out)
    key(l) = _dhms_key(_msh_pair(ps, r, wp, exp(l), cs))
    RT = R_GAS * wp.T
    env = false
    for k in 1:length(la)-1
        lo, hi = la[k], la[k+1]
        klo, khi = _dhms_key(np[k]), _dhms_key(np[k+1])
        klo == khi && continue
        env || (msh_envelope!(pts, act, ps, wp.μ0 + RT * la[1], wp.μ0 + RT * la[end], _ -> true); env = true)
        b = convert(eltype(out), NaN); nch = 0; cur = klo
        for q in 2:length(act)
            l = (pts[q] - wp.μ0) / RT
            lo < l < hi || continue
            kq = ps.D[act[q]] ? (ps.i[act[q]], ps.j[act[q]]) : (0, 0)
            kq == cur && continue
            nch += 1; cur = kq; b = l
        end
        (nch == 1 && cur == khi && key(b - 1e-11) == klo && key(b + 1e-11) == khi) || (b = NaN)
        if isnan(b)
            for _ in 1:50 # bisection on the pair
                mid = (lo + hi) / 2
                key(mid) == klo ? (lo = mid) : (hi = mid)
            end
            b = convert(eltype(out), (lo + hi) / 2)
        end
        for l in (b - cs.dhms_ramp, b + cs.dhms_ramp)
            la[k] < l < la[k+1] && push!(out, l)
        end
    end
    return out
end

# --- Sorts a short vector in place (insertion sort, no scratch)
function _isort!(v::AbstractVector)
    for i in 2:length(v)
        x = v[i]; j = i - 1
        while j >= 1 && v[j] > x
            v[j+1] = v[j]; j -= 1
        end
        v[j+1] = x
    end
    return v
end

# --- Buffers of one water curve: its nodes and values, the DHMS break nodes, the buffered capacity on its nodes,
#     the record's MSH pairs, the pair at each activity node, a pair-line envelope
struct WaterBuffers{F<:Real}
    la::Vector{F}                   # ln a_H2O nodes of the curve (the settings' nodes and the DHMS ramp nodes)
    lC::Vector{F}                   # ln capacity at the nodes
    brk::Vector{F}                  # DHMS ramp nodes
    lCu::Vector{F}                  # ln buffered capacity on the record's activity nodes
    an::Vector{SVector{N_NAM,Float64}}  # a .^ NAM_N at the settings' activity nodes
    anla::Vector{Float64}           # the nodes an was built at
    ps::MSHPairs{F}                 # pairs that can hold the record's MgO, SiO2
    np::Vector{Tuple{Int,Int,F,F}}  # stable pair at each settings node
    ept::Vector{F}                  # envelope breakpoints (μ)
    eact::Vector{Int}               # line active from each
end
WaterBuffers(n::Integer) = WaterBuffers{Float64}(n)
function WaterBuffers{F}(n::Integer) where {F<:Real}  # n activity nodes
    m = n + 2(n - 1)               # at most 2 ramp nodes per interval
    z = zero(F)
    return WaterBuffers{F}(sizehint!(F[], m), sizehint!(F[], m), sizehint!(F[], 2(n - 1)), sizehint!(F[], n),
                           sizehint!(SVector{N_NAM,Float64}[], n), sizehint!(Float64[], n), MSHPairs{F}(),
                           fill((0, 0, z, z), n), sizehint!(F[], 138), sizehint!(Int[], 137))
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
water_curve(rec::SolidRecord{F}, R, cs::CurveSettings) where {F} =
    water_curve!(WaterBuffers{promote_type(F, typeof(R))}(length(cs.la)), rec, R, cs)

# --- Same, built in the buffers wb; wp: water_pt at the record's (P, T)
function water_curve!(wb::WaterBuffers, rec::SolidRecord, R, cs::CurveSettings, wp::WaterPT = water_pt(rec.P, rec.T))
    wd = deep_weight(rec, cs)
    wd < 1 && rec.la != cs.la && throw(ArgumentError("record activity nodes differ from the settings"))
    r  = deep_record(rec, R)
    la = copyto!(resize!(wb.la, length(cs.la)), cs.la)
    # DHMS term: the record's MSH pairs once; skipped where no DHMS can be stable at any activity of the curve;
    # else the pair at each node once (shared by the break search and the capacities)
    ps = wb.ps
    dh = wd > 0 && cs.dhms && _dhms_range(r, wp, cs)
    if dh
        _msh_lines!(msh_pairs!(ps, r.nM, r.nS, KO17), wp, cs)
        dh = !_dhms_absent(wb, ps, wp, cs.la)
    end
    if dh
        length(wb.np) == length(cs.la) || resize!(wb.np, length(cs.la))
        for k in eachindex(cs.la)
            wb.np[k] = _msh_pair(ps, r, wp, exp(cs.la[k]), cs)
        end
        cs.dhms_breaks && _isort!(append!(la, _dhms_breaks!(wb, ps, r, wp, cs.la, cs)))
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
        Cd = zero(eltype(C))
        if wd > 0
            a = exp(l); anl = base ? SVector{N_NAM,typeof(a)}(an[j]) : a .^ NAM_N
            Cd = dh ? _deep_capacity(r, wp, a, cs, anl, base ? wb.np[j] : _msh_pair(ps, r, wp, a, cs)) :
                      nam_water(r, wp, a, cs.alpv, r.W, anl)            # = deep_capacity without a DHMS
        end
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
