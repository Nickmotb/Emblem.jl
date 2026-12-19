# The joined melt beside its solid: silicate + carbonate + water + CO2 and CO molecules in one liquid.
#   The melt's matrix is silicate oxygens and carbonate units, κ: the silicate share of it.
#   Water:      the water law (melt_water.jl) of a matrix that is κ silicate: cost κL, OH on its silicate oxygens (κK2); its
#               ceiling and its merging follow from (κL, κK2).
#   Carbonate:  r/(1 − r) = [dry law] exp(A L φw) σ        φw: share of water by size, σ: share of the silicate oxygens OH has not
#               taken (dry law: carbon.jl, melt with its solid);   κ = Ot (1 − r)/(Ot (1 − r) + r)
#   CO2 and CO molecules: X = a exp(−C m² − (C − κL) m φw), m = 1 − φw: their cost falls as the melt fills with water; traces
#               that do not act back.
# One unknown (κ: G(κ) = κ − κ̂(n(κ)) = 0), the water root inside it. Without carbon: the water law; without water: the dry
# carbon laws. Near the merging G can have several roots (a wet liquid makes carbonate cheap and carbonate makes water cheap):
# the melt takes the most silicate one (the largest root).
# Within one point it remembers its last state (warm start of the next call) and its calls (budget): MeltMemory, the caller's.
# ======================================================================================================
# ======================================================================================================

const MELT_GUEST_PMAX = 25.0              # GPa: CO2 and CO molecules to here (their pure fluid is outside EMBLEM's range above)
const MELT_CO2_COST   = 3.0               # cost of a CO2 molecule over CO's [RT]: basalt glasses show no molecular CO2
const JM_NCH          = 16                # Chebyshev terms of the coexistence series in κ
const JM_BUDGET       = 20_000            # melt calls per point; past it the melt gives NaN (the point fails, never another law)

# --- Chebyshev nodes of the series in w ∈ (0, 1), and the transform from node values to coefficients (each also in Float32)
const JM_U     = ntuple(j -> (1 + cos(π * (j - 0.5) / JM_NCH)) / 2, Val(JM_NCH))
const JM_DCT   = SMatrix{JM_NCH,JM_NCH}([2 / JM_NCH * cos(π * (k - 1) * (j - 0.5) / JM_NCH) for k in 1:JM_NCH, j in 1:JM_NCH])
const JM_U32   = map(Float32, JM_U)
const JM_DCT32 = map(Float32, JM_DCT)
@inline jm_nodes(::Type{Float32}) = JM_U32
@inline jm_nodes(::Type) = JM_U
@inline jm_dct(::Type{Float32}) = JM_DCT32
@inline jm_dct(::Type) = JM_DCT

struct JoinedMeltTerm{F<:Real,M}
    n_ox::F                     # melt oxide moles [mol / g point]
    Ot::F                       # oxygens of the dry melt per oxide mole
    A::F                        # the water law (melt_water.jl): size of the silicate unit,
    L::F                        #   cost of water in the dry melt [RT],
    K2::F                       #   H2O + O = 2 OH
    C2::F                       # cost of a CO2 molecule in the dry melt [RT]
    C1::F                       # cost of a CO molecule in the dry melt [RT]
    lR::F                       # ln(K′ f G) of CO2 at aC = fO2 = 1 (the dry law's ln r where dilute)
    lRa::F                      # ln a of the carbonate at aC = fO2 = 1
    l2m::F                      # ln(f/f° pure) of CO2 at aC = fO2 = 1
    l1m::F                      # ln(f/f° pure) of CO at aC = fO2 = 1
    mol::Bool                   # CO2 and CO as molecules too
    κs::F                       # the matrix's merging: κL = Lc(κK2) (2: none, the melt mixes with water at every κ)
    lab::F                      # lowest ln a at which two liquids coexist, over κ (Inf: none)
    mem::M                      # its memory within the point (MeltMemory; nothing: none, every call cold and no budget)
end


# Memory within one point
# ======================================================================================================

"""
    MeltMemory([F = Float64[, n = 1]])

What the joined melt keeps between its calls within one point, at place `k` of arrays the caller owns (a workspace: one
place; a batch: one per slot): its calls (the budget), the last n of the water root and the last water-poor (κ, ln n)
(warm starts), and the series of the two liquids in κ (solved when first needed; kept while L and K2 stay the same).
One per task, never shared.
"""
struct MeltMemory{C<:AbstractVector{<:Integer},N<:AbstractVector,W<:AbstractVector,S<:AbstractVector}
    calls::C                    # melt calls of the point
    nc::N                       # last n of the water root
    warm::W                     # (valid, L, lR of the term, κ, ln n): last water-poor state
    series::S                   # (L, K2, series of the two liquids in κ: jm_coex_series)
    k::Int                      # the point's place in them
end

@inline _jm_cold(::Type{F}) where {F} = (false, zero(F), zero(F), zero(F), zero(F))

function MeltMemory(::Type{F} = Float64, n::Integer = 1) where {F<:AbstractFloat}
    nan = convert(F, NaN)
    return MeltMemory(zeros(Int, n), fill(nan, n), fill(_jm_cold(F), n), fill((nan, nan, ntuple(_ -> zero(F), Val(3JM_NCH))), n), 1)
end

# --- The same arrays at place k
@inline MeltMemory(m::MeltMemory, k::Integer) = MeltMemory(m.calls, m.nc, m.warm, m.series, Int(k))

# --- A memory on the host, in plain arrays (a workspace's: Float64; a batch's: its precision)
const HostMeltMemory{F} = MeltMemory{Vector{Int},Vector{F},Vector{Tuple{Bool,F,F,F,F}},Vector{Tuple{F,F,NTuple{3JM_NCH,F}}}}

Adapt.@adapt_structure MeltMemory

# --- Number type it stores (primal values)
@inline _jm_type(m::MeltMemory) = eltype(m.nc)
@inline _jm_put(m::MeltMemory, v) = convert(_jm_type(m), primal(v))

# --- A new point: no warm state, no calls (the series stays: it belongs to its L and K2)
@inline jm_reset!(::Nothing) = nothing
@inline function jm_reset!(m::MeltMemory)
    m.calls[m.k] = 0; m.nc[m.k] = NaN; m.warm[m.k] = _jm_cold(_jm_type(m))
    return nothing
end

# --- One more call: is the point's budget spent?
@inline jm_spent!(::Nothing) = false
@inline jm_spent!(m::MeltMemory) = (m.calls[m.k] += 1) > JM_BUDGET


# Term
# ======================================================================================================

# --- ln f [bar] of pure CO2 and pure CO (ZD09 + the pure-species shift)
@inline function _lnf_pure_CO2_CO(Pbar, T, dlnφ)
    F  = float_type(Pbar, T)
    x2 = SVector{N_SPECIES,F}(ntuple(i -> i == SP.CO2 ? one(F) : zero(F), Val(N_SPECIES)))
    x1 = SVector{N_SPECIES,F}(ntuple(i -> i == SP.CO ? one(F) : zero(F), Val(N_SPECIES)))
    return log(Pbar) + zd09(x2, Pbar, T).lnφ[SP.CO2] + dlnφ[SP.CO2], log(Pbar) + zd09(x1, Pbar, T).lnφ[SP.CO] + dlnφ[SP.CO]
end

# --- κs: Newton on m(κ) = κL − Lc(κK2) from κ = 1 (m is convex past κ = Lc/L: it comes down to the root from above)
function jm_star(L, K2)
    m(κ) = κ * L - mw_crit_at(κ * K2)[1]
    o = one(L); m(o) <= 0 && return 2o
    κ = o
    for _ in 1:30
        s = m(κ) / ForwardDiff.derivative(m, κ); κ -= s; abs(s) < mw_tol(s, 1e-15) && break
    end
    return κ
end

function JoinedMeltTerm(p::Point, pc::PointConstants, s::Settings, w::MeltWaterTerm = MeltWaterTerm(p, pc, s), mem = MeltMemory())
    n    = oxide_moles(p.melt)
    sn   = sum(n)
    X    = melt_network(n)
    Ot   = melt_oxygens(n) / sn
    live = !no_melt(p)                                                    # no melt: the pure gases and the merging are not read
    mol  = p.P <= convert(float_type(p.P), MELT_GUEST_PMAX)
    G    = promote_type(typeof(w.L), typeof(pc.lnB_CO2), typeof(p.phi), typeof(X.Ca))
    Pbar = max(p.P * convert(float_type(p.P), GPA_TO_BAR), one(float_type(p.P)))           # from 1 bar (ln f° of the pure gases)
    l2p, l1p = mol && live ? _lnf_pure_CO2_CO(Pbar, p.T, pc.dlnφ) : (zero(G), zero(G))
    C1   = mol ? max(zero(G), log(Ot) - (pc.lnB_CO - pc.lnK[SP.CO]) - l1p) : zero(G)
    lR   = pc.lnB_CO2 + _law(typeof(X.Ca), MELT_C.CO2.cCa) * X.Ca + ln_carbonate_sites(X.N, X.M)
    κs   = live ? jm_star(w.L, w.K2) : 2one(w.L)
    return JoinedMeltTerm{G,typeof(mem)}(p.phi * sn, Ot, w.A, w.L, w.K2, C1 + convert(G, MELT_CO2_COST), C1, lR, pc.lnB_liq,
                                         pc.lnK[SP.CO2] - l2p, pc.lnK[SP.CO] - l1p, mol, κs, jm_lowest(κs, w), mem)
end

# --- Lowest coexistence ln a over κ: at the merging (the critical point there; the two liquids' ln a rises with κ from it),
#     with the full melt's at κ = 1 as a guard. No merging: Inf
@inline function jm_lowest(κs, w::MeltWaterTerm)
    κs < 1 || return oftype(κs, Inf)
    cr = mw_crit_at(κs * w.K2)
    lb = mw_water(cr[2], κs * w.L, κs * w.K2, w.A)[1]
    return isnan(w.lafull) ? lb : min(lb, w.lafull)
end


# The melt at (n, κ)
# ======================================================================================================

@inline function _jm_waterside(n, t::JoinedMeltTerm, κ)
    q = n + t.A * (1 - n); s = mw_species(n, κ * t.K2)
    return (φw = n / q, σ = s.XO / (s.XO + s.XOH / 2), Xm = s.Xm, XOH = s.XOH)
end

# --- ln r of the carbonate at (n, κ); l2 = x + ln 10 f
@inline function jm_lnr(n, κ, t::JoinedMeltTerm, l2)
    w = _jm_waterside(n, t, κ)
    return min(ln_carbonate_open(l2 + t.lR + t.A * t.L * w.φw + log(w.σ), l2 + t.lRa + zero(n * κ)), oftype(w.φw, -1e-9))
end

# --- κ of a carbonate ln r
@inline jm_kappa(lr, t::JoinedMeltTerm) = (r = exp(lr); s = t.Ot * (-expm1(lr)); s / (s + r))

# --- amounts [mol C/g, C as CO2 or carbonate, mol H/g, H as molecules/g]
@inline function jm_amounts(t::JoinedMeltTerm, κ, n, l2, l1)
    w = _jm_waterside(n, t, κ); r = exp(jm_lnr(n, κ, t, l2)); M = t.Ot * (1 - r) + r; W = n / (1 - n) * M; m = 1 - w.φw
    c = o = zero(W)
    if t.mol
        G = κ * t.L * m * w.φw; N = M / (1 - n)
        c = N * exp(min(l2 + t.l2m, zero(W)) - t.C2 * m + G); o = N * exp(min(l1 + t.l1m, zero(W)) - t.C1 * m + G)
    end
    return t.n_ox * (r + c + o), t.n_ox * (r + c), 2t.n_ox * W, 2t.n_ox * W * w.Xm / n
end


# Water of the matrix κ
# ======================================================================================================

# --- The two liquids at κ: (ln a, ln poor, ln(1 − rich)); at the merging: its critical point
@inline function jm_coex_node(t::JoinedMeltTerm, κ)
    L = κ * t.L; K = κ * t.K2; cr = mw_crit_at(K)
    c = mw_coexist_fast(L, K, t.A, cr...)
    return c === nothing ? (mw_water(cr[2], L, K, t.A)[1], log(cr[2]), log(1 - cr[2])) : (c.la, log(c.poor), log(1 - c.rich))
end

# --- Their three series against κ (Chebyshev in w = √((κ − κs)/(1 − κs)); the ln a one good to ~1e-4)
function jm_coex_series(t::JoinedMeltTerm, ::Type{S}) where {S}
    U = jm_nodes(typeof(primal(t.κs))); M = jm_dct(S)
    v = ntuple(j -> map(x -> convert(S, primal(x)), jm_coex_node(t, t.κs + (1 - t.κs) * U[j]^2)), Val(JM_NCH))
    a = M * SVector(map(x -> x[1], v))
    b = M * SVector(map(x -> x[2], v))
    c = M * SVector(map(x -> x[3], v))
    return NTuple{3JM_NCH,S}((Tuple(a)..., Tuple(b)..., Tuple(c)...))
end

# --- The term's series from the memory m: solved once per (L, K2), when first needed
@inline function jm_series(t::JoinedMeltTerm, m::MeltMemory)
    c = m.series[m.k]
    c[1] == t.L && c[2] == t.K2 && return c[3]
    S = _jm_type(m)
    q = jm_coex_series(t, S)::NTuple{3JM_NCH,S}
    m.series[m.k] = (_jm_put(m, t.L), _jm_put(m, t.K2), q)
    return q
end

# --- One of the series (o: its offset in q) at κ
@inline function jm_cheb(t::JoinedMeltTerm, q, o, κ)
    w = sqrt(max(κ - t.κs, zero(κ)) / (1 - t.κs)); x = 2min(w, one(w)) - 1; b1 = b2 = zero(x)
    @inbounds for m in JM_NCH:-1:2; b1, b2 = 2x * b1 - b2 + q[o+m], b1; end
    return x * b1 - b2 + @inbounds(q[o+1]) / 2
end

# --- Is la more than 1e-3 below the coexistence ln a at κ? Below the lowest one: no series needed (most dry points never
#     solve it); else the series (without a memory: the two liquids themselves)
@inline function jm_below(t::JoinedMeltTerm, κ, la)
    δ = oftype(la, 1e-3)
    la < t.lab - δ && return true
    m = t.mem
    return la < (m === nothing ? jm_coex_node(t, κ)[1] : jm_cheb(t, jm_series(t, m), 0, κ)) - δ
end

# --- The two liquids at κ: Newton from the series (the merging's expansion close to it, or without a memory)
@inline function jm_coexist_at(t::JoinedMeltTerm, κ, L, K2, cr)
    m = t.mem
    (m === nothing || L / cr[1] - 1 < oftype(L, 1e-4)) && return mw_coexist_fast(L, K2, t.A, cr...)
    q = jm_series(t, m)
    ok, u1, v1, la = mw_coex_newton(L, K2, t.A, cr[2], jm_cheb(t, q, JM_NCH, κ), jm_cheb(t, q, 2JM_NCH, κ))
    ok && return (poor = exp(u1), rich = 1 - exp(v1), la = la)
    return mw_coexist_fast(L, K2, t.A, cr...)
end

# --- Water of the matrix κ at la: (n, n of the water-rich liquid where the melt is full, else 0); n0: warm start (last n of this root)
@inline function jm_water(κ, t::JoinedMeltTerm, la, n0 = oftype(la, NaN))
    L = κ * t.L; K2 = κ * t.K2; cr = mw_crit_at(K2); Lc = cr[1]
    la < -80 && return oftype(la, 1e-30), zero(la)
    if L > Lc * (1 + oftype(Lc, 1e-9))
        # ln a well below the coexistence: the water-poor root, without the two liquids
        if !jm_below(t, κ, la)
            c = jm_coexist_at(t, κ, L, K2, cr); c !== nothing && la >= c.la && return c.poor, c.rich
        end
        # warm only from the water-poor limb (below the critical n): from the rich limb it would find the rich liquid's root
        n = (isnan(n0) || n0 >= cr[2]) ? oftype(la, NaN) : mw_poor_warm(la, L, K2, t.A, n0)
        isnan(n) && (n = mw_poor_root(la, L, K2, t.A)[1])
        isnan(n) || return n, zero(la)
    end
    return la > -oftype(la, 1e-9) ? (oftype(la, MW_NMAX), zero(la)) : (min(mw_mixed_root(la, L, K2, t.A, n0)[1], oftype(la, MW_NMAX)), zero(la))
end

# --- dn/dκ at fixed la: implicit derivative of the water's ln a = la, or, where the melt is full, of the two liquids' equal activities
@inline function jm_dn(κ, n, rich, t::JoinedMeltTerm, la)
    (n >= oftype(n, MW_NMAX) || la < -80) && return zero(n)
    D = ForwardDiff.Dual{Nothing}; z, e = zero(n), one(n); P = ForwardDiff.partials
    if rich == 0
        d = mw_water(D(n, e, z), D(κ, z, e) * t.L, D(κ, z, e) * t.K2, t.A)[1]; return -P(d, 2) / P(d, 1)
    end
    a, b, k = D(n, e, z, z), D(rich, z, e, z), D(κ, z, z, e); L = k * t.L; K = k * t.K2
    f1 = mw_water(a, L, K, t.A)[1] - mw_water(b, L, K, t.A)[1]; f2 = mw_lnas(a, L, K, t.A) - mw_lnas(b, L, K, t.A)
    return -(P(f1, 3) * P(f2, 2) - P(f2, 3) * P(f1, 2)) / (P(f1, 1) * P(f2, 2) - P(f1, 2) * P(f2, 1))
end


# κ
# ======================================================================================================

# --- G(κ) = κ − κ̂(n(κ)) and dG/dκ (n carries dn/dκ as a dual through κ̂), with the water there
@noinline function jm_G(κ, t::JoinedMeltTerm, la, l2, n0 = oftype(la, NaN))
    n, rich = jm_water(κ, t, la, n0); D = ForwardDiff.Dual{Nothing}
    k̂ = jm_kappa(jm_lnr(D(n, jm_dn(κ, n, rich, t, la)), D(κ, one(κ)), t, l2), t)
    return κ - ForwardDiff.value(k̂), 1 - ForwardDiff.partials(k̂, 1), n, rich
end

# --- Newton on [lo, hi] with G(lo) < 0 < G(hi), from κ. Safeguard only: a step that leaves the bracket, or a |G| that did not
#     halve since the last step (G can nearly touch zero beside the root: Newton then heads for that minimum), is one halving
@noinline function jm_newton(t::JoinedMeltTerm, la, l2, κ, lo, hi, n0)
    gl = oftype(la, Inf)
    for _ in 1:80
        g, dg, n, rich = jm_G(κ, t, la, l2, n0); s = g / dg; n0 = n
        (abs(g) < mw_tol(g, 1e-14) || abs(s) < mw_tol(s, 1e-15)) && return κ, n, rich
        g > 0 ? (hi = κ) : (lo = κ)
        hi - lo < 4eps(hi) && return κ, n, rich
        κn = κ - s; κ = (dg > 0 && lo < κn < hi && abs(g) < gl / 2) ? κn : (lo + hi) / 2; gl = abs(g)
    end
    n, rich = jm_water(κ, t, la, n0)
    return κ, n, rich
end

# --- Merging inside the melt: at κs n jumps from the full melt (n1) to the mixed liquid (n2). Both are there, and n is the mean
#     that gives κ̂ = κs (rich = −1). Newton in v = ln(1 − n), from the secant between the two ends; the ends only guard it
@noinline function jm_merge(t::JoinedMeltTerm, la, l2, κ, n1, n2)
    D = ForwardDiff.Dual{Nothing}; h(v) = κ - jm_kappa(jm_lnr(1 - exp(v), κ, t, l2), t)
    a, b = log(1 - n1), log(1 - n2); fa, fb = h(a), h(b); v = a - fa * (b - a) / (fb - fa)
    a > b && ((a, b, fa, fb) = (b, a, fb, fa))
    for _ in 1:40
        d = h(D(v, one(v))); f = ForwardDiff.value(d); s = f / ForwardDiff.partials(d, 1)
        (abs(f) < mw_tol(f, 1e-14) || abs(s) < mw_tol(s, 1e-15)) && break
        (f > 0) == (fa > 0) ? (a = v; fa = f) : (b = v); w = v - s; v = a < w < b ? w : (a + b) / 2
    end
    return κ, 1 - exp(v), -one(la)
end

# --- κ, the largest root of G (the most silicate melt; κ → 1 as carbon → 0):
#     1. Newton down from κ = 1 (G(1) ≥ 0), steps capped at 0.25: it reaches the largest root (or the first crossing, then
#        bracketed Newton), or stops where G turns up again (no root above) or at the jump κs.
#     2. If none above: a sign change across the jump at κs means both liquids are there (jm_merge); else Newton below (G(0) < 0).
#     Out of line with jm_G, jm_newton and melt_amounts: inlined, every melt call is ~42 000 instructions (GPU kernels do not build)
@noinline function jm_root(t::JoinedMeltTerm, la, l2, nl)
    o = one(la); κ0 = oftype(la, 1e-12); hasκs = t.κs < 1                  # κ = 0 is singular (K2 = 0); an all-carbonate melt has κ ~ 1e-9
    δ = mw_tol(la, 1e-8); κp, κm = hasκs ? (t.κs * (1 + δ), t.κs * (1 - δ)) : (κ0, κ0)   # just above and just below the jump
    floor_ = hasκs ? κp : κ0; κ = o; hi = o; gp = (o, o, o, zero(la)); atfloor = false
    for _ in 1:40
        g, dg, n, rich = jm_G(κ, t, la, l2, nl); s = g / dg; nl = n
        (abs(g) < mw_tol(g, 1e-14) || abs(s) < mw_tol(s, 1e-15)) && return κ, n, rich
        g < 0 && return jm_newton(t, la, l2, hi, κ, hi, n)                 # crossed: the root is in [κ, hi]
        hi = κ; κ == floor_ && (atfloor = true; gp = (g, dg, n, rich); break)
        dg <= 0 && break                                                   # G turns up: no root above
        κ = max(κ - min(s, oftype(s, 0.25)), floor_)
    end
    if hasκs                                                               # none above: only now the jump at κs
        atfloor || (gp = jm_G(κp, t, la, l2, nl))
        if gp[4] > 0
            gp[1] < 0 && return jm_newton(t, la, l2, hi, κp, hi, nl)       # between the jump and where G turned up
            gm = jm_G(κm, t, la, l2, gp[3])
            gm[1] < 0 && return jm_merge(t, la, l2, t.κs, gp[3], gm[3])    # G crosses zero in the jump: both liquids
            return jm_newton(t, la, l2, κm, κ0, κm, gm[3])
        end
        gp[1] < 0 && return jm_newton(t, la, l2, hi, κp, hi, nl)           # no jump: G is continuous there
        hi = min(hi, κp)
    end
    return jm_newton(t, la, l2, hi, κ0, hi, nl)
end


# Warm start: water and carbonate together from the last call's (κ, ln n)
# ======================================================================================================

# --- ln(1 − a) of the carbonate's activity term, smoothed as in ln_carbonate_open (once per call)
@inline function jm_ls(la::F) where {F}
    δ = convert(F, 0.02); s = 1 - exp(min(la, convert(F, 5))); z = s / δ
    return z > 37 ? log(s) : log(δ) + (z > 0 ? log(z + log(1 + exp(-z))) : z > -20 ? log(log(1 + exp(z))) : z)
end
@inline jm_lco(lx, ls) = (u = ls - lx; u > 37 ? -u : u > 0 ? -u - log(1 + exp(-u)) : -log(1 + exp(u)))   # = ln_carbonate_open(lx, la)

# --- (water ln a − a, κ − κ̂) at (ln n, κ)
@inline function jm_rows(t::JoinedMeltTerm, u, κ, a, b, ls)
    n  = exp(u); sp = mw_species(n, κ * t.K2); q = n + t.A * (1 - n); φ = t.A * (1 - n) / q; φw = n / q
    lr = min(jm_lco(b + t.lR + t.A * t.L * φw + log(sp.XO / (sp.XO + sp.XOH / 2)), ls), oftype(φw, -1e-9))
    return SVector(log(sp.Xm) + κ * t.L * φ^2 - a, κ - jm_kappa(lr, t))
end

# --- 2×2 Newton in (ln n, κ) on the water-poor or mixed branch, exact Jacobian: (ok, κ, ln n)
@inline function jm_warm(t::JoinedMeltTerm{F}, a, b, κ, u) where {F}
    D = ForwardDiff.Dual{Nothing}; z, e = zero(F), one(F); P = ForwardDiff.partials; ls = jm_ls(b + t.lRa)
    for _ in 1:8
        d  = jm_rows(t, D(u, e, z), D(κ, z, e), a, b, ls); r1, r2 = ForwardDiff.value(d[1]), ForwardDiff.value(d[2])
        J11, J12, J21, J22 = P(d[1], 1), P(d[1], 2), P(d[2], 1), P(d[2], 2); Δ = J11 * J22 - J12 * J21
        du = -(J22 * r1 - J12 * r2) / Δ; dk = -(J11 * r2 - J21 * r1) / Δ
        (isfinite(du) && isfinite(dk)) || return (false, κ, u)
        u += clamp(du, -one(F), one(F)); κ += clamp(dk, -F(0.2), F(0.2))
        (κ <= F(1e-12) || κ > 1 || u >= log(F(MW_NMAX))) && return (false, κ, u)
        abs(du) < mw_tol(du, 1e-8) && abs(dk) < mw_tol(dk, 1e-8) && return (true, κ, u)   # quadratic: the next step would be ~1e-16
    end
    return (false, κ, u)
end

# --- Is n at (κ, ln a) the root the cold call takes there (water-poor below the coexistence, or the one mixed root)?
@inline function jm_branch_ok(t::JoinedMeltTerm, κ, n, a)
    a > -oftype(a, 1e-9) && return false                                     # nearly pure water: n at its maximum
    L = κ * t.L; K2 = κ * t.K2; cr = mw_crit_at(K2)
    L > cr[1] * (1 + oftype(L, 1e-9)) || return true                         # mixed: the one root
    n < cr[2] || return false                                                # the water-poor limb (below the critical n)
    mw_water(n, L, K2, t.A)[2] > oftype(n, 1e-4) || return false             # on its stable stretch
    jm_below(t, κ, a) && return true
    c = mw_coexist_fast(L, K2, t.A, cr...); return c === nothing || a < c.la # below the coexistence: not the full melt
end


# The melt call
# ======================================================================================================

@inline _slopes(v) = v - primal(v)

# --- A root v of g(v, q) = 0 followed to inputs q that carry derivatives: v − (∂g/∂v)⁻¹ (∂g/∂q) δq, δq the dual parts of q.
#     One pass of g with its own duals in (v, q): the solver's derivatives never go through g
@inline function jm_follow(g::G, v::SVector{K,F}, q::SVector{M}) where {G,K,M,F}
    D  = ForwardDiff.Dual{Nothing}
    r  = g(SVector(ntuple(i -> D(v[i], ntuple(j -> F(j == i), Val(K + M))), Val(K))),
           SVector(ntuple(i -> D(F(primal(q[i])), ntuple(j -> F(j == K + i), Val(K + M))), Val(M))))
    Jv = SMatrix{K,K}(ntuple(k -> ForwardDiff.partials(r[(k-1)%K+1], (k - 1) ÷ K + 1), Val(K * K)))
    Jq = SMatrix{K,M}(ntuple(k -> ForwardDiff.partials(r[(k-1)%K+1], K + (k - 1) ÷ K + 1), Val(K * M)))
    return v .- inv(Jv) * (Jq * _slopes.(q))
end

# --- The melt from its primal root (κ, n, rich), with the solver's derivatives (x, f, la duals) carried through the root
@inline function jm_step(t::JoinedMeltTerm{F}, x, f, la, κ, n, rich) where {F}
    l2 = x + convert(F, LN10) * f; l1 = x + convert(F, LN10) * f / 2; lw = min(la, zero(la)); a, b = F(primal(lw)), F(primal(l2))
    lw === a && l2 === b && return jm_amounts(t, κ, n, b, l1)
    if n >= oftype(n, MW_NMAX) || a < -80                                      # no water, or nearly pure water: only κ moves
        k1 = jm_follow((v, q) -> SVector(v[1] - jm_kappa(jm_lnr(n, v[1], t, q[1]), t)), SVector(κ), SVector(l2))
        return jm_amounts(t, k1[1], n + zero(l2), l2, l1)
    elseif rich < 0                                                            # two liquids at the merging: κ stays, n follows the carbonate
        m1 = jm_follow((v, q) -> SVector(jm_kappa(jm_lnr(1 - exp(v[1]), κ, t, q[1]), t)), SVector(log(1 - n)), SVector(l2))
        return jm_amounts(t, κ + zero(l2), 1 - exp(m1[1]), l2, l1)
    elseif rich == 0                                                           # water at its activity, κ at the carbonate's
        w2 = jm_follow((v, q) -> SVector(mw_water(exp(v[1]), v[2] * t.L, v[2] * t.K2, t.A)[1] - q[1],
                                         v[2] - jm_kappa(jm_lnr(exp(v[1]), v[2], t, q[2]), t)), SVector(log(n), κ), SVector(lw, l2))
        return jm_amounts(t, w2[2], exp(w2[1]), l2, l1)
    else                                                                       # full: equal water and silicate activities in melt and water-rich liquid
        w3 = jm_follow(SVector(log(n), log(1 - rich), κ), SVector(l2)) do v, q
            A = t.A; L = v[3] * t.L; K = v[3] * t.K2; i = exp(v[1]); j = 1 - exp(v[2])
            SVector(mw_water(i, L, K, A)[1] - mw_water(j, L, K, A)[1], mw_lnas(i, L, K, A) - mw_lnas(j, L, K, A),
                    v[3] - jm_kappa(jm_lnr(i, v[3], t, q[1]), t))
        end
        return jm_amounts(t, w3[3], exp(w3[1]), l2, l1)
    end
end

# --- The melt at the solver's (x = ln aC, f = log10 fO2, la = ln a_H2O): (C [mol/g point], C as CO2 or carbonate, H [mol/g point],
#     H as molecules). Within a point: warm from the last water-poor state (2×2 Newton, kept only on the branch the cold call
#     would take), else the cold root. Past the budget: NaN
@noinline function melt_amounts(t::JoinedMeltTerm{F}, x, f, la) where {F}
    iszero(t.n_ox) && return (z = zero(x + f + la); (z, z, z, z))
    m = t.mem
    jm_spent!(m) && return (v = convert(F, NaN) + zero(x + f + la); (v, v, v, v))
    lw = min(la, zero(la)); a = F(primal(lw)); b = F(primal(x + convert(F, LN10) * f))
    (isnan(a) || isnan(b)) && return (v = convert(F, NaN) + zero(x + f + la); (v, v, v, v))    # a NaN trial: NaN, no root search
    m === nothing && (r = jm_root(t, a, b, oftype(a, NaN)); return jm_step(t, x, f, la, r...))
    k = m.k; L, lR = _jm_put(m, t.L), _jm_put(m, t.lR)
    c = m.warm[k]; same = c[1] && c[2] == L && c[3] == lR; nmax = oftype(a, MW_NMAX)
    if same && -80 < a <= -oftype(a, 1e-9)
        ok, κ, u = jm_warm(t, a, b, F(c[4]), F(c[5]))
        if ok && jm_branch_ok(t, κ, exp(u), a)
            m.warm[k] = (true, L, lR, _jm_put(m, κ), _jm_put(m, u))
            return jm_step(t, x, f, la, κ, exp(u), zero(F))
        end
    end
    nl = oftype(a, m.nc[k])
    κ, n, rich = jm_root(t, a, b, nl)
    0 < n < nmax && rich >= 0 && (m.nc[k] = _jm_put(m, n))
    if rich == 0 && 0 < n < nmax && a > -80
        m.warm[k] = (true, L, lR, _jm_put(m, κ), _jm_put(m, log(n)))
    elseif !same                                                               # another branch: keep the last water-poor state of this term
        m.warm[k] = (false, L, lR, _jm_put(m, κ), zero(L))
    end
    return jm_step(t, x, f, la, κ, n, rich)
end
