# Inner solver: Fluid amount + Carbon and Hydrogen mass balance.
#   Unknowns  z = (x, y, u):  x = ln aC,  y = ln fH2 (ln a_H2O above fluid_Pmax),  u = ln n (fluid mol / g point)
#   Residuals F_C = ln(D_C/N_C),  F_H = ln(D_H/N_H),  F_F = ln S   (S = Σ X_i; stable fluid defined by S = 1)
#   Lagged ideality definition to start (cheap), promoted to full solve if struggling with convergence.
# ======================================================================================================
# ======================================================================================================


# Point terms
# ======================================================================================================

# --- Every oxygen-balance term of one point, built once; `fix`: the imposed intensives (Fix(): closed system); `mem`: the
#     joined melt's memory within the point (the caller's, reused from point to point: a workspace's; default: a new one)
function point_terms(p::Point, pc::PointConstants, s::Settings, fe_curve::SolidFeCurve, water_curve::SolidWaterCurve,
                     fix::Fix = Fix(), mem = MeltMemory())
    _check_point_fix(p, s, fix)
    return _point_terms(p, pc, s, fe_curve, water_curve, fix, mem)
end

# --- A Fix the point cannot take (checked on the host: the kernel builds its terms with _point_terms)
_check_point_fix(p::Point, s::Settings, fix::Fix) =
    fH2_fixed(fix) && p.P > s.fluid_Pmax &&
        throw(ArgumentError("Fix: fH2 cannot be imposed above fluid_Pmax = $(s.fluid_Pmax) GPa (ideal pure water)"))

# --- The terms, unchecked (kernel code: no throw). A new point: the joined melt's memory starts afresh, so a
#     point's answer never depends on the points solved before it. melt: carbon and water of the melt together
#     (melt_joined.jl); water_melt: the water law alone (the melt's water capacity). new = false: the same point
#     goes on (a later kernel of a staged solve, a later consistency pass): its memory is kept
@inline function _point_terms(p::Point, pc::PointConstants, s::Settings, fe_curve::SolidFeCurve,
                              water_curve::SolidWaterCurve, fix::Fix, mem, new::Bool = true)
    new && jm_reset!(mem)
    mw = MeltWaterTerm(p, pc, s)
    return (iron_melt   = MeltIronTerm(p, pc, s),
            iron_solid  = SolidIronTerm(p, pc, s, fe_curve),
            melt        = JoinedMeltTerm(p, pc, s, mw, mem),
            C_solid     = SolidCarbonTerm(p, pc, s, fe_curve),
            water       = WaterActivity(p, pc, s),
            H2_melt     = MeltH2Term(p, pc, s),
            water_melt  = mw,
            water_solid = SolidWaterTerm(p, pc, s, water_curve),
            fix         = fix)
end

# --- The imposed intensives of a set of terms (terms built without one: closed)
@inline _fix(tm) = haskey(tm, :fix) ? tm.fix : Fix()


# Trial
# ======================================================================================================

# --- Everything one trial f holds fixed; M: the imposed intensives (the Fix modes, compile-time)
struct InnerTrial{F<:Real,M}
    f::F                            # log10 fO2
    Pbar::F                         # pressure [bar]
    T::F                            # temperature [K]
    a::SVector{N_SPECIES,F}         # ln X_i at x = y = 0 and φ = 1
    dlnφ::SVector{N_SPECIES,F}      # pure-species references on ZD09's ln φ (PointConstants.dlnφ)
    on::NTuple{N_SPECIES,Bool}      # species present (mask, and its elements have a budget or an imposed activity)
    NC::F                           # carbon budget [mol C / g point]
    NH::F                           # hydrogen budget [mol H / g point]
    hasC::Bool                      # boolean for carbon presence
    hasH::Bool                      # boolean for hydrogen presence
    deep::Bool                      # above fluid_Pmax: ideal pure water, y = ln a_H2O
    lo::SVector{3,F}                # box of (x, y, u); collapsed on imposed variables
    hi::SVector{3,F}
    yref::F                         # ln fH2 of a carbon-free H2O-H2 fluid (start of y)
    ycap::F                         # y at which a_H2O reaches 1
    lnaC::F                         # imposed ln a_C at this f: min(target, cap)
    lnfH2::F                        # imposed ln fH2
    lnn::F                          # imposed ln fluid amount
    aC_capped::Bool                 # imposed a_C above the cap (held at the cap)
end

# --- Modes of a trial (compile-time), as for a Fix
@inline fix_modes(::InnerTrial{F,M}) where {F,M} = M
@inline aC_fixed(tr::InnerTrial)      = fix_modes(tr)[2] !== :free
@inline aC_saturated(tr::InnerTrial)  = fix_modes(tr)[2] === :sat
@inline fH2_fixed(tr::InnerTrial)     = fix_modes(tr)[3]
@inline n_fixed(tr::InnerTrial)       = fix_modes(tr)[4] === :fixed    # S = 1 moves to the opened budget's row
@inline fluid_off(tr::InnerTrial)     = fix_modes(tr)[4] === :none
@inline opened_budget(tr::InnerTrial) = fix_modes(tr)[5]

# --- Float type of a trial with imposed values of type G: plain floats take the point's precision (a Float64 Fix
#     in a Float32 solve), Duals promote (derivatives with respect to an imposed value)
@inline _with_fix_type(::Type{F}, ::Type{G}) where {F,G<:AbstractFloat} = F
@inline _with_fix_type(::Type{F}, ::Type{G}) where {F,G} = promote_type(F, G)

function InnerTrial(p::Point, pc::PointConstants, s::Settings, tm, f)
    fix  = _fix(tm)
    M    = fix_modes(fix)
    F    = _with_fix_type(float_type(p.P, pc.lnK[1], f), typeof(fix.lnfH2))
    ln10 = convert(F, LN10)
    fF   = convert(F, f)
    Pbar = convert(F, p.P * convert(float_type(p.P), GPA_TO_BAR))
    lnP  = log(Pbar)
    NC   = convert(F, p.C) / convert(F, ATOMIC_MASS.C)
    NH   = 2convert(F, p.H) / convert(F, SPECIES_MASS.H2O)
    fixC, fixH, fixn = aC_fixed(fix), fH2_fixed(fix), n_fixed(fix)
    Fp   = float_type(p.P, p.Oex, pc.lnK[1])                         # the point's own type: a budget's weight does not depend on f
    hasC = (NC > 0 && !carbon_negligible(p, s, tm.iron_solid, tm.iron_melt, Fp)) || fixC
    hasH = (NH > 0 && !hydrogen_negligible(p, s, tm.iron_solid, tm.iron_melt, Fp)) || fixH
    deep = p.P > s.fluid_Pmax
    νO   = SVector{N_SPECIES,F}(NU_O2)                               # in F: a Float32 kernel reads no Float64 table
    a    = SVector{N_SPECIES,F}(ntuple(i -> pc.lnK[i] + νO[i] * ln10 * fF - lnP, Val(N_SPECIES)))
    on   = ntuple(i -> s.species[i] && (hasC || NU_C[i] == 0) && (hasH || NU_H2[i] == 0), Val(N_SPECIES))
    # Box: x below the graphite/carbonate cap, y around the H2O-H2 reference, u below all-fluid
    xcap = convert(F, aCcap(tm.C_solid, fF))
    t    = pc.lnK[SP.H2O] + ln10 * fF / 2                            # ln(X_H2O/X_H2) of an ideal H2O-H2 fluid
    yref = deep ? zero(F) : convert(F, lnP - (max(t, zero(t)) + log1p(exp(-abs(t)))))
    ycap = deep ? zero(F) : convert(F, -(tm.water.c + ln10 * fF / 2))
    yhi  = max(yref, ycap) + 20                                      # dense fluids (ln φ ≫ 0): root above yref; deep: 20
    nmax = NC + NH / 2
    # An open component does not bound the fluid: u below 1 mol / g (above any real fluid)
    um   = (fixC || fixH) ? zero(F) : nmax > 0 ? log(nmax) : zero(F)
    # Imposed values (a_C held at its cap if above it); the box collapses on them
    aCt   = convert(F, fix.lnaC)
    lnaC  = fixC ? min(aCt, xcap) : zero(F)
    lnfH2 = convert(F, fix.lnfH2)
    lnn   = convert(F, fix.lnn)
    capped = fixC && M[2] === :value && primal(aCt) > primal(xcap)
    lo   = SVector{3,F}(fixC ? lnaC : hasC ? xcap - 700 : 0, fixH ? lnfH2 : hasH ? yref - 140 : 0, fixn ? lnn : um - 70)
    hi   = SVector{3,F}(fixC ? lnaC : hasC ? xcap : 0, fixH ? lnfH2 : hasH ? yhi : 0, fixn ? lnn : um)
    dl   = SVector{N_SPECIES,F}(pc.dlnφ)
    return InnerTrial{F,M}(fF, Pbar, convert(F, p.T), a, dl, on, NC, NH, hasC, hasH, deep, lo, hi, yref,
                           clamp(ycap, lo[2], hi[2]), lnaC, lnfH2, lnn, capped)
end

# --- Fluid ln φ at the trial's (P, T): ZD09 at the composition X plus the pure-species references; d0: density guess
@inline function _fluid_lnφ(tr::InnerTrial, X, d0 = nothing)
    r = zd09(X, tr.Pbar, tr.T, d0)
    return (lnφ = r.lnφ .+ tr.dlnφ, d = r.d)
end


# Result
# ======================================================================================================

struct InnerResult{F<:Real}
    x::F                            # ln aC (−Inf without carbon)
    y::F                            # ln fH2, or ln a_H2O above fluid_Pmax (−Inf without hydrogen)
    u::F                            # ln n (−Inf without fluid)
    n::F                            # fluid moles [mol / g point]
    X::SVector{N_SPECIES,F}         # fluid mole fractions (incipient composition when n = 0)
    lnφ::SVector{N_SPECIES,F}       # fluid fugacity coefficients
    iters::Int32                    # Newton iterations (all loops)
    converged::Bool
    escalated::Bool                 # φ stalled: full (z, ln φ) Newton used
    fallback::Bool                  # nested 1D fallback used
    hfloor::Bool                    # solid water exceeds the hydrogen budget at the lowest fH2: y pinned, solid holds it
    deferred::Bool                  # lean (GPU) profile could not solve it: re-solve on the CPU
end

# --- The same result in number type F (a Float64 state seeding a differentiated solve, or the reverse); a warm start
#     in the trial's type
InnerResult{F}(r::InnerResult) where {F} = InnerResult{F}(ntuple(k -> getfield(r, k), Val(fieldcount(typeof(r))))...)
@inline _as_inner(::InnerTrial{F}, r::InnerResult) where {F} = InnerResult{F}(r)

# --- Placeholder inner result (no state yet)
function _blank(::Type{T}) where {T}
    z = zero(T)
    return InnerResult{T}(z, z, z, z, zero(SVector{N_SPECIES,T}), zero(SVector{N_SPECIES,T}), Int32(0),
                          false, false, false, false, false)
end


# Balances
# ======================================================================================================

# --- Fluid mole fractions at (x, y) and ln φ
@inline function species(tr::InnerTrial{F}, x, y, lnφ) where {F}
    z0 = zero(promote_type(F, typeof(x), typeof(y), eltype(lnφ)))
    tr.deep && return SVector(ntuple(i -> i == SP.H2O ? exp(y) + z0 : z0, Val(N_SPECIES)))
    νC, νH = SVector{N_SPECIES,F}(NU_C), SVector{N_SPECIES,F}(NU_H2)     # in F, as in InnerTrial
    return SVector(ntuple(i -> tr.on[i] ? exp(tr.a[i] + νC[i] * x + νH[i] * y - lnφ[i]) + z0 : z0, Val(N_SPECIES)))
end

# --- The melt at (x, f, la): (C, C as CO2 or carbonate, H, H as molecules); no carbon or no water in the point: none of it.
#     In the number type of the solve (the joined melt works in Float64 inside)
@inline function _melt(tr::InnerTrial, tm, x, f, la)
    m = melt_amounts(tm.melt, tr.hasC ? x : oftype(x, -300), f, tr.hasH ? la : oftype(la, -300))
    return map(v -> convert(typeof(x + f + la), v), m)
end

# --- The same at the inner result
@inline function _melt(tr::InnerTrial, tm, r::InnerResult)
    la = !tr.hasH || tr.deep ? min(r.y, zero(r.y)) : ln_aw(tm.water, r.y, tr.f)
    return _melt(tr, tm, r.x, tr.f, la)
end

# --- Carbon and hydrogen held by all hosts at (x, y, n, ln φ) [mol / g point], the fluid's S and fractions, the melt
@inline function _held(tr::InnerTrial{F}, tm, x, y, n, lnφ) where {F}
    Z   = zero(promote_type(F, typeof(x), typeof(y), typeof(n), eltype(lnφ)))
    X   = species(tr, x, y, lnφ)
    S   = sum(X)
    f   = tr.f
    cf  = n * sum(SVector{N_SPECIES,F}(NU_C) .* X)                        # fluid carbon [mol C]
    hf  = n * sum(2 .* SVector{N_SPECIES,F}(NU_H2) .* X)                  # fluid hydrogen [mol H]
    la  = tr.deep ? (primal(y) > 0 ? zero(y) : y) + Z : ln_aw(tm.water, y, f) + Z   # cap: slope from below
    hH2 = tr.deep ? Z : hydrogen(tm.H2_melt, y) + Z
    m   = _melt(tr, tm, x, f, la)
    DC  = m[1] + carbon(tm.C_solid, x, f) + cf
    DH  = hH2 + m[3] + hydrogen(tm.water_solid, la) + hf
    return DC, DH, S, X, m
end

# --- Closure rows of carbon and hydrogen from what the hosts hold (identity row without the element)
@inline _closures(tr::InnerTrial, x, y, DC, DH) =
    (tr.hasC ? log(DC / tr.NC) : x + zero(DC), tr.hasH ? log(DH / tr.NH) : y + zero(DH))

# --- Mass balance residual for hydrogen and carbon
@inline function _balances(tr::InnerTrial, tm, x, y, n, lnφ)
    DC, DH, S, X, _ = _held(tr, tm, x, y, n, lnφ)
    FC, FH = _closures(tr, x, y, DC, DH)
    return FC, FH, S, X
end

# --- The three residual rows of the trial's mode from the balances. Imposed variable: identity row (as without
#     C / H); a fixed fluid amount: u row is the identity, S = 1 takes the row of the budget it opened (C or H; O:
#     the outer solve). Closed system: (F_C, F_H, ln S) with a fluid, (F_C, F_H, u) without.
@inline function _rows(tr::InnerTrial, z, FC, FH, S, fluid::Bool)
    sC = n_fixed(tr) && opened_budget(tr) === :C
    sH = n_fixed(tr) && opened_budget(tr) === :H
    r1 = aC_fixed(tr)  ? z[1] - tr.lnaC  : sC ? log(S) : FC
    r2 = fH2_fixed(tr) ? z[2] - tr.lnfH2 : sH ? log(S) : FH
    r3 = n_fixed(tr)   ? z[3] - tr.lnn   : fluid ? log(S) : z[3]
    return SVector(promote(r1, r2, r3)...)
end

# --- Residual in z = (x, y, u). hpin: y pinned at the box floor (hydrogen floor), the H row is the pin: the solid
#     takes the budget there
struct _Res3{A,B,P}
    tr::A
    tm::B
    lnφ::P
    fluid::Bool
    hpin::Bool
end

_Res3(tr, tm, lnφ, fluid::Bool) = _Res3(tr, tm, lnφ, fluid, false)

@inline function (r::_Res3)(z)
    n  = r.fluid ? exp(z[3]) : zero(z[3])
    FC, FH, S, _ = _balances(r.tr, r.tm, z[1], z[2], n, r.lnφ)
    return _rows(r.tr, z, FC, r.hpin ? z[2] - r.tr.lo[2] : FH, S, r.fluid)
end

# --- Residual in w = (x, y, u, ln φ₁…₇)
struct _Res10{A,B,D}
    tr::A
    tm::B
    d0::D                           # ZD09 root density guess (plain; warm volume root)
end

# --- Split w = (x, y, u, ln φ₁…₇) into its z and ln φ parts
@inline _zpart(w) = SVector(w[1], w[2], w[3])
@inline _φpart(w) = SVector(w[4], w[5], w[6], w[7], w[8], w[9], w[10])

@inline function (r::_Res10)(w)
    lnφ = _φpart(w)
    FC, FH, S, X = _balances(r.tr, r.tm, w[1], w[2], exp(w[3]), lnφ)
    lp  = _fluid_lnφ(r.tr, X ./ S, r.d0).lnφ
    Rφ  = ntuple(i -> r.tr.on[i] ? lnφ[i] - lp[i] : lnφ[i], Val(N_SPECIES))
    Rz  = _rows(r.tr, _zpart(w), FC, FH, S, true)
    return SVector(promote(Rz..., Rφ...)...)
end

# --- ln φ refreshed at the composition of (x, y); NaN or absent species keep their value.
#     d0: ZD09 root density of the previous refresh (warm volume root), returned updated in d
@inline function _refresh(tr::InnerTrial, z, lnφ, d0 = nothing)
    X = species(tr, z[1], z[2], lnφ)
    S = sum(X)
    S > 0 || return (lnφ = lnφ, d = _dguess(tr, d0))
    r  = _fluid_lnφ(tr, X ./ S, d0)
    lp = r.lnφ
    return (lnφ = SVector(ntuple(i -> tr.on[i] && isfinite(lp[i]) ? convert(eltype(lnφ), lp[i]) : lnφ[i], Val(N_SPECIES))),
            d = r.d)
end

# --- Density guess as a plain value of the trial's type (NaN: none yet, cold root)
@inline _dguess(tr::InnerTrial, d0) = d0 === nothing ? primal(convert(typeof(tr.T), NaN)) : d0

# --- Plain ZD09 root density at the current state: the guess every later evaluation of a solve starts from
@inline function _dstart(tr::InnerTrial, z, lnφ)
    X = species(tr, primal(z[1]), primal(z[2]), primal.(lnφ))
    S = sum(X)
    return S > 0 ? zd09(X ./ S, primal(tr.Pbar), primal(tr.T)).d : primal(convert(typeof(tr.T), NaN))
end


# Linear algebra
# ======================================================================================================

struct InnerTag end

# --- z carrying its own unit derivatives, and the Jacobian held by the values fd computed from it (N unknowns)
@inline function _seed(z::SVector{N,T}) where {N,T}
    Tg = typeof(ForwardDiff.Tag(InnerTag(), T))
    return SVector(ntuple(i -> ForwardDiff.Dual{Tg}(z[i], ntuple(j -> i == j ? one(T) : zero(T), Val(N))), Val(N)))
end

@inline _jac(fd::SVector{M}, ::Val{N}) where {M,N} =
    SMatrix{M,N}(ntuple(k -> ForwardDiff.partials(fd[(k-1)%M+1], (k-1)÷M+1), Val(M * N)))

# --- Value and Jacobian of g at z from one dual pass (allocation-free)
@inline function _valjac(g::G, z::SVector{N,T}) where {G,N,T}
    fd = g(_seed(z))
    return map(ForwardDiff.value, fd), _jac(fd, Val(N))
end

@inline _norm(v) = sqrt(sum(abs2, v))

# --- A x = b; closed form up to 3x3, else Gaussian elimination with partial pivoting (no throw: singular → Inf/NaN)
@inline function _linsolve(A::SMatrix{N,N}, b::SVector{N}) where {N}
    N <= 3 && return A \ b
    M = MMatrix(A)
    v = MVector(b)
    @inbounds for k in 1:N
        p, amax = k, abs(M[k, k])
        for i in k+1:N
            abs(M[i, k]) > amax && ((p, amax) = (i, abs(M[i, k])))
        end
        if p != k
            for j in 1:N
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
            v[k], v[p] = v[p], v[k]
        end
        for i in k+1:N
            l = M[i, k] / M[k, k]
            for j in k+1:N
                M[i, j] -= l * M[k, j]
            end
            v[i] -= l * v[k]
        end
    end
    @inbounds for k in N:-1:1
        s = v[k]
        for j in k+1:N
            s -= M[k, j] * v[j]
        end
        v[k] = s / M[k, k]
    end
    return SVector(v)
end

# --- Dogleg step for ½|F|² within radius Δ, bounds active-set aware
@inline function _dogleg(F, J::SMatrix{M,N}, Δ, z, lo, hi) where {M,N}
    g0 = J' * F
    act = ntuple(i -> (z[i] <= lo[i] && g0[i] > 0) || (z[i] >= hi[i] && g0[i] < 0), Val(N))
    g  = SVector(ntuple(i -> act[i] ? zero(g0[i]) : g0[i], Val(N)))
    if any(act)
        JJ = J' * J
        A  = SMatrix{N,N}(ntuple(k -> begin
                 i, j = (k - 1) % N + 1, (k - 1) ÷ N + 1
                 act[i] || act[j] ? (i == j ? one(JJ[k]) : zero(JJ[k])) : JJ[k]
             end, Val(N * N)))
        pN = -_linsolve(A, g)
    else
        pN = -_linsolve(J, F)
    end
    all(isfinite, pN) && _norm(pN) <= Δ && return pN
    gg = sum(abs2, g)
    gg > 0 || return zero(pN)
    Jg = J * g
    pC = -(gg / sum(abs2, Jg)) * g                                       # Cauchy point
    nC = _norm(pC)
    (!all(isfinite, pN) || nC >= Δ) && return -(Δ / sqrt(gg)) * g
    d  = pN - pC                                                          # along the dogleg to |p| = Δ
    a, b, c = sum(abs2, d), 2sum(pC .* d), nC^2 - Δ^2
    τ  = (-b + sqrt(b^2 - 4a * c)) / (2a)
    return pC + τ * d
end

# --- One trust-region trial: projected step, actual/predicted reduction
@inline function _tr_trial(R, F, J, z, lo, hi, Δ)
    p    = _dogleg(F, J, Δ, z, lo, hi)
    zt   = clamp.(z .+ p, lo, hi)
    st   = zt .- z
    m    = sum(abs2, F) / 2
    pred = m - sum(abs2, F .+ J * st) / 2
    Ft, Jt = _valjac(R, zt)                                    # value and Jacobian together: an accepted trial is the next iterate
    act  = m - sum(abs2, Ft) / 2
    return zt, st, pred, act, Ft, Jt
end

# --- Radius after an accepted step
@inline function _tr_radius(Δ, st, pred, act, Δmax)
    ρ  = act / pred
    ns = _norm(st)
    4ρ > 3 && 10ns > 9Δ && return min(2Δ, oftype(Δ, Δmax))   # ρ > 0.75 at the radius; capped: long jumps land on flat plateaus
    4ρ < 1 && return max(ns / 4, oftype(Δ, 1e-6))            # ρ < 0.25 (integer forms: no Float64 on Metal)
    return Δ
end


# Loops
# ======================================================================================================

const _RUNNING, _CONVERGED, _ESCALATE, _FAILED, _VANISHED = Int8(0), Int8(1), Int8(2), Int8(3), Int8(4)

# --- Trust-region Newton in z at lagged φ --> acceptance means lnφ refresh
function _lagged(tr::InnerTrial, tm, z::SVector{3,T}, lnφ, lo, hi, fluid::Bool, s::Settings, tol, ptol,
                 esc::Bool = true, hpin::Bool = false) where {T}
    Δ     = convert(T, s.tr_radius)
    R     = _Res3(tr, tm, lnφ, fluid, hpin)
    F, J  = _valjac(R, z)
    lag   = fluid && !tr.deep                                 # φ only enters through the fluid moles
    dφ    = lag ? convert(T, Inf) : zero(T)
    dφold = convert(T, Inf)
    stall = 0
    nref  = 0                                                 # φ refreshes so far
    acc   = false                                             # lean profile: Anderson(1) on φ once stalled
    Gp    = lnφ                                               # previous ZD09 value and residual
    rp    = zero(lnφ)
    dg    = _dguess(tr, nothing)                              # ZD09 root density of the last refresh (warm root)
    it    = 0
    state = _RUNNING
    while it < s.inner_maxiter
        it += 1
        fluid && z[3] <= lo[3] && F[3] < 0 && break           # S < 1 at n ≈ 0: no fluid root (warm starts)
        Fn = maximum(abs, F)
        if Fn <= tol
            dφ <= ptol && (state = _CONVERGED; break)         # else z settled at this φ: refresh φ only
        else
            zt, st, pred, act, Ft, Jt = _tr_trial(R, F, J, z, lo, hi, Δ)
            if pred > 0 && act > pred / 10_000
                z, F, J, Δ = zt, Ft, Jt, _tr_radius(Δ, st, pred, act, 2s.tr_radius)
            else
                Δ = _norm(st) / 4
                # radius collapsed: stalled at the working precision (Float32 residual floor) or failed
                Δ > eps(T) || (state = (Fn <= 16tol && dφ <= ptol) ? _CONVERGED : _FAILED; break)
                continue
            end
        end
        if lag                                                # lagged φ: one ZD09 refresh
            q     = _refresh(tr, z, lnφ, dg)
            G, dg = q.lnφ, q.d
            r     = G .- lnφ
            dφold, dφ = dφ, maximum(abs, r)
            # φ contracting slower than 0.5 per step: the coupled Newton (~10x per step) is cheaper
            stall = (10Fn < 1 && dφ > ptol && dφ > dφold / 2) ? stall + 1 : 0
            nref += 1
            # or not converged within available refreshes -> dense fluids stay |F| ~ 1, so it doesn't stall
            slow  = stall >= 2 || nref >= s.phi_lag
            esc && slow && (state = _ESCALATE; break)
            # Lean profile instead: Anderson(1), G − θ(G − G_prev), θ from the last two residuals
            new = G
            if acc
                dr = r .- rp
                dd = sum(abs2, dr)
                θ  = dd > 0 ? sum(r .* dr) / dd : zero(dd)
                new = G .- θ .* (G .- Gp)
            end
            acc = acc || (!esc && slow)
            Gp, rp = G, r
            lnφ   = new
            R = _Res3(tr, tm, lnφ, fluid, hpin)
            F, J = _valjac(R, z)
        end
    end
    state == _RUNNING && (state = _FAILED)
    return (z = z, lnφ = lnφ, it = it, state = state)
end

# --- φ of the fluid at fixed potentials (incipient composition when n = 0): fixed point while it contracts.
#     Dense fluids can stall (H2-rich ⇄ C2H6-rich) --> then Newton (full profile) or Anderson(1) (lean profile)
function _phi_fixed(tr::InnerTrial, z, lnφ, s::Settings, ptol, dev::Device = CPUDevice())
    tr.deep && return (lnφ = lnφ, ok = true)
    dold = convert(eltype(lnφ), Inf)
    slow = false
    Gp, rp = lnφ, zero(lnφ)
    dg   = _dguess(tr, nothing)                               # warm ZD09 volume root across passes
    for i in 1:s.inner_maxiter
        q    = _refresh(tr, z, lnφ, dg)
        G, dg = q.lnφ, q.d
        r    = G .- lnφ
        dφ   = maximum(abs, r)
        dφ <= ptol && return (lnφ = G, ok = true)
        slow = slow || dφ >= dold || i > s.phi_lag            # stopped contracting, or contracting too slowly
        new  = G
        if slow
            _full(dev) && return _phi_newton(tr, z, lnφ, s, ptol)
            dr = r .- rp
            dd = sum(abs2, dr)
            θ  = dd > 0 ? sum(r .* dr) / dd : zero(dd)
            new = G .- θ .* (G .- Gp)
        end
        Gp, rp = G, r
        lnφ  = new
        dold = dφ
    end
    return (lnφ = lnφ, ok = false)
end

# --- Residual of the φ fixed point, l − G(l), at fixed (x, y); identity rows for absent species
struct _PhiRes{A,Z,D}
    tr::A
    z::Z
    d0::D                           # ZD09 root density guess (plain; warm volume root)
end

@inline function (r::_PhiRes)(l)
    X  = species(r.tr, r.z[1], r.z[2], l)
    lp = _fluid_lnφ(r.tr, X ./ sum(X), r.d0).lnφ
    return SVector(ntuple(i -> r.tr.on[i] ? l[i] - lp[i] : l[i], Val(N_SPECIES)))
end

# --- Newton on l − G(l) = 0 (7×7, one dual pass through ZD09), backtracking on max |residual|
function _phi_newton(tr::InnerTrial, z, lnφ::SVector{N,T}, s::Settings, ptol) where {N,T}
    R    = _PhiRes(tr, z, _dstart(tr, z, lnφ))
    F, J = _valjac(R, lnφ)
    for _ in 1:s.inner_maxiter
        n0 = maximum(abs, F)
        n0 <= ptol && return (lnφ = lnφ, ok = true)
        d  = _linsolve(J, F)
        all(isfinite, d) || break
        t  = one(T)
        lt = lnφ - d
        Ft, Jt = _valjac(R, lt)
        while !(4maximum(abs, Ft) < (4 - t) * n0) && 64t > 1                 # sufficient decrease, else halve
            t /= 2
            lt = lnφ - t * d
            Ft, Jt = _valjac(R, lt)
        end
        lnφ, F, J = lt, Ft, Jt
    end
    return (lnφ = lnφ, ok = maximum(abs, F) <= ptol)
end

# --- Fully coupled Trust-region Newton in w = (z, ln φ)
function _coupled(tr::InnerTrial, tm, z::SVector{3,T}, lnφ, lo, hi, s::Settings, tol, ptol) where {T}
    R     = _Res10(tr, tm, _dstart(tr, z, lnφ))
    w     = SVector(z..., lnφ...)
    inf   = convert(T, Inf)
    lw    = SVector(lo..., ntuple(_ -> -inf, Val(N_SPECIES))...)
    hw    = SVector(hi..., ntuple(_ -> inf, Val(N_SPECIES))...)
    Δ     = convert(T, s.tr_radius)
    F, J  = _valjac(R, w)
    it    = 0
    state = _RUNNING
    while it < s.inner_maxiter
        it += 1
        if maximum(abs, _zpart(F)) <= tol && maximum(abs, _φpart(F)) <= ptol
            state = _CONVERGED
            break
        end
        wt, st, pred, act, Ft, Jt = _tr_trial(R, F, J, w, lw, hw, Δ)
        if pred > 0 && act > pred / 10_000
            w, F, J, Δ = wt, Ft, Jt, _tr_radius(Δ, st, pred, act, 2s.tr_radius)
        else
            Δ = _norm(st) / 4
            Δ > eps(T) || (state = _FAILED; break)
        end
    end
    state == _RUNNING && (state = _FAILED)
    return (z = _zpart(w), lnφ = _φpart(w), it = it, state = state)
end


# Fallback (TOex nested 1D)
# ======================================================================================================

const FALLBACK_PHI_PASSES = 30

# --- Illinois on an increasing g over [a, b]; the end nearer the root when there is no sign change. A NaN of g (the melt
#     past its call budget) ends the search where it is: the closures then do not hold, the fallback fails
function _illinois(g::G, a::T, b::T, tol; maxit = 200) where {G,T}
    ga = g(a)
    (isnan(ga) || ga >= 0) && return a
    gb = g(b)
    (isnan(gb) || gb <= 0) && return b
    side = 0
    c = (a + b) / 2
    for _ in 1:maxit
        c = (a * gb - b * ga) / (gb - ga)
        (isfinite(c) && a < c < b) || (c = (a + b) / 2)
        gc = g(c)
        (isnan(gc) || abs(gc) <= tol) && return c
        if gc > 0
            b, gb = c, gc
            side == -1 && (ga /= 2)
            side = -1
        else
            a, ga = c, gc
            side == 1 && (gb /= 2)
            side = 1
        end
        b - a <= 4eps(T) * max(one(T), abs(c)) && return c
    end
    return c
end

# --- (x, y) at fixed n and φ: carbon closed at every trial y, hydrogen on top. Imposed variables are held; with a
#     fixed fluid amount the opened variable closes S = 1 instead of its budget (ln S rises in x and in y)
function _fb_xy(tr::InnerTrial{F}, tm, n, lnφ, tol) where {F}
    sC = n_fixed(tr) && opened_budget(tr) === :C
    sH = n_fixed(tr) && opened_budget(tr) === :H
    fC = aC_fixed(tr)                                            # modes read here, not inside the closures
    g1(x, y) = sC ? log(sum(species(tr, x, y, lnφ))) : _balances(tr, tm, x, y, n, lnφ)[1]
    g2(x, y) = sH ? log(sum(species(tr, x, y, lnφ))) : _balances(tr, tm, x, y, n, lnφ)[2]
    xof(y) = fC ? tr.lnaC : tr.hasC ? _illinois(x -> g1(x, y), tr.lo[1], tr.hi[1], tol) : zero(F)
    fH2_fixed(tr) && return SVector(xof(tr.lnfH2), tr.lnfH2)
    tr.hasH || return SVector(xof(zero(F)), zero(F))
    y = _illinois(y -> g2(xof(y), y), tr.lo[2], tr.hi[2], tol)
    return SVector(xof(y), y)
end

# --- No-fluid pre-step by brackets (both profiles): at n = 0, F_H depends on y alone and F_C is monotone in x.
#     Used when Newton cannot land on a steep stretch of the hydrogen terms (a DHMS ramp of the solid water curve)
function _prestep_bracket(tr::InnerTrial{F}, tm, lnφ, tol) where {F}
    nz = zero(F)
    oy = tr.hasH && !fH2_fixed(tr)
    ox = tr.hasC && !aC_fixed(tr)
    y  = fH2_fixed(tr) ? tr.lnfH2 : oy ? _illinois(y -> _balances(tr, tm, zero(F), y, nz, lnφ)[2], tr.lo[2], tr.ycap, tol) : zero(F)
    x  = aC_fixed(tr) ? tr.lnaC : ox ? _illinois(x -> _balances(tr, tm, x, y, nz, lnφ)[1], tr.lo[1], tr.hi[1], tol) : zero(F)
    FC, FH, _, _ = _balances(tr, tm, x, y, nz, lnφ)
    ok = (!ox || abs(FC) <= 10tol) && (!oy || abs(FH) <= 10tol)
    return (z = SVector(x, y, nz), ok = ok)
end

# --- (x, y, u) at fixed φ: no fluid if S ≤ 1 at n = 0, else S = 1 on u (a fixed fluid amount: held; fluid
#     suppressed: never)
function _fb_fixed(tr::InnerTrial{F}, tm, lnφ, tol) where {F}
    if n_fixed(tr)
        xy = _fb_xy(tr, tm, exp(tr.lnn), lnφ, tol)
        return SVector(xy[1], xy[2], tr.lnn)
    end
    xy0 = _fb_xy(tr, tm, zero(F), lnφ, tol)
    fluid_off(tr) && return SVector(xy0[1], xy0[2], -convert(F, Inf))                    # never a fluid
    _, FH0, S0, _ = _balances(tr, tm, xy0[1], xy0[2], zero(F), lnφ)
    hok = fH2_fixed(tr) || abs(FH0) <= 10tol
    S0 <= 1 && hok && return SVector(xy0[1], xy0[2], -convert(F, Inf))   # closed without fluid
    G(u) = -log(sum(species(tr, _fb_xy(tr, tm, exp(u), lnφ, tol)..., lnφ)))    # increasing in u
    u  = _illinois(G, tr.lo[3], tr.hi[3], tol)
    xy = _fb_xy(tr, tm, exp(u), lnφ, tol)
    return SVector(xy[1], xy[2], u)
end

# --- φ fixed point around the nested solve (damped after 4 passes)
function _fallback(tr::InnerTrial{F}, tm, s::Settings, tol, ptol) where {F}
    lnφ = zero(SVector{N_SPECIES,F})
    z   = _fb_fixed(tr, tm, lnφ, tol)
    ok  = tr.deep
    it  = 1
    pol = false                                                # coupled polish tried
    while !tr.deep && it < FALLBACK_PHI_PASSES
        it += 1
        new = _refresh(tr, z, lnφ).lnφ
        it > 4 && (new = (new .+ lnφ) ./ 2)
        dφ  = maximum(abs, new .- lnφ)
        lnφ = new
        z   = _fb_fixed(tr, tm, lnφ, tol)
        dφ <= ptol && (ok = true; break)
        # Fluid closures hold at this φ: the coupled Newton finishes φ from here (the damped passes contract ~0.6x,
        # too slow near a graphite-saturation edge with a trace fluid); once, the passes go on if it fails
        if !pol && isfinite(z[3]) && maximum(abs, _Res3(tr, tm, lnφ, true)(z)) <= 10tol
            pol = true
            c   = _coupled(tr, tm, z, lnφ, tr.lo, tr.hi, s, tol, ptol)
            c.state == _CONVERGED && return (z = c.z, lnφ = c.lnφ, it = it + c.it, state = c.state)
        end
    end
    # Illinois returns a bracket end without a sign change: converged only if the closures actually hold
    fl = isfinite(z[3])
    Rz = _Res3(tr, tm, lnφ, fl)(SVector(z[1], z[2], fl ? z[3] : zero(F)))
    ok = ok && maximum(abs, Rz) <= 10tol
    return (z = z, lnφ = lnφ, it = it, state = ok ? _CONVERGED : _FAILED)
end


# Driver
# ======================================================================================================

# --- One exact Newton step for Dual inputs: the implicit derivative through the closures (and φ)
@inline function _final_step(tr::InnerTrial, tm, z, lnφ, fluid::Bool, hpin::Bool = false)
    if fluid && !tr.deep
        w = SVector(z..., lnφ...)
        F, J = _valjac(_Res10(tr, tm, _dstart(tr, z, lnφ)), w)
        w = w - _linsolve(J, F)
        return _zpart(w), _φpart(w)
    end
    F, J = _valjac(_Res3(tr, tm, lnφ, fluid, hpin), z)
    return z - _linsolve(J, F), lnφ
end

"""
    solve_inner(tr::InnerTrial, tm, s::Settings) -> InnerResult

Carbon, hydrogen and fluid closures at the trial `tr` (one f) with the terms `tm` of `point_terms`.
"""
solve_inner(tr::InnerTrial, tm, s::Settings, dev::Device = CPUDevice()) = _cold(tr, tm, s, 0, dev)

"""
    solve_inner(tr::InnerTrial, tm, s::Settings, warm::InnerResult[, dev::Device]) -> InnerResult

As `solve_inner(tr, tm, s)`, started from `warm`, the result of a previous trial of the same point.
The no-fluid test runs first (cheap); a fluid starts from the warm (x, y, u, ln φ), cold if that fails.
"""
function solve_inner(tr::InnerTrial{F}, tm, s::Settings, warm::InnerResult{F}, dev::Device = CPUDevice()) where {F}
    r = _warm(tr, tm, s, warm, dev)                                     # no fallback: a failed warm start
    return r.converged ? r : _cold(tr, tm, s, r.iters, dev)             # is retried cold (no recursion)
end

# --- Warm start from a previous result, no fallback
@inline function _warm(tr::InnerTrial{F}, tm, s::Settings, warm::InnerResult{F}, dev::Device) where {F}
    xw = tr.hasC ? clamp(warm.x, tr.lo[1], tr.hi[1]) : zero(F)
    yw = tr.hasH ? clamp(warm.y, tr.lo[2], tr.hi[2]) : zero(F)
    wf = n_fixed(tr) || (warm.n > 0 && !warm.hfloor)
    zw = SVector(xw, yw, n_fixed(tr) ? tr.lnn : wf ? clamp(warm.u, tr.lo[3], tr.hi[3]) : tr.hi[3] - 1)
    return _solve(tr, tm, s, xw, yw, warm.lnφ, zw, wf, 0, dev, Val(true), wf && warm.escalated)
end

# --- Cold start: x one below the cap, y at the H2O-H2 reference
@inline _cold_start(tr::InnerTrial{F}) where {F} =
    (tr.hasC ? tr.hi[1] - 1 : zero(F), tr.hasH ? (tr.deep ? -one(F) : min(tr.yref, tr.ycap - 1)) : zero(F))

# --- The trial from the cold start (nofb: a failure is reported, no rescue. Compile-time: the rescues solve again, and
#     that solve must hold no call back to them)
@inline function _cold(tr::InnerTrial{F}, tm, s::Settings, it0, dev::Device, nofb::Val = Val(false)) where {F}
    x0, y0 = _cold_start(tr)
    return _solve(tr, tm, s, x0, y0, zero(SVector{N_SPECIES,F}), SVector(x0, y0, tr.hi[3] - 1), false, it0, dev, nofb)
end

# --- Start of x where the melt holds far more carbon than the budget (the joined melt near a_H2O = 1, where F_C is flat
#     in x and the trust region crawls): x stepped down until F_C < 1, Newton where the exact slope allows, doubling steps where flat
@inline function _carbon_start(tr::InnerTrial{F}, tm, x0, y0, lnφ) where {F}
    (tr.hasC && !aC_fixed(tr)) || return x0
    nz = zero(F); g(x) = _balances(tr, tm, x, y0, nz, lnφ)[1]
    x = x0; fx = g(x)
    fx > 1 || return x0
    st = one(F)
    for _ in 1:40
        sl = ForwardDiff.derivative(g, x)
        dx = clamp(sl > 0 ? -fx / sl : -st, -max(st, F(2)), -F(1e-3))
        x  = max(x + dx, tr.lo[1]); fx = g(x)
        fx < 1 && return x
        st = min(2st, F(64))
    end
    return x
end

# --- Joint (x, y, u) loop from z0 at lnφ, escalated if φ stalls (full profile; lean: keeps iterating the lagged loop).
#     direct: the warm state needed the coupled solve
@inline function _fluid(tr::InnerTrial, tm, s::Settings, z0, lnφ, tol, ptol, dev::Device, direct::Bool = false)
    i0 = 0
    if _full(dev) && direct
        c = _coupled(tr, tm, clamp.(z0, tr.lo, tr.hi), lnφ, tr.lo, tr.hi, s, tol, ptol)
        c.state == _CONVERGED && return (z = c.z, lnφ = c.lnφ, it = c.it, state = c.state, esc = true)
        i0 = c.it
    end
    r = _lagged(tr, tm, clamp.(z0, tr.lo, tr.hi), lnφ, tr.lo, tr.hi, true, s, tol, ptol, _full(dev))
    r.state == _ESCALATE || return (z = r.z, lnφ = r.lnφ, it = i0 + r.it, state = r.state, esc = false)
    _full(dev) || return (z = r.z, lnφ = r.lnφ, it = i0 + r.it, state = _FAILED, esc = false)
    c = _coupled(tr, tm, r.z, r.lnφ, tr.lo, tr.hi, s, tol, ptol)
    (c.state == _CONVERGED || direct) && return (z = c.z, lnφ = c.lnφ, it = i0 + r.it + c.it, state = c.state, esc = true)
    # The lagged φ refreshes can drift to another branch of a dense fluid (H2-rich ⇄ C2H6-rich): coupled from z0
    d = _coupled(tr, tm, clamp.(z0, tr.lo, tr.hi), lnφ, tr.lo, tr.hi, s, tol, ptol)
    return (z = d.z, lnφ = d.lnφ, it = i0 + r.it + c.it + d.it, state = d.state, esc = true)
end

# --- What the pre-step hands on. done: r is the trial's result. Else a fluid is expected: its start z at lnφ
#     (steep: the pre-step needed brackets)
@inline _pre_done(r::InnerResult{F}) where {F} =
    (done = true, r = r, z = zero(SVector{3,F}), lnφ = r.lnφ, it = Int(r.iters), steep = false)
@inline _pre_fluid(z::SVector{3,F}, lnφ, it, steep::Bool) where {F} =
    (done = false, r = _blank(F), z = z, lnφ = lnφ, it = it, steep = steep)

# --- Pre-step from (x0, y0) with incipient φ from φ0: the state without fluid, (x, y) at n = 0, closed to tol
function _prestep(tr::InnerTrial{F}, tm, s::Settings, x0, y0, φ0, it0, tol, ptol, dev::Device, nofb::Val) where {F}
    lnφ  = zero(SVector{N_SPECIES,F})
    tr.hasC || tr.hasH ||
        return _pre_done(_finish(tr, tm, SVector{3,F}(0, 0, -Inf), lnφ, false, it0, _CONVERGED, false, false, false))

    y0 = tr.hasH ? clamp(y0, tr.lo[2], tr.ycap) : zero(F)
    x0 = aC_fixed(tr) ? tr.lnaC : x0
    nz = zero(F)
    x0 = _carbon_start(tr, tm, x0, y0, lnφ)

    # Hydrogen against its budget at n = 0 (closed H only): excess at a_H2O = 1, or the floor. Excess at x0: with the joined
    # melt the melt's water depends on x too, so the pre-step checks it again where it stops; none where the solid alone
    # holds the budget (no melt call). Floor: the solid alone decides (the other hosts hold nothing at fH2 ~ e^-140)
    oy     = tr.hasH && !fH2_fixed(tr)
    forced = oy && hydrogen(tm.water_solid, nz) < tr.NH && _balances(tr, tm, x0, tr.ycap, nz, lnφ)[2] < 0
    hfloor = oy && hydrogen(tm.water_solid, tr.deep ? tr.lo[2] : ln_aw(tm.water, tr.lo[2], tr.f)) > tr.NH
    if hfloor                                                  # solid water holds more than the budget even here:
        # the root lies below the floor, where every other H host holds less still. y pinned,
        # the solid takes the budget (volatile_partition), x closes carbon
        lo = SVector(tr.lo[1], tr.lo[2], nz)
        r  = _lagged(tr, tm, SVector(x0, tr.lo[2], nz), lnφ, lo, lo .+ SVector(tr.hi[1] - tr.lo[1], 0, 0),
                     false, s, tol, ptol, true, true)
        q  = _phi_fixed(tr, r.z, φ0, s, ptol, dev)
        return _pre_done(_finish(tr, tm, r.z, q.lnφ, false, it0 + r.it, r.state, false, false, true))
    end

    # No-fluid pre-step: (x, y) at n = 0, y below the water-saturation cap (not with an imposed fluid amount; always
    # with the fluid suppressed, where hydrogen in excess cannot close)
    it    = Int(it0)
    steep = false                                              # pre-step needed brackets (steep hydrogen terms)
    if (!forced || fluid_off(tr)) && !n_fixed(tr)
        lo = SVector(tr.lo[1], tr.lo[2], nz)
        hi = SVector(tr.hi[1], tr.hasH ? tr.ycap : nz, nz)
        r  = _lagged(tr, tm, SVector(x0, y0, nz), lnφ, lo, hi, false, s, tol, ptol)   # φ-free at n = 0
        it += r.it
        z  = r.z
        # stopped at the water cap with hydrogen in excess at its own x: a fluid (forced), the verdict above at x0
        capH = r.state != _CONVERGED && oy && !fluid_off(tr) && _balances(tr, tm, z[1], tr.ycap, nz, lnφ)[2] < 0
        if r.state != _CONVERGED && !capH                      # Newton missed a steep stretch: bracket instead
            b = _prestep_bracket(tr, tm, lnφ, tol)
            b.ok || return _pre_done(_fail(tr, tm, s, tol, ptol, it, dev, nofb))
            z, steep = b.z, true
        end
        if capH
            forced = true
            x0     = z[1]
        else
            # φ of the incipient fluid, only for S ≤ 1 (any S with the fluid suppressed); unresolved φ matters only near
            # S = 1. S ≤ 1 at an unresolved φ is no verdict (dense fluids, ZD09 far out): the fluid is tried before failing
            # (full profile; lean: deferred to the CPU as before, no extra GPU iterations)
            q  = _phi_fixed(tr, z, φ0, s, ptol, dev)
            if fluid_off(tr) || sum(species(tr, z[1], z[2], q.lnφ)) <= 1
                q.ok && return _pre_done(_finish(tr, tm, z, q.lnφ, false, it, _CONVERGED, false, false, false))
                (fluid_off(tr) || !_full(dev)) && return _pre_done(_fail(tr, tm, s, tol, ptol, it, dev, nofb))
            end
            x0, y0, lnφ = z[1], z[2], q.lnφ
        end
    end
    y0 = tr.hasH ? (forced ? (tr.deep ? zero(F) : tr.yref) : y0) : y0
    return _pre_fluid(SVector(x0, y0, tr.hi[3] - 1), lnφ, it, steep)
end

# --- One trial: the pre-step from (x0, y0) with incipient φ from φ0, then the fluid it expects, from zw at φ0 if wf
#     (warm), else cold
function _solve(tr::InnerTrial{F}, tm, s::Settings, x0, y0, φ0, zw, wf::Bool, it0, dev::Device, nofb::Val,
                we::Bool = false) where {F}
    tol  = tol_for(s.inner_tol, F)
    ptol = tol_for(s.phi_tol, F)
    p    = _prestep(tr, tm, s, x0, y0, φ0, it0, tol, ptol, dev, nofb)
    p.done && return p.r
    it   = p.it

    # Fluid: joint (x, y, u), warm start first
    if wf
        r  = _fluid(tr, tm, s, zw, φ0, tol, ptol, dev, we)
        it += r.it
        r.state == _CONVERGED && return _finish(tr, tm, r.z, r.lnφ, true, it, _CONVERGED, r.esc, false, false)
    end
    # From a bracketed pre-step, coupled first (CPU): lagged steps leave the steep stretch the root sits on
    r  = _fluid(tr, tm, s, p.z, p.lnφ, tol, ptol, dev, p.steep)
    it += r.it
    r.state == _CONVERGED && return _finish(tr, tm, r.z, r.lnφ, true, it, _CONVERGED, r.esc, false, false)
    return _fail(tr, tm, s, tol, ptol, it, dev, nofb)
end

# --- Main path failed: report it (warm start, retried cold). A melt holding carbon and water together (the joined melt;
#     closed C and H, full profile): the continuation in the carbon budget, and no fallback: a trial it cannot close is
#     reported failed and the outer solve backs off from it (near the merging the joined melt can leave a trial without a
#     root; the nested fallback only spent the point's melt calls there). Otherwise the nested fallback; lean profile: deferral
@inline _fail(tr::InnerTrial, tm, ::Settings, tol, ptol, it, ::Device, ::Val{true}) = _failed(tr, it)
@inline function _fail(tr::InnerTrial, tm, s::Settings, tol, ptol, it, dev::Device, ::Val{false})
    joined = _full(dev) && tr.hasC && tr.hasH && !aC_fixed(tr) && !n_fixed(tr) && !iszero(tm.melt.n_ox)
    joined || return _from_fallback(tr, tm, s, tol, ptol, it, dev)
    r = _continuation(tr, tm, s, dev)
    return r === nothing ? _failed(tr, it) : r
end

# --- A trial reported failed
@inline function _failed(tr::InnerTrial{F}, it) where {F}
    nan = convert(F, NaN)
    return _assemble(tr, SVector(nan, nan, nan), SVector{N_SPECIES,F}(ntuple(_ -> nan, Val(N_SPECIES))), false, it,
                     _FAILED, false, false, false, false)
end

# --- The trial with its carbon budget scaled by λ
@inline _scaled_C(tr::InnerTrial{F,M}, λ) where {F,M} =
    InnerTrial{F,M}(ntuple(i -> fieldname(InnerTrial{F,M}, i) === :NC ? tr.NC * convert(F, λ) : getfield(tr, i),
                           Val(fieldcount(InnerTrial{F,M})))...)

# --- Continuation in the carbon budget: the trial at 0.1 % of it (little carbonate: nearly the separate laws, easy), then
#     the budget raised in steps to 100 %, each started warm from the last solution, a failed step halved (Newton throughout).
#     Where the steps stall, the solution has a turning point in the budget (with the joined melt near the merging: carbon
#     takes the melt's water, the fluid thins out and the solution folds back); the answer lies past it: _jump
function _continuation(tr::InnerTrial{F}, tm, s::Settings, dev::Device) where {F}
    (tr.hasC && !aC_fixed(tr) && !n_fixed(tr)) || return nothing
    r = _cold(_scaled_C(tr, 1e-3), tm, s, 0, dev, Val(true))
    r.converged || return nothing
    λ = 1e-3; h = log(10.0)                                    # steps in ln λ
    for _ in 1:40
        λn = min(λ * exp(h), 1.0)
        rn = _warm(_scaled_C(tr, λn), tm, s, r, dev)
        if rn.converged
            r, λ = rn, λn
            λ >= 1 && return rn
            h = min(1.5h, log(10.0))
        else
            h /= 2
            h < 0.05 && return _jump(tr, tm, s, r, dev)
        end
    end
    return nothing
end

# --- Past a turning point: the whole budget at once, Newton from the last solution shifted to more carbon and less hydrogen
#     (past the fold the melt holds more of both: a_C up, fH2 down), the starts in turn
const _JUMP_STARTS = ((0.0, 0.0), (0.5, -0.1), (0.5, -0.2), (1.0, -0.2))

function _jump(tr::InnerTrial{F}, tm, s::Settings, r::InnerResult{F}, dev::Device) where {F}
    for (dx, dy) in _JUMP_STARTS
        w = InnerResult{F}(r.x + convert(F, dx), r.y + convert(F, dy), r.u, r.n, r.X, r.lnφ, r.iters, r.converged,
                           r.escalated, r.fallback, r.hfloor, r.deferred)
        q = _warm(tr, tm, s, w, dev)
        q.converged && return q
    end
    return nothing
end

# --- Nested fallback (full profile), or deferred to the CPU (lean profile, nothing compiled)
function _from_fallback(tr::InnerTrial, tm, s::Settings, tol, ptol, it, ::CPUDevice)
    r = _fallback(tr, tm, s, tol, ptol)
    return _finish(tr, tm, r.z, r.lnφ, isfinite(r.z[3]), it + r.it, r.state, false, true, false)
end

function _from_fallback(tr::InnerTrial{F}, tm, ::Settings, tol, ptol, it, ::GPUDevice) where {F}
    nan = convert(F, NaN)
    return _assemble(tr, SVector(nan, nan, nan), SVector{N_SPECIES,F}(ntuple(_ -> nan, Val(N_SPECIES))), false, it,
                     _FAILED, false, false, false, true)
end

# --- Result with the exact derivative step for Dual inputs (at the hydrogen floor with the pinned H row)
function _finish(tr::InnerTrial{F}, tm, z, lnφ, fluid::Bool, it, state, escalated, fallback, hfloor) where {F}
    if !(F <: AbstractFloat) && state == _CONVERGED && (tr.hasC || tr.hasH)
        zf = fluid ? z : SVector(z[1], z[2], zero(F))
        zf, lnφ = _final_step(tr, tm, zf, lnφ, fluid, hfloor)
        z = fluid ? zf : SVector(zf[1], zf[2], z[3])
    end
    return _assemble(tr, z, lnφ, fluid, it, state, escalated, fallback, hfloor, false)
end

# --- Assemble the result only (no derivative step: nothing of the 10×10 path compiled in)
function _assemble(tr::InnerTrial{F}, z, lnφ, fluid::Bool, it, state, escalated, fallback, hfloor, deferred) where {F}
    ninf = -convert(F, Inf)
    n    = fluid ? exp(z[3]) : zero(F)
    X0   = species(tr, z[1], z[2], lnφ)
    S    = sum(X0)
    X    = S > 0 ? X0 ./ S : X0                       # normalised: the incipient composition when n = 0
    return InnerResult{F}(tr.hasC ? z[1] : ninf, tr.hasH ? z[2] : ninf, fluid ? z[3] : ninf, n, X, lnφ,
                          Int32(it), state == _CONVERGED, escalated, fallback, hfloor, deferred)
end


# Oxygen
# ======================================================================================================

# --- Solid carbon and its carbonate part [mol C / g point] at the inner result. Closed carbon: the budget ramp.
#     Imposed a_C: what melt and fluid leave of p.C (R), at most what the solid holds at that a_C in the closed model
#     (p.C × ramp: all at the cap, ~0 well below it); the rest is exchanged with the outside. A closed solution's a_C
#     gives back its own state. R < 0 at the cap: C_UNDERSATURATED.
@inline function _solid_carbon(tr::InnerTrial{F}, tm, r::InnerResult) where {F}
    f = tr.f
    if aC_fixed(tr)
        R  = tr.NC - _melt(tr, tm, r)[1] - r.n * sum(SVector{N_SPECIES,F}(NU_C) .* r.X)   # F: Float32 stays Float32
        w  = carbon_ramp(tm.C_solid, r.x, f)
        Cs = primal(R) >= 0 ? min(R, tr.NC * w) : R * w
        return (solid = Cs, carbonate = carbonate_share(tm.C_solid, f) * Cs)
    end
    return (solid = carbon(tm.C_solid, r.x, f), carbonate = carbonate(tm.C_solid, r.x, f))
end

# --- Excess oxygen held by every term [g O / g point], in Result order, at (x, y, n) with the fluid fractions X, the
#     melt m and the solid carbonate's oxygen Ocb
@inline function _oxygen_hosts(tr::InnerTrial{F}, tm, x, y, n, X, m, Ocb) where {F}
    f  = tr.f
    Z  = zero(promote_type(F, typeof(x), typeof(y), typeof(n), eltype(X)))
    ex = SVector{N_SPECIES,F}(NU_EXO)
    return (O_solid     = oxygen(tm.iron_solid, f) + Z,
            O_melt      = oxygen(tm.iron_melt, f) + Z,
            O_meltCO2   = tr.hasC ? convert(F, ATOMIC_MASS.O) * (m[1] + m[2]) + Z : Z,   # 2 O per CO2 or carbonate, 1 per CO
            O_carbonate = Ocb + Z,
            O_fluid     = convert(F, ATOMIC_MASS.O) * n * sum(ex .* X) + Z,
            O_meltH2    = tr.hasH && !tr.deep ? oxygen(tm.H2_melt, y) + Z : Z)
end

# --- The same at the inner solution (m: the melt there, if already at hand)
function oxygen_partition(tr::InnerTrial{F}, tm, r::InnerResult, m = _melt(tr, tm, r)) where {F}
    Z   = zero(promote_type(F, typeof(r.x)))
    Ocb = !tr.hasC ? Z : aC_fixed(tr) ? 2convert(F, ATOMIC_MASS.O) * _solid_carbon(tr, tm, r).carbonate + Z :
                                        oxygen(tm.C_solid, r.x, tr.f) + Z
    return _oxygen_hosts(tr, tm, r.x, r.y, r.n, r.X, m, Ocb)
end

# --- Total excess oxygen held at the inner solution: the oxygen demand D_O [g O / g point]
@inline oxygen_demand(tr::InnerTrial, tm, r::InnerResult) = sum(values(oxygen_partition(tr, tm, r)))


# Carbon and hydrogen
# ======================================================================================================

# --- Carbon [g C / g point] and hydrogen [g H2O-eq / g point] held by every host at the inner solution (m: the melt
#     there, if already at hand)
function volatile_partition(tr::InnerTrial{F}, tm, r::InnerResult, m = _melt(tr, tm, r)) where {F}
    f   = tr.f
    Z   = zero(promote_type(F, typeof(r.x)))
    mC  = convert(F, ATOMIC_MASS.C)
    mH  = convert(F, SPECIES_MASS.H2O) / 2                              # g H2O-eq per mol H
    sc  = _solid_carbon(tr, tm, r)
    Cs  = tr.hasC ? sc.solid + Z : tr.NC + Z                          # negligible carbon: O-free, as graphite
    Ccb = tr.hasC ? sc.carbonate + Z : Z
    la  = !tr.hasH ? Z : tr.deep ? (primal(r.y) > 0 ? zero(r.y) : r.y) + Z : ln_aw(tm.water, r.y, f) + Z
    Hm  = tr.hasH ? mH * m[3] + Z : Z
    Hm2 = tr.hasH && !tr.deep ? mH * hydrogen(tm.H2_melt, r.y) + Z : Z
    Hf  = mH * r.n * sum(2 .* SVector{N_SPECIES,F}(NU_H2) .* r.X) + Z
    # Negligible H, and the hydrogen floor: the solid holds the budget (what the other hosts leave of it)
    Hs  = !tr.hasH ? mH * tr.NH + Z : r.hfloor ? mH * tr.NH - Hm - Hm2 - Hf : mH * hydrogen(tm.water_solid, la) + Z
    return (C_graphite  = mC * (Cs - Ccb),
            C_carbonate = mC * Ccb,
            C_melt      = tr.hasC ? mC * m[1] + Z : Z,
            C_fluid     = mC * r.n * sum(SVector{N_SPECIES,F}(NU_C) .* r.X) + Z,
            H_solid     = Hs,
            H_melt      = Hm,
            H_meltH2    = Hm2,
            H_fluid     = Hf)
end
