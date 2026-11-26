# Inner solver: Fluid amount + Carbon and Hydrogen mass balance.
#   Unknowns  z = (x, y, u):  x = ln aC,  y = ln fH2 (ln a_H2O above fluid_Pmax),  u = ln n (fluid mol / g point)
#   Residuals F_C = ln(D_C/N_C),  F_H = ln(D_H/N_H),  F_F = ln S   (S = Σ X_i; stable fluid defined by S = 1)
#   Lagged ideality definition to start (cheap), promoted to full solve if struggling with convergence.
# ======================================================================================================
# ======================================================================================================


# Point terms
# ======================================================================================================

# --- Every oxygen-balance term of one point, built once
function point_terms(p::Point, pc::PointConstants, s::Settings, fe_curve::SolidFeCurve, water_curve::SolidWaterCurve)
    return (iron_melt   = MeltIronTerm(p, pc, s),
            iron_solid  = SolidIronTerm(p, pc, s, fe_curve),
            C_melt      = MeltCarbonTerm(p, pc, s),
            C_solid     = SolidCarbonTerm(p, pc, s),
            water       = WaterActivity(p, pc, s),
            H2_melt     = MeltH2Term(p, pc, s),
            water_melt  = MeltWaterTerm(p, pc, s),
            water_solid = SolidWaterTerm(p, pc, s, water_curve))
end


# Trial
# ======================================================================================================

# --- Everything one trial f holds fixed
struct InnerTrial{F<:Real}
    f::F                            # log10 fO2
    Pbar::F                         # pressure [bar]
    T::F                            # temperature [K]
    a::SVector{N_SPECIES,F}         # ln X_i at x = y = 0 and φ = 1
    on::NTuple{N_SPECIES,Bool}      # species present (mask, and its elements have a budget)
    NC::F                           # carbon budget [mol C / g point]
    NH::F                           # hydrogen budget [mol H / g point]
    hasC::Bool                      # boolean for carbon presence
    hasH::Bool                      # boolean for hydrogen presence
    deep::Bool                      # above fluid_Pmax: ideal pure water, y = ln a_H2O
    lo::SVector{3,F}                # box of (x, y, u)
    hi::SVector{3,F}
    yref::F                         # ln fH2 of a carbon-free H2O-H2 fluid (start of y)
    ycap::F                         # y at which a_H2O reaches 1
end

function InnerTrial(p::Point, pc::PointConstants, s::Settings, tm, f)
    F    = float_type(p.P, pc.lnK[1], f)
    ln10 = convert(F, LN10)
    fF   = convert(F, f)
    Pbar = convert(F, p.P * convert(float_type(p.P), GPA_TO_BAR))
    lnP  = log(Pbar)
    NC   = convert(F, p.C) / convert(F, ATOMIC_MASS.C)
    NH   = 2convert(F, p.H) / convert(F, SPECIES_MASS.H2O)
    hasC, hasH = NC > 0, NH > 0
    deep = p.P > s.fluid_Pmax
    a    = SVector{N_SPECIES,F}(ntuple(i -> pc.lnK[i] + convert(F, NU_O2[i]) * ln10 * fF - lnP, Val(N_SPECIES)))
    on   = ntuple(i -> s.species[i] && (hasC || NU_C[i] == 0) && (hasH || NU_H2[i] == 0), Val(N_SPECIES))
    # Box: x below the graphite/carbonate cap, y around the H2O-H2 reference, u below all-fluid
    xcap = convert(F, aCcap(tm.C_solid, fF))
    t    = pc.lnK[SP.H2O] + ln10 * fF / 2                            # ln(X_H2O/X_H2) of an ideal H2O-H2 fluid
    yref = deep ? zero(F) : convert(F, lnP - (max(t, zero(t)) + log1p(exp(-abs(t)))))
    ycap = deep ? zero(F) : convert(F, -(tm.water.c + ln10 * fF / 2))
    yhi  = max(yref, ycap) + 20                                      # dense fluids (ln φ ≫ 0): root above yref; deep: 20
    nmax = NC + NH / 2
    um   = nmax > 0 ? log(nmax) : zero(F)
    lo   = SVector{3,F}(hasC ? xcap - 700 : 0, hasH ? yref - 140 : 0, um - 70)
    hi   = SVector{3,F}(hasC ? xcap : 0, hasH ? yhi : 0, um)
    return InnerTrial{F}(fF, Pbar, convert(F, p.T), a, on, NC, NH, hasC, hasH, deep, lo, hi, yref,
                         clamp(ycap, lo[2], hi[2]))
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
    hfloor::Bool                    # solid water exceeds the hydrogen budget at the lowest fH2
    deferred::Bool                  # lean (GPU) profile could not solve it: re-solve on the CPU
end


# Balances
# ======================================================================================================

# --- Fluid mole fractions at (x, y) and ln φ
@inline function species(tr::InnerTrial{F}, x, y, lnφ) where {F}
    z0 = zero(promote_type(F, typeof(x), typeof(y), eltype(lnφ)))
    tr.deep && return SVector(ntuple(i -> i == SP.H2O ? exp(y) + z0 : z0, Val(N_SPECIES)))
    return SVector(ntuple(i -> tr.on[i] ?
        exp(tr.a[i] + convert(F, NU_C[i]) * x + convert(F, NU_H2[i]) * y - lnφ[i]) + z0 : z0, Val(N_SPECIES)))
end

# --- Mass balance residual for hydrogen and carbon
@inline function _balances(tr::InnerTrial{F}, tm, x, y, n, lnφ) where {F}
    Z   = zero(promote_type(F, typeof(x), typeof(y), typeof(n), eltype(lnφ)))
    X   = species(tr, x, y, lnφ)
    S   = sum(X)
    f   = tr.f
    cf  = n * sum(SVector{N_SPECIES,F}(NU_C) .* X)                        # fluid carbon [mol C]
    hf  = n * sum(2 .* SVector{N_SPECIES,F}(NU_H2) .* X)                  # fluid hydrogen [mol H]
    la  = tr.deep ? (primal(y) > 0 ? zero(y) : y) + Z : ln_aw(tm.water, y, f) + Z   # cap: slope from below
    hH2 = tr.deep ? Z : hydrogen(tm.H2_melt, y) + Z
    DC  = carbon(tm.C_melt, x, f) + carbon(tm.C_solid, x, f) + cf
    DH  = hH2 + hydrogen(tm.water_melt, la) + hydrogen(tm.water_solid, la) + hf
    FC  = tr.hasC ? log(DC / tr.NC) + Z : x + Z                           # identity row without carbon
    FH  = tr.hasH ? log(DH / tr.NH) + Z : y + Z                           # identity row without hydrogen
    return FC, FH, S, X
end

# --- Residual in z = (x, y, u)
struct _Res3{A,B,P}
    tr::A
    tm::B
    lnφ::P
    fluid::Bool
end

@inline function (r::_Res3)(z)
    n  = r.fluid ? exp(z[3]) : zero(z[3])
    FC, FH, S, _ = _balances(r.tr, r.tm, z[1], z[2], n, r.lnφ)
    FF = r.fluid ? log(S) : z[3]
    return SVector(promote(FC, FH, FF)...)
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
    lp  = zd09(X ./ S, r.tr.Pbar, r.tr.T, r.d0).lnφ
    Rφ  = ntuple(i -> r.tr.on[i] ? lnφ[i] - lp[i] : lnφ[i], Val(N_SPECIES))
    return SVector(promote(FC, FH, log(S), Rφ...)...)
end

# --- ln φ refreshed at the composition of (x, y); NaN or absent species keep their value.
#     d0: ZD09 root density of the previous refresh (warm volume root), returned updated in d
@inline function _refresh(tr::InnerTrial, z, lnφ, d0 = nothing)
    X = species(tr, z[1], z[2], lnφ)
    S = sum(X)
    S > 0 || return (lnφ = lnφ, d = _dguess(tr, d0))
    r  = zd09(X ./ S, tr.Pbar, tr.T, d0)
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

# --- Value and Jacobian of g at z from one dual pass (allocation-free)
@inline function _valjac(g::G, z::SVector{N,T}) where {G,N,T}
    Tg = typeof(ForwardDiff.Tag(InnerTag(), T))
    zd = SVector(ntuple(i -> ForwardDiff.Dual{Tg}(z[i], ntuple(j -> i == j ? one(T) : zero(T), Val(N))), Val(N)))
    fd = g(zd)
    M  = length(typeof(fd))
    v  = SVector(ntuple(i -> ForwardDiff.value(fd[i]), Val(M)))
    J  = SMatrix{M,N}(ntuple(k -> ForwardDiff.partials(fd[(k-1)%M+1], (k-1)÷M+1), Val(M * N)))
    return v, J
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
    Ft   = R(zt)
    act  = m - sum(abs2, Ft) / 2
    return zt, st, pred, act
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

const _RUNNING, _CONVERGED, _ESCALATE, _FAILED = Int8(0), Int8(1), Int8(2), Int8(3)

# --- Trust-region Newton in z at lagged φ --> acceptance means lnφ refresh
function _lagged(tr::InnerTrial, tm, z::SVector{3,T}, lnφ, lo, hi, fluid::Bool, s::Settings, tol, ptol,
                 esc::Bool = true) where {T}
    Δ     = convert(T, s.tr_radius)
    R     = _Res3(tr, tm, lnφ, fluid)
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
            dφ <= ptol && (state = _CONVERGED; break)
            moved = false                                     # z settled at this φ: refresh φ only
        else
            zt, st, pred, act = _tr_trial(R, F, J, z, lo, hi, Δ)
            if pred > 0 && act > pred / 10_000
                z, Δ, moved = zt, _tr_radius(Δ, st, pred, act, 2s.tr_radius), true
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
            R = _Res3(tr, tm, lnφ, fluid)
            F, J = _valjac(R, z)
        elseif moved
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
    lp = zd09(X ./ sum(X), r.tr.Pbar, r.tr.T, r.d0).lnφ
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
        wt, st, pred, act = _tr_trial(R, F, J, w, lw, hw, Δ)
        if pred > 0 && act > pred / 10_000
            w, Δ = wt, _tr_radius(Δ, st, pred, act, 2s.tr_radius)
            F, J = _valjac(R, w)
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

# --- Illinois on an increasing g over [a, b]; the end nearer the root when there is no sign change
function _illinois(g::G, a::T, b::T, tol; maxit = 200) where {G,T}
    ga = g(a)
    ga >= 0 && return a
    gb = g(b)
    gb <= 0 && return b
    side = 0
    c = (a + b) / 2
    for _ in 1:maxit
        c = (a * gb - b * ga) / (gb - ga)
        (isfinite(c) && a < c < b) || (c = (a + b) / 2)
        gc = g(c)
        abs(gc) <= tol && return c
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

# --- (x, y) at fixed n and φ: carbon closed at every trial y, hydrogen on top
function _fb_xy(tr::InnerTrial{F}, tm, n, lnφ, tol) where {F}
    xof(y) = tr.hasC ? _illinois(x -> _balances(tr, tm, x, y, n, lnφ)[1], tr.lo[1], tr.hi[1], tol) : zero(F)
    tr.hasH || return SVector(xof(zero(F)), zero(F))
    y = _illinois(y -> _balances(tr, tm, xof(y), y, n, lnφ)[2], tr.lo[2], tr.hi[2], tol)
    return SVector(xof(y), y)
end

# --- No-fluid pre-step by brackets (both profiles): at n = 0, F_H depends on y alone and F_C is monotone in x.
#     Used when Newton cannot land on a steep stretch of the hydrogen terms (a DHMS ramp of the solid water curve)
function _prestep_bracket(tr::InnerTrial{F}, tm, lnφ, tol) where {F}
    nz = zero(F)
    y  = tr.hasH ? _illinois(y -> _balances(tr, tm, zero(F), y, nz, lnφ)[2], tr.lo[2], tr.ycap, tol) : zero(F)
    x  = tr.hasC ? _illinois(x -> _balances(tr, tm, x, y, nz, lnφ)[1], tr.lo[1], tr.hi[1], tol) : zero(F)
    FC, FH, _, _ = _balances(tr, tm, x, y, nz, lnφ)
    ok = (!tr.hasC || abs(FC) <= 10tol) && (!tr.hasH || abs(FH) <= 10tol)
    return (z = SVector(x, y, nz), ok = ok)
end

# --- (x, y, u) at fixed φ: no fluid if S ≤ 1 at n = 0, else S = 1 on u
function _fb_fixed(tr::InnerTrial{F}, tm, lnφ, tol) where {F}
    xy0 = _fb_xy(tr, tm, zero(F), lnφ, tol)
    _, FH0, S0, _ = _balances(tr, tm, xy0[1], xy0[2], zero(F), lnφ)
    S0 <= 1 && abs(FH0) <= 10tol && return SVector(xy0[1], xy0[2], -convert(F, Inf))   # closed without fluid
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
    while !tr.deep && it < FALLBACK_PHI_PASSES
        it += 1
        new = _refresh(tr, z, lnφ).lnφ
        it > 4 && (new = (new .+ lnφ) ./ 2)
        dφ  = maximum(abs, new .- lnφ)
        lnφ = new
        z   = _fb_fixed(tr, tm, lnφ, tol)
        dφ <= ptol && (ok = true; break)
    end
    # Illinois returns a bracket end without a sign change: converged only if the closures actually hold
    fl = isfinite(z[3])
    FC, FH, S, _ = _balances(tr, tm, z[1], z[2], fl ? exp(z[3]) : zero(F), lnφ)
    ok = ok && abs(FC) <= 10tol && abs(FH) <= 10tol && (!fl || abs(log(S)) <= 10tol)
    return (z = z, lnφ = lnφ, it = it, state = ok ? _CONVERGED : _FAILED)
end


# Driver
# ======================================================================================================

# --- One exact Newton step for Dual inputs: the implicit derivative through the closures (and φ)
@inline function _final_step(tr::InnerTrial, tm, z, lnφ, fluid::Bool)
    if fluid && !tr.deep
        w = SVector(z..., lnφ...)
        F, J = _valjac(_Res10(tr, tm, _dstart(tr, z, lnφ)), w)
        w = w - _linsolve(J, F)
        return _zpart(w), _φpart(w)
    end
    F, J = _valjac(_Res3(tr, tm, lnφ, fluid), z)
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
    xw = tr.hasC ? clamp(warm.x, tr.lo[1], tr.hi[1]) : zero(F)
    yw = tr.hasH ? clamp(warm.y, tr.lo[2], tr.hi[2]) : zero(F)
    wf = warm.n > 0 && !warm.hfloor
    zw = SVector(xw, yw, wf ? clamp(warm.u, tr.lo[3], tr.hi[3]) : tr.hi[3] - 1)
    r  = _solve(tr, tm, s, xw, yw, warm.lnφ, zw, wf, 0, dev, true, wf && warm.escalated)   # no fallback: a failed warm start
    return r.converged ? r : _cold(tr, tm, s, r.iters, dev)             # is retried cold (no recursion)
end

# --- Cold start: x one below the cap, y at the H2O-H2 reference
@inline function _cold(tr::InnerTrial{F}, tm, s::Settings, it0, dev::Device) where {F}
    x0 = tr.hasC ? tr.hi[1] - 1 : zero(F)
    y0 = tr.hasH ? (tr.deep ? -one(F) : min(tr.yref, tr.ycap - 1)) : zero(F)
    z0 = SVector(x0, y0, tr.hi[3] - 1)
    return _solve(tr, tm, s, x0, y0, zero(SVector{N_SPECIES,F}), z0, false, it0, dev, false)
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
    return (z = c.z, lnφ = c.lnφ, it = i0 + r.it + c.it, state = c.state, esc = true)
end

# --- Pre-step from (x0, y0) with incipient φ from φ0; a fluid from zw at φ0 if wf (warm), else cold
function _solve(tr::InnerTrial{F}, tm, s::Settings, x0, y0, φ0, zw, wf::Bool, it0, dev::Device, nofb::Bool,
                we::Bool = false) where {F}
    tol  = tol_for(s.inner_tol, F)
    ptol = tol_for(s.phi_tol, F)
    lnφ  = zero(SVector{N_SPECIES,F})
    tr.hasC || tr.hasH || return _finish(tr, tm, SVector{3,F}(0, 0, -Inf), lnφ, false, it0, _CONVERGED, false, false, false)

    y0 = tr.hasH ? clamp(y0, tr.lo[2], tr.ycap) : zero(F)
    nz = zero(F)

    # Hydrogen against its budget at n = 0 (no x dependence there): excess at a_H2O = 1, or the floor
    forced = tr.hasH && _balances(tr, tm, x0, tr.ycap, nz, lnφ)[2] < 0
    hfloor = tr.hasH && _balances(tr, tm, x0, tr.lo[2], nz, lnφ)[2] > 0
    if hfloor                                                  # solid water holds more than the budget
        lo = SVector(tr.lo[1], tr.lo[2], nz)
        r  = _lagged(tr, tm, SVector(x0, tr.lo[2], nz), lnφ, lo, lo .+ SVector(tr.hi[1] - tr.lo[1], 0, 0),
                     false, s, tol, ptol)
        q  = _phi_fixed(tr, r.z, φ0, s, ptol, dev)
        return _finish(tr, tm, r.z, q.lnφ, false, it0 + r.it, r.state, false, false, true)
    end

    # No-fluid pre-step: (x, y) at n = 0, y below the water-saturation cap
    it    = it0
    steep = false                                              # pre-step needed brackets (steep hydrogen terms)
    if !forced
        lo = SVector(tr.lo[1], tr.lo[2], nz)
        hi = SVector(tr.hi[1], tr.hasH ? tr.ycap : nz, nz)
        r  = _lagged(tr, tm, SVector(x0, y0, nz), lnφ, lo, hi, false, s, tol, ptol)   # φ-free at n = 0
        it += r.it
        z  = r.z
        if r.state != _CONVERGED                               # Newton missed a steep stretch: bracket instead
            b = _prestep_bracket(tr, tm, lnφ, tol)
            b.ok || return _fail(tr, tm, s, tol, ptol, it, dev, nofb)
            z, steep = b.z, true
        end
        # φ of the incipient fluid, only for S ≤ 1; unresolved φ matters only near S = 1
        q  = _phi_fixed(tr, z, φ0, s, ptol, dev)
        if sum(species(tr, z[1], z[2], q.lnφ)) <= 1
            q.ok || return _fail(tr, tm, s, tol, ptol, it, dev, nofb)
            return _finish(tr, tm, z, q.lnφ, false, it, _CONVERGED, false, false, false)
        end
        x0, y0, lnφ = z[1], z[2], q.lnφ
    end

    # Fluid: joint (x, y, u), warm start first
    if wf
        r  = _fluid(tr, tm, s, zw, φ0, tol, ptol, dev, we)
        it += r.it
        r.state == _CONVERGED && return _finish(tr, tm, r.z, r.lnφ, true, it, _CONVERGED, r.esc, false, false)
    end
    y0 = tr.hasH ? (forced ? (tr.deep ? zero(F) : tr.yref) : y0) : y0
    # From a bracketed pre-step, coupled first (CPU): lagged steps leave the steep stretch the root sits on
    r  = _fluid(tr, tm, s, SVector(x0, y0, tr.hi[3] - 1), lnφ, tol, ptol, dev, steep)
    it += r.it
    r.state == _CONVERGED && return _finish(tr, tm, r.z, r.lnφ, true, it, _CONVERGED, r.esc, false, false)
    return _fail(tr, tm, s, tol, ptol, it, dev, nofb)
end

# --- Main path failed: report it (warm start, retried cold), else fallback or deferral by profile
@inline function _fail(tr::InnerTrial{F}, tm, s::Settings, tol, ptol, it, dev::Device, nofb::Bool) where {F}
    nofb || return _from_fallback(tr, tm, s, tol, ptol, it, dev)
    nan = convert(F, NaN)
    return _assemble(tr, SVector(nan, nan, nan), SVector{N_SPECIES,F}(ntuple(_ -> nan, Val(N_SPECIES))), false, it,
                     _FAILED, false, false, false, false)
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

# --- Result with the exact derivative step for Dual inputs (not at the floor, where F_H ≠ 0 pins y)
function _finish(tr::InnerTrial{F}, tm, z, lnφ, fluid::Bool, it, state, escalated, fallback, hfloor) where {F}
    if !(F <: AbstractFloat) && state == _CONVERGED && (tr.hasC || tr.hasH) && !hfloor
        zf = fluid ? z : SVector(z[1], z[2], zero(F))
        zf, lnφ = _final_step(tr, tm, zf, lnφ, fluid)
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

# --- Excess oxygen held by every term at the inner solution [g O / g point], in Result order
function oxygen_partition(tr::InnerTrial{F}, tm, r::InnerResult) where {F}
    f  = tr.f
    Z  = zero(promote_type(F, typeof(r.x)))
    ex = SVector{N_SPECIES,F}(ntuple(i -> 2NU_O2[i] - NU_H2[i], Val(N_SPECIES)))   # excess O per species
    return (O_solid     = oxygen(tm.iron_solid, f) + Z,
            O_melt      = oxygen(tm.iron_melt, f) + Z,
            O_meltCO2   = tr.hasC ? oxygen(tm.C_melt, r.x, f) + Z : Z,
            O_carbonate = tr.hasC ? oxygen(tm.C_solid, r.x, f) + Z : Z,
            O_fluid     = convert(F, ATOMIC_MASS.O) * r.n * sum(ex .* r.X) + Z,
            O_meltH2    = tr.hasH && !tr.deep ? oxygen(tm.H2_melt, r.y) + Z : Z)
end

# --- Total excess oxygen held at the inner solution: the oxygen demand D_O [g O / g point]
@inline oxygen_demand(tr::InnerTrial, tm, r::InnerResult) = sum(values(oxygen_partition(tr, tm, r)))


# Carbon and hydrogen
# ======================================================================================================

# --- Carbon [g C / g point] and hydrogen [g H2O-eq / g point] held by every host at the inner solution
function volatile_partition(tr::InnerTrial{F}, tm, r::InnerResult) where {F}
    f   = tr.f
    Z   = zero(promote_type(F, typeof(r.x)))
    mC  = convert(F, ATOMIC_MASS.C)
    mH  = convert(F, SPECIES_MASS.H2O) / 2                              # g H2O-eq per mol H
    Cs  = tr.hasC ? carbon(tm.C_solid, r.x, f) + Z : Z
    Ccb = tr.hasC ? carbonate(tm.C_solid, r.x, f) + Z : Z
    la  = !tr.hasH ? Z : tr.deep ? (primal(r.y) > 0 ? zero(r.y) : r.y) + Z : ln_aw(tm.water, r.y, f) + Z
    return (C_graphite  = mC * (Cs - Ccb),
            C_carbonate = mC * Ccb,
            C_melt      = tr.hasC ? mC * carbon(tm.C_melt, r.x, f) + Z : Z,
            C_fluid     = mC * r.n * sum(SVector{N_SPECIES,F}(NU_C) .* r.X) + Z,
            H_solid     = tr.hasH ? mH * hydrogen(tm.water_solid, la) + Z : Z,
            H_melt      = tr.hasH ? mH * hydrogen(tm.water_melt, la) + Z : Z,
            H_meltH2    = tr.hasH && !tr.deep ? mH * hydrogen(tm.H2_melt, r.y) + Z : Z,
            H_fluid     = mH * r.n * sum(2 .* SVector{N_SPECIES,F}(NU_H2) .* r.X) + Z)
end
