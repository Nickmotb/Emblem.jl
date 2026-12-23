# Newton on the balances with a given set of liquids. A step is shortened until every liquid is stable (it never crosses the gap
# between two liquids) and the misfit falls.
# ======================================================================================================
# ======================================================================================================

@enum Outcome::UInt8 SOLVED VANISHED STALLED

const AMOUNT_STEP  = 5.0                                       # longest step in ln n
const CURVE_STEP   = 10.0                                      # and along the iron curve [log10 fO2]
const VANISH_STEP  = 3.0                                       # ln n a liquid with Σ shares < 1 loses in the step that drops it
const LEAST_AMOUNT = -30.0                                     # ln n [mol / g point] below which it is dropped at any Σ
const MAX_HALVINGS = 14

# --- Half the squared misfit of the balances and of the liquids
@inline _merit(b::Rows) = (sum(abs2, b.F) + sum(q -> q.misfit, b.liquids; init = zero(eltype(b.F)))) / 2
@inline _stable(b::Rows) = all(q -> q.stable, b.liquids)

@inline function _closed(sys::System, b::Rows{N,K,F}, tol) where {N,K,F}
    return all(ntuple(i -> abs(b.F[i]) <= (i == 3 && sys.rows[3] == CLOSED ? sys.tol : tol), Val(N))) &&
           all(q -> q.misfit <= tol^2, b.liquids)
end

# --- The Newton step in (h, u) and each liquid's ln shares
@inline function _step(b::Rows{N,K,F}) where {N,K,F}
    δ = _gauss(b.J, -b.r)
    d = b.P * SVector{4,F}(δ[1], δ[2], δ[3], δ[4])
    return δ, map(q -> _response(q, d), b.liquids)
end
@inline _moved(z::Unknowns{K,F}, δ, δl, t) where {K,F} =
    Unknowns{K,F}(z.h .+ t .* SVector{4,F}(δ[1], δ[2], δ[3], δ[4]), z.u .+ t .* SVector{K,F}(ntuple(k -> δ[4+k], Val(K))),
                  ntuple(k -> z.l[k] .+ t .* δl[k], Val(K)), z.whole)

# --- Longest share of a step to try
@inline function _length(z::Unknowns{K,F}, δ, δl) where {K,F}
    t = min(one(F), convert(F, CURVE_STEP) / abs(δ[3]))
    for k in 1:K
        t = min(t, convert(F, LIQ_STEP) / _stride(z.l[k], δl[k]), convert(F, AMOUNT_STEP) / abs(δ[4+k]))
    end
    return t
end

"""
    newton(sys, z::Unknowns, tol, steps) -> (z, it, outcome, k)

The balances of `sys` with the liquids of `z`, from `z`, closed to `tol` in at most `steps`. `VANISHED`: liquid `k` has no place
there; `STALLED`: no way down.
"""
function newton(sys::System{F}, z::Unknowns{K,F}, tol, steps) where {K,F}
    b   = balances(sys, z)
    m   = _merit(b)
    it  = 0

    while true
        isfinite(m) || return (z = z, it = it, outcome = STALLED, k = 0)
        _closed(sys, b, tol) && break
        it >= steps && return (z = z, it = it, outcome = STALLED, k = 0)
        it += 1

        δ, δl = _step(b)
        all(isfinite, δ) || return (z = z, it = it, outcome = STALLED, k = 0)
        for k in 1:K
            K > Int(sys.melt) && δ[4+k] < -VANISH_STEP && (b.liquids[k].S < 1 - tol || z.u[k] < LEAST_AMOUNT) &&
                return (z = z, it = it, outcome = VANISHED, k = k)
        end

        t, better = _length(z, δ, δl), false
        for _ in 1:MAX_HALVINGS
            zt = _moved(z, δ, δl, t)
            bt = balances(sys, zt)
            mt = _merit(bt)
            if _stable(bt) && mt < m * (1 - t / 10_000)
                z, b, m, better = zt, bt, mt, true
                break
            end
            t /= 2
        end
        better || return (z = z, it = it, outcome = STALLED, k = 0)
    end

    for _ in 1:_nesting(F)                                    # each full step more makes one more order of derivatives exact
        δ, δl = _step(b)
        z = _moved(z, δ, δl, one(F))
        b = balances(sys, z)
    end
    return (z = z, it = it, outcome = SOLVED, k = 0)
end

# --- Order of the derivatives a number type carries
@inline _nesting(::Type{<:AbstractFloat}) = 0
@inline _nesting(::Type{ForwardDiff.Dual{T,V,N}}) where {T,V,N} = 1 + _nesting(V)

# --- A x = b by Gaussian elimination with partial pivoting
@inline function _gauss(A::SMatrix{N,N,F}, b::SVector{N,F}) where {N,F}
    M, x = MMatrix{N,N,F}(A), MVector{N,F}(b)
    @inbounds for k in 1:N
        p = k
        for i in k+1:N
            abs(M[i, k]) > abs(M[p, k]) && (p = i)
        end
        if p != k
            for j in k:N
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
            x[k], x[p] = x[p], x[k]
        end
        d = 1 / M[k, k]
        for i in k+1:N
            r = M[i, k] * d
            for j in k+1:N
                M[i, j] -= r * M[k, j]
            end
            x[i] -= r * x[k]
        end
    end
    @inbounds for k in N:-1:1
        for j in k+1:N
            x[k] -= M[k, j] * x[j]
        end
        x[k] /= M[k, k]
    end
    return SVector(x)
end
