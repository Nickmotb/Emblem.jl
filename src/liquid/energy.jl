# One energy for every liquid: melt, fluid and all between.
#   Contacts:   φ_i = A_i z_i / Σ A z,   H_i = Σ_j φ_j B_ij,   E = ½ Σ φ_i H_i,   c_i = A_i (H_i − E)
#   Activities: ln y_i + c_i, all symmetric second derivatives of one energy. z: the shares with OH given back to the water and the
#               silicate oxygen it is made of, y: the shares left as they are.
# A liquid is known by l = ln y. `liquid` evaluates it against what the surroundings offer: one Cholesky factor gives the Newton step,
# the test of stability and the response of everything it holds.
# ======================================================================================================
# ======================================================================================================

struct Liquid{F<:Real}
    z::LiqVec{F}                                       # shares (Σ z = S)
    S::F                                               # their sum: 1 in equilibrium
    m::SVector{4,F}                                    # held per mole: carbon, hydrogen (as H2O), excess oxygen, silicate oxygen
    Γ::SMatrix{6,6,F,36}                               # response, columns (LIQ_ALL, 1, the misfit r): Γ_ab = aᵀ (∂z/∂q) b = V_a V_bᵀ
    V::SMatrix{6,N_LIQ,F,6N_LIQ}                       # V = (columns)ᵀ D Z L⁻ᵀ
    L::SMatrix{N_LIQ,N_LIQ,F,N_LIQ^2}                  # Cholesky factor of Z (1 + D ∂c/∂z D) Z, its diagonal inverted
    d::LiqVec{F}                                       # D: ∂z/∂l = D Z D, Z the identity with ρ between water and silicate
    ρ::F
    misfit::F                                          # Σ y r², how far it is from taking what is offered
    G::F                                               # its energy less what is offered, −S where it takes that: falls on the way there
    stable::Bool                                       # its energy curves up in every direction
end

# --- The shares with OH given back, half the OH of the unreacted water and silicate oxygen, the shares left as they are
@inline function shares(w::LiquidLaw, l)
    y = exp.(l)
    h = w.rK2 * sqrt(y[LQ.H2O] * y[LQ.O]) / 2
    return LiqVec(ntuple(i -> i == LQ.H2O || i == LQ.O ? y[i] + h : y[i], Val(N_LIQ))), h, y
end

# --- Contact terms c, with R = Σ A z, H and E
@inline function contacts(w::LiquidLaw, z)
    r = w.A .* z
    R = sum(r)
    H = w.B * r / R
    E = sum(r .* H) / 2R
    return w.A .* (H .- E), R, H, E
end

# --- ln y of the shares z: OH from y² = K2 (z_w − y/2)(z_o − y/2), the small one of water and silicate from the product
@inline function unreacted(w::LiquidLaw{F}, z) where {F}
    K, a, b = w.rK2^2, z[LQ.H2O], z[LQ.O]
    t = K * (a + b) / 2
    y = 2K * a * b / (t + sqrt((K * (a - b) / 2)^2 + 4K * a * b))
    u, v = a > b ? (a - y / 2, y^2 / (K * (a - y / 2))) : (y^2 / (K * (b - y / 2)), b - y / 2)
    tiny = exp(convert(F, LIQ_ABSENT))
    return LiqVec(ntuple(i -> log(max(i == LQ.H2O ? u : i == LQ.O ? v : z[i], tiny)), Val(N_LIQ)))
end

"""
    liquid(w::LiquidLaw, l, q) -> Liquid

The liquid of ln shares `l` beside surroundings that offer `q` (`offers`).
"""
@inline function liquid(w::LiquidLaw, l::LiqVec{T}, q) where {T}
    z, h, y = shares(w, l)
    c, R, H, E = contacts(w, z)
    r = l .+ c .- q
    d = LiqVec{T}(ntuple(i -> sqrt(i == LQ.H2O || i == LQ.O ? y[i] + h / 2 : y[i]), Val(N_LIQ)))
    ρ = h / (2d[LQ.H2O] * d[LQ.O])
    a = w.A .* d
    G = (a * transpose(a ./ R)) .* (w.B .- H .- transpose(H .- 2E))           # D ∂c/∂z D, ∂c/∂z = A_i A_j (B_ij − H_i − H_j + 2E)/R
    M = _mix(ρ, transpose(_mix(ρ, G)) + one(SMatrix{N_LIQ,N_LIQ,T}))
    L, ok = _cholesky(M)
    C = vcat(transpose(SMatrix{N_LIQ,4,T}(LIQ_ALL)), ones(SMatrix{1,N_LIQ,T}), transpose(r))
    V = _forward(L, _mix(ρ, C .* transpose(d)))
    S = sum(z)
    return Liquid{T}(z, S, transpose(SMatrix{N_LIQ,4,T}(LIQ_ALL)) * z, V * transpose(V), V, L, d, ρ,
                     sum((d .* r) .^ 2), sum(z .* r) - S, ok)
end

# --- X Z: the columns of water and silicate mixed by ρ
@inline _mix(ρ, X::SMatrix{K,N}) where {K,N} = SMatrix{K,N}(ntuple(Val(K * N)) do k
    i, j = (k - 1) % K + 1, (k - 1) ÷ K + 1
    j == LQ.H2O ? X[i, j] + ρ * X[i, LQ.O] : j == LQ.O ? X[i, j] + ρ * X[i, LQ.H2O] : X[i, j]
end)

# --- M = L Lᵀ: its lower triangle with the diagonal inverted (false where M is not positive definite), X L⁻ᵀ, L⁻ᵀ x
@inline function _cholesky(M::SMatrix{N,N,T}) where {N,T}
    L, ok = MMatrix{N,N,T}(M), true
    @inbounds for j in 1:N
        for k in 1:j-1, i in j:N
            L[i, j] -= L[i, k] * L[j, k]
        end
        p  = L[j, j]
        ok = ok && p > 0
        p  = 1 / sqrt(ok ? p : one(T))
        L[j, j] = p
        for i in j+1:N
            L[i, j] *= p
        end
    end
    return SMatrix(L), ok
end

@inline function _forward(L::SMatrix{N,N}, X::SMatrix{K,N,T}) where {N,K,T}
    V = MMatrix{K,N,T}(X)
    @inbounds for j in 1:N
        for i in 1:j-1, c in 1:K
            V[c, j] -= L[j, i] * V[c, i]
        end
        for c in 1:K
            V[c, j] *= L[j, j]
        end
    end
    return SMatrix(V)
end

@inline function _backward(L::SMatrix{N,N}, x::SVector{N,T}) where {N,T}
    v = MVector{N,T}(x)
    @inbounds for j in N:-1:1
        for i in j+1:N
            v[j] -= L[i, j] * v[i]
        end
        v[j] *= L[j, j]
    end
    return SVector(v)
end

# --- Change of l for a change δ of the offers (carbon, hydrogen, oxygen, silicate; in the units of LIQ_ALL) and the misfit undone
@inline _response(q::Liquid{T}, δ::SVector{4}) where {T} =
    _backward(q.L, transpose(q.V) * vcat(δ, SVector(zero(T), -one(T)))) ./ q.d

# --- Change of the share z_i per unit of each column of Γ
@inline _share_response(q::Liquid{T}, i) where {T} = q.V *
    vec(_forward(q.L, _mix(q.ρ, SMatrix{1,N_LIQ,T}(ntuple(j -> j == i ? q.d[i] : zero(T), Val(N_LIQ))))))
