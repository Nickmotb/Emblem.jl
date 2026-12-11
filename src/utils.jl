# Auxilliary functions to ensure smoothness and overflow-safety shared by the oxygen-balance terms.
# ======================================================================================================
# ======================================================================================================

# --- Function declaring the working type under the given inputs (Float32 for GPU kernels, Float64 otherwise, duals if necessary)
@inline float_type(xs...) = typeof(float(zero(promote_type(map(typeof, xs)...))))

# --- Helper to convert the given NamedTuple to the working type from above
@inline to_type(::Type{F}, d::NamedTuple) where {F} = map(v -> convert(F, v), d)

# --- Multiple dispatch to extract the value from Duals, ensures correct conditional evaluation.
@inline primal(x::Real) = x
@inline primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))

# --- Dynamic tolerance for the solver
@inline tol_for(tol, ::Type{F}, k = 64) where {F} = max(convert(F, tol), k * eps(F))

# --- Logistic smoother, used to remove step discontinuities for solver terms.
@inline logistic(z) = z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z))

# --- Smooth maximum of a and b (log-sum-exp with sharpness β)
@inline function softmax2(a, b, β)
    m = max(a, b)
    return m + log(exp(β * (a - m)) + exp(β * (b - m))) / β
end

# --- Smooth ceiling
@inline softcap(v, cap; sharpness = 30) = max(zero(v), -softmax2(-v, -cap, sharpness / cap))

# --- A x = b solve by Gaussian elimination with partial pivoting (used on the host stage when quick)
function dense_solve(A::AbstractMatrix, b::AbstractVector)
    n = size(A, 1)
    M = [A b]
    # Solve
    for k in 1:n
        p = k - 1 + argmax(abs.(M[k:n, k]))
        p != k && (M[[k, p], :] = M[[p, k], :])
        for i in k+1:n
            l = M[i, k] / M[k, k]
            for j in k:n+1
                M[i, j] -= l * M[k, j]
            end
        end
    end
    # Solution vector of the higher type
    x = similar(b, promote_type(eltype(A), eltype(b)), n)
    for i in n:-1:1
        x[i] = (M[i, end] - sum(M[i, j] * x[j] for j in i+1:n; init = zero(eltype(x)))) / M[i, i]
    end
    return x
end
