# Auxilliary functions to ensure smoothness and overflow-safety shared by the oxygen-balance terms.
# ======================================================================================================
# ======================================================================================================

# --- Working float type of the inputs (Int → Float64; Float32, Float64 and Duals kept)
@inline float_type(xs...) = typeof(float(zero(promote_type(map(typeof, xs)...))))
#           |
#     Constants are stored in Float64 and converted to Float32 this type where they are used
#           |
# --- A parameter set (NamedTuple) converted to the working type
@inline to_type(::Type{F}, d::NamedTuple) where {F} = map(v -> convert(F, v), d)

# --- Plain value of a number (Duals stripped): branch on it to fix the side of a kink's derivative.
@inline primal(x::Real) = x
@inline primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))

# --- Tolerance in the working type: the setting, or k ulps where the setting is below the precision
@inline tol_for(tol, ::Type{F}, k = 64) where {F} = max(convert(F, tol), k * eps(F))

# --- Logistic 1/(1 + e^−z), without overflow for large |z|
@inline logistic(z) = z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z))

# --- Smooth maximum of a and b (log-sum-exp with sharpness β)
@inline function softmax2(a, b, β)
    m = max(a, b)
    return m + log(exp(β * (a - m)) + exp(β * (b - m))) / β
end

# --- Smooth ceiling
@inline softcap(v, cap; sharpness = 30) = max(zero(v), -softmax2(-v, -cap, sharpness / cap))
