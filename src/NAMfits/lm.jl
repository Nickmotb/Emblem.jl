# Levenberg-Marquardt least squares for the NAM and DHMS capacities (setup only, run at precompile).
# ======================================================================================================
# ======================================================================================================

"""
    lm_fit(model, xdata, ydata, p0) -> p

Parameters `p` minimising `sum(abs2, model(xdata, p) .- ydata)`, from the start `p0`.
"""
function lm_fit(model, xdata, ydata, p0::AbstractVector; x_tol = 1e-8, g_tol = 1e-12, maxiter = 1000)
    res(p) = model(xdata, p) .- ydata
    x = collect(float.(p0))
    n = length(x)
    λ = 10.0
    r = res(x)
    S = sum(abs2, r)
    J = ForwardDiff.jacobian(res, x)
    newJ = false
    for _ in 1:maxiter
        newJ && (J = ForwardDiff.jacobian(res, x); newJ = false)
        DtD = max.(vec(sum(abs2, J; dims = 1)), 1e-6)
        JJ  = J' * J
        for i in 1:n
            JJ[i, i] += λ * DtD[i]
        end
        δ  = dense_solve(JJ, -(J' * r))
        Sp = sum(abs2, J * δ .+ r)
        rt = res(x .+ δ)
        St = sum(abs2, rt)
        ρ  = (St - S) / (Sp - S)
        if St < S && ρ > 1e-3
            x .+= δ; r = rt; S = St; newJ = true
            ρ > 0.75 && (λ = max(0.1λ, 1e-16))
        else
            λ = min(10λ, 1e16)
        end
        (maximum(abs, J' * r) < g_tol || sqrt(sum(abs2, δ)) < x_tol * (x_tol + sqrt(sum(abs2, x)))) && break
    end
    return x
end
