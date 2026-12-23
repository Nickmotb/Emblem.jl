# MgO-SiO2-H2O for DHMS assessment: Komabayashi & Omori (2006, PEPI 156)
# 
# Per solved point, the MSH system is resolved taking into account the cost of moving water from
# the NAM phase into the DHMS. This is done by correcting the gibbs surfaces with a cost term and a
# scaling term proportional to aH2O.
# ======================================================================================================
# ======================================================================================================


# Data
# ======================================================================================================

# --- One row of K&O Tables 3-4 as printed (MgO, SiO2, H2O per formula; ΔfH [kJ], S; Cp a..g; V0 [J bar⁻¹], K'0, K'T;
#     β0-β3, α0-α3), scaled to SI here. Generic so the phase-H fit can differentiate through it.
ko_row(m, s, h, H, S, a, b, c, d, e, f, g, V0, Kp, KpT, β0, β1, β2, β3, α0, α1, α2, α3) =
    (m = float(m), s = float(s), h = float(h), H = 1e3H, S = float(S), a = float(a), b = 1e-5b, c = float(c),
     d = 1e-5d, e = float(e), f = float(f), g = float(g), V0 = float(V0), Kp = float(Kp), KpT = 1e-4KpT,
     β0 = 1e-7β0, β1 = 1e-10β1, β2 = 1e-15β2, β3 = 1e-17β3, α0 = 1e-5α0, α1 = 1e-9α1, α2 = float(α2), α3 = float(α3))

# Rows of KO16: phA, cHu, phE, phD, shB, hyWad, hyRin, br, fo, hen, wd, rg, aki, pv, per, stv, phH
const KO16 = (
    ko_row(7, 2, 3, -7139.989, 341, 648.79, 6869.1, -27008600, 0, 2347599591, -327, 9301.7, 15.44, 5.7, 0, 9.4816, 2.5538, -3.1507, 4.0619, 6.8482, -1.7420, -0.013093, 0.9623375),
    ko_row(9, 4, 1, -9608.049, 461.6, 782.53, 5471.7, -40286200, 0, 4695199864, -654, 19173.9, 19.785, 4, 0, 7.5706, 1.3905, 12.4692, 0.9887, 5.2104, -1.1913, -0.011055, 1.0429425),
    ko_row(2.33, 1.26, 1.3, -2979.229, 166, 288.8505, 2640.909, -10337160, 0, 748030423, -435.33, 2335, 6.516, 5, 0, 9.9404, 2.6774, -3.3071, 4.2587, 6.8482, -1.7420, -0.013093, 0.9623375),
    ko_row(1.18, 1.58, 1.13, -2456.7, 78, 254.2082, 1892.094, -8907106, 0, 721473646, -545.89, -8.383, 4.652, 4.1, 0, 5.6696, 1.1502, 8.5807, 1.0285, 2.319, 9.04, -0.003966, 0.7496),
    ko_row(10, 3, 2, -9648.078, 255, 827.28, 7125, -33587400, 0, 2748529727, -1036.5, 19059.8, 18.615, 5.8, 0, 6.5213, 1.6086, 3.4921, 2.1713, 1.8609, 0, 0, 0),
    ko_row(1.88, 1, 0.12, -2121.097, 84, 172.9, 1129, -1077100, 0, -218700000, 0, -13477, 4.104, 4.2, 0, 6.0432, 1.3283, 7.9979, 1.4188, 1.8609, 0, 0, 0),
    ko_row(1.91, 0.99, 0.11, -2120.883, 73.2, 158.56, 1220, -12297000, 0, 1484100000, 0, 7971.9, 3.991, 5, 0, 5.7947, 1.6369, -5.0022, 2.8422, 1.6149, 0, 0, 0),
    ko_row(1, 0, 1, -925.5, 64.4, 103.01, 1653.3, -2746200, 0, -136.5, 0, -114.1, 2.463, 4.712, 10, 17.5100, -0.0549, 204.4500, 11.0500, 8.7540, 18.0900, -0.02218, 0.5843),
    ko_row(2, 1, 0, -2174.14, 95.6, 165.8, 1855, -3971000, 0, 286100000, 0, -5610, 4.367, 5.2, 2, 7.4270, 1.2400, 6.9000, 1.7020, 2.0100, 13.9000, 0.001627, -0.338),
    ko_row(1, 1, 0, -1544.823, 65.3, 144.45, 188.2, -1350000, 0, 461200000, 0, -19380, 3.0918, 3.6, 1.5, 8.8958, 1.3547, 31.7162, 1.1524, 3.8770, 4.5002, 0.0003439, -1.723621),
    ko_row(2, 1, 0, -2140.5, 95, 172.9, 1129, -1077100, 0, -218700000, 0, -13477, 4.054, 4.3, 3, 5.5128, 0.9202, 8.8490, 1.1529, 2.3190, 9.04, -0.003966, 0.7496),
    ko_row(2, 1, 0, -2132.1, 90.6, 158.56, 1220, -12297000, 0, 1484100000, 0, 7971.9, 3.965, 4.3, 6, 5.07778, 1.3371, -29.854, 2.7822, 1.225, 11.04, 0.002496, -0.511),
    ko_row(1, 1, 0, -1494.1, 58.3, 125.5, 530.3, -6282000, 0, 766500000, 0, -3040, 2.635, 4, 3, 4.504, 0.82987, -3.8777, 1.2095, 2.2704, 6.8209, -0.001809, 0.3851),
    ko_row(1, 1, 0, -1449.5, 63.6, 137.9, 156.4, -3191000, 0, 719200000, 0, -14590, 2.4447, 4.1, 0, 3.7184, 0.23496, 22.508, 0, 4.903, -2.307, -0.01812, 2.543),
    ko_row(1, 0, 0, -601.49, 26.94, 45.49, 477.3, -2160000, 0, 174400000, 0, 2411, 1.125, 4.17, 0.4, 5.875, 1.101, 13.7, 0.48, 3.64, 8.35, 0.00085, -0.95),
    ko_row(0, 1, 0, -874, 24.642, 85.78, 0, -3605000, 0, 451100000, -345.5, 0, 1.401, 6, 10, 2.954, 0.8961, -32.9, 2.331, 0.23, 12, 0.0062, -1.13))
const KO_WATER = ko_row(0, 0, 1, -241.814, 188.83, 7.368, 2746.8, -223160, -0.48117, 0, 361.74, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)  # Robie et al. 1978
const KO_DHMS  = (true, true, true, true, true, false, false, true, false, false, false, false, false, false, false, false, true)

# --- Experimental a_H2O of K&O (P [GPa], T [°C], a), a = 1 anchors below 700 °C and to 9 GPa (Komabayashi et al. 2005)
const KO_AH2O = ((5.0, 550.0, 1.0), (6.0, 620.0, 1.0), (7.1, 690.0, 1.0), (9.0, 800.0, 1.0), (11.7, 580.0, 1.0),
                 (14.6, 550.0, 1.0), (21.55, 728.0, 1.0), (25.0, 750.0, 1.0), (12.2, 1024.0, 0.68), (12.8, 1156.0, 0.68),
                 (13.5, 1200.0, 0.60), (14.5, 1232.0, 0.60), (15.0, 900.0, 0.85), (16.6, 988.0, 0.85), (16.1, 1176.0, 0.54),
                 (17.0, 1100.0, 0.54), (19.1, 1180.0, 0.13), (19.9, 1140.0, 0.13), (20.0, 1200.0, 0.13), (23.3, 1250.0, 0.08),
                 (25.0, 1200.0, 0.10), (26.3, 1224.0, 0.10), (28.0, 1116.0, 0.10), (26.0, 1400.0, 0.05), (31.0, 1040.0, 0.03),
                 (24.8, 1560.0, 0.012))


# Thermodynamics
# ======================================================================================================

# --- Apparent Gibbs energy [J mol⁻¹] at P [GPa], T [K]: closed-form Cp integrals from 298.15 K, Murnaghan ∫V dP
function g_ko(p, P, T)
    T0 = 298.15
    H = p.H + p.a * (T - T0) + p.b / 2 * (T^2 - T0^2) - p.c * (1 / T - 1 / T0) + p.d / 3 * (T^3 - T0^3) -
        p.e / 2 * (T^-2 - T0^-2) + 2p.f * (sqrt(T) - sqrt(T0)) + p.g * log(T / T0)
    S = p.S + p.a * log(T / T0) + p.b * (T - T0) - p.c / 2 * (T^-2 - T0^-2) + p.d / 2 * (T^2 - T0^2) -
        p.e / 3 * (T^-3 - T0^-3) - 2p.f * (T^-0.5 - T0^-0.5) - p.g * (1 / T - 1 / T0)
    p.V0 == 0 && return H - T * S
    V1 = p.V0 * exp(p.α0 * (T - T0) + p.α1 / 2 * (T^2 - T0^2) + p.α2 * log(T / T0) - p.α3 * (1 / T - 1 / T0))
    K  = 1 / (p.β0 + p.β1 * T + p.β2 * T^2 + p.β3 * T^3)                                          # [bar]
    Kp = p.Kp + p.KpT * (T - T0) * log(T / T0)
    return H - T * S + V1 * K / (Kp - 1) * ((1 + Kp * (1e4P - 1) / K)^(1 - 1 / Kp) - 1)
end

# --- μ_H2O [J mol⁻¹] of pure water: Robie 1-bar G, Pitzer & Sterner to 1 GPa, Brodholt & Wood ∫V dP above.
function mu_h2o(P, T)
    g = g_ko(KO_WATER, zero(P), T) + R_GAS * T * log(1e4fh2o_ps94(clamp(P, 1e-4, 1.0), T))
    P <= 1 && return g
    V1, V2 = bw93_V(1e4, T), bw93_V(1e4P, T)
    return g + 0.1 * (1e4P * V2 - 1e4V1 - (_bw93_F(V2, T) - _bw93_F(V1, T)))                     # cm³ bar → J
end


# a_H2O map: thin-plate spline in (P/5, T[°C]/200)
# ======================================================================================================

struct AH2OFit{N,F}
    x::SVector{N,F}
    y::SVector{N,F}
    w::SVector{N,F}
    c::SVector{3,F}
    Pmax::F
end

# --- Smoothing fit through the K&O activities plus extra rows (P, T[°C], a): (K + nλI) w + T c = ln a, λ = 0
#     interpolates; held flat outside 5-Pmax GPa, 500-1600 °C
function ah2o_fit(extra = (); Pmax = 35.0, λ = 0.0)
    Q = (KO_AH2O..., extra...)
    n = length(Q)
    x = [q[1] / 5 for q in Q]; y = [q[2] / 200 for q in Q]
    φ(r) = r > 0 ? r^2 * log(r) : 0.0
    A = [[φ(hypot(x[i] - x[j], y[i] - y[j])) + (i == j) * n * λ for i in 1:n, j in 1:n] [ones(n) x y]; [ones(n) x y]' zeros(3, 3)]
    # Q's values are what the water-saturated runs need in all; the liquid beside them has its own a_H2O (liquid_aH2O),
    # the correction is the rest
    c = dense_solve(A, [[min(log(q[3]) - log(liquid_aH2O(Float64(q[1]), q[2] + T_ZERO_C)), 0.0) for q in Q]; zeros(3)])
    return _ah2o_pack(Val(n), x, y, c, Float64(Pmax))
end

# --- Function barrier: the node count becomes a type parameter here
_ah2o_pack(::Val{N}, x, y, c, Pmax) where {N} =
    AH2OFit{N,Float64}(SVector{N}(x), SVector{N}(y), SVector{N}(c[1:N]), SVector{3}(c[N+1:N+3]), Pmax)

function ln_ah2o(P, T, A::AH2OFit{N}) where {N}
    x = clamp(P, 5.0, A.Pmax) / 5; y = clamp(T - T_ZERO_C, 500.0, 1600.0) / 200
    s = A.c[1] + A.c[2] * x + A.c[3] * y
    for i in 1:N
        r = hypot(x - A.x[i], y - A.y[i])
        r > 0 && (s += A.w[i] * r^2 * log(r))
    end
    return min(s, zero(s))
end


# Minimisation
# ======================================================================================================

# --- Exact minimum of Σ n G over MgO-SiO2 (moles NM, NS) with H2O at fixed μ: at most two solids
#     Returns the pair (i, j) and its moles (ni, nj).
function msh_min(NM, NS, G, K)
    best = convert(typeof(NM * G[1]), Inf); bi = 0; bj = 0; bni = zero(NM); bnj = zero(NM)
    for i in 1:length(K), j in i+1:length(K)
        mi, si, mj, sj = K[i].m, K[i].s, K[j].m, K[j].s
        det = mi * sj - mj * si
        abs(det) < 1e-12 && continue
        ni = (NM * sj - NS * mj) / det; nj = (mi * NS - si * NM) / det
        (ni < -1e-12 || nj < -1e-12) && continue
        g = ni * G[i] + nj * G[j]
        g < best && (best = g; bi = i; bj = j; bni = max(ni, zero(ni)); bnj = max(nj, zero(nj)))
    end
    return bi, bj, bni, bnj
end

# --- The pairs that can hold (NM, NS), for many minimisations at one composition: which pairs qualify depends on
#     NM, NS only (not on μ). Kept in msh_min's order with its arithmetic (raw moles in Σ n G, clamped ones
#     returned), so msh_min(ps, G) == msh_min(NM, NS, G, K) bitwise. A, H, D: each pair's Σ n G = A − H μ at fixed
#     P, T and whether it holds a DHMS (_msh_lines!)
struct MSHPairs{F<:Real}
    n::Base.RefValue{Int}
    i::Vector{Int}; j::Vector{Int}
    ri::Vector{F}; rj::Vector{F}                    # raw moles
    ci::Vector{F}; cj::Vector{F}                    # clamped at 0
    A::Vector{F}; H::Vector{F}; D::Vector{Bool}
end
function MSHPairs{F}(np::Integer = 136) where {F<:Real}  # 17 phases: 136 pairs
    z() = zeros(F, np)
    return MSHPairs{F}(Ref(0), zeros(Int, np), zeros(Int, np), z(), z(), z(), z(), z(), z(), falses(np))
end

function msh_pairs!(ps::MSHPairs, NM, NS, K)
    n = 0
    for i in 1:length(K), j in i+1:length(K)
        mi, si, mj, sj = K[i].m, K[i].s, K[j].m, K[j].s
        det = mi * sj - mj * si
        abs(det) < 1e-12 && continue
        ni = (NM * sj - NS * mj) / det; nj = (mi * NS - si * NM) / det
        (ni < -1e-12 || nj < -1e-12) && continue
        n += 1
        ps.i[n], ps.j[n], ps.ri[n], ps.rj[n] = i, j, ni, nj
        ps.ci[n], ps.cj[n] = max(ni, zero(ni)), max(nj, zero(nj))
    end
    ps.n[] = n
    return ps
end

function msh_min(ps::MSHPairs{F}, G) where {F}
    best = convert(promote_type(F, eltype(G)), Inf); bi = 0; bj = 0; bni = zero(F); bnj = zero(F)
    @inbounds for k in 1:ps.n[]
        g = ps.ri[k] * G[ps.i[k]] + ps.rj[k] * G[ps.j[k]]
        g < best && (best = g; bi = ps.i[k]; bj = ps.j[k]; bni = ps.ci[k]; bnj = ps.cj[k])
    end
    return bi, bj, bni, bnj
end

# --- Lower envelope over μ ∈ [μa, μb] of the pair lines k with sel(k): its breakpoints into pts (μa first, μb last)
#     and the line active from each into act. As μ rises, lines holding more water (larger H) take over
function msh_envelope!(pts::AbstractVector, act::Vector{Int}, ps::MSHPairs, μa, μb, sel::S) where {S}
    empty!(pts); empty!(act)
    c = 0; gb = convert(promote_type(eltype(ps.A), typeof(μa)), Inf)
    @inbounds for k in 1:ps.n[]
        sel(k) || continue
        g = ps.A[k] - ps.H[k] * μa
        (g < gb || (g == gb && ps.H[k] > ps.H[c])) && (gb = g; c = k)
    end
    c == 0 && return 0
    μ = μa; push!(pts, μa); push!(act, c)
    while true
        nx = 0; μx = μb
        @inbounds for m in 1:ps.n[]
            (sel(m) && ps.H[m] > ps.H[c]) || continue
            x = (ps.A[m] - ps.A[c]) / (ps.H[m] - ps.H[c])
            (x > μ && (x < μx || (x == μx && nx > 0 && ps.H[m] > ps.H[nx]))) && (μx = x; nx = m)
        end
        nx == 0 && break
        μ = μx; c = nx; push!(pts, μ); push!(act, c)
    end
    push!(pts, μb)
    return length(act)
end
