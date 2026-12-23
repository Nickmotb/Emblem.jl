# The balances of a point: carbon, hydrogen, oxygen and silicate over its solid, its melt and its fluid.
#   Unknowns  X   ln a_C below its saturation (graphite or carbonate)
#             la  ln a_H2O
#             σ   position along the solid's iron curve: log10 fO2 and the solid's oxygen (iron.jl)
#             s   ln a_s, the silicate activity
#             and per liquid its amount u = ln n and its ln shares l (energy.jl)
#   Balances  ln(held/budget) = 0 for C and H, oxygen held = budget, silicate, Σ shares = 1 for each liquid
# A liquid follows its surroundings through one 6×6 matrix (Liquid.Γ): its shares are eliminated one liquid at a time, and what is
# left is a system in (X, la, σ, s, u₁, u₂).
# ======================================================================================================
# ======================================================================================================

# --- Balance of an element: closed, no such element, its variable imposed (Fix), or opened to an imposed fluid amount
@enum Balance::UInt8 CLOSED ABSENT IMPOSED AMOUNT

const LA_FLOOR = -150.0                                        # ln a_H2O at which a solid that could still hold more has it all


# Terms of a point
# ======================================================================================================

"""
    point_terms(p, pc, s, fe_curve, water_curve, fix = Fix())

What every host of the point `p` holds, as functions of the unknowns, and the law of its liquids.
"""
function point_terms(p::Point, pc::PointConstants, s::Settings, fe_curve::SolidFeCurve, water_curve::SolidWaterCurve,
                     fix::Fix = Fix())
    _check_point_fix(p, s, fix)
    return _point_terms(p, pc, s, fe_curve, water_curve, fix)
end

# --- A Fix the point cannot take (checked on the host: a kernel builds its terms with _point_terms)
_check_point_fix(p::Point, s::Settings, fix::Fix) =
    fH2_fixed(fix) && p.P > s.fluid_Pmax &&
        throw(ArgumentError("Fix: fH2 cannot be imposed above fluid_Pmax = $(s.fluid_Pmax) GPa (its liquids hold no H2)"))

@inline function _point_terms(p::Point, pc::PointConstants, s::Settings, fe_curve::SolidFeCurve,
                              water_curve::SolidWaterCurve, fix::Fix)
    si, mi = SolidIronTerm(p, fe_curve), MeltIronTerm(p)
    hasC = aC_fixed(fix) || 2ATOMIC_MASS.O / ATOMIC_MASS.C * p.C > _oxygen_tol(p, s, si, mi)
    hasH = fH2_fixed(fix) || ATOMIC_MASS.O / SPECIES_MASS.H2O * p.H > _oxygen_tol(p, s, si, mi)
    on   = liquid_species(s, hasC, hasH, p.P > s.fluid_Pmax)
    return (iron_melt   = mi,
            iron_solid  = si,
            C_solid     = SolidCarbonTerm(p, pc, s, fe_curve),
            water_solid = SolidWaterTerm(p, water_curve),
            liquid      = LiquidLaw(p.P, p.T, no_melt(p) ? p.solid : p.melt, pc.lnK, on; melt_H2 = s.melt_H2),   # no melt: the rock's
            fix         = fix)
end

# --- Closure asked of the oxygen balance [g O / g point]. An element whose oxygen is below it cannot be seen: left out
@inline _iron_capacity(si, mi) = max(si.stoich + si.floor, mi.cap)
@inline function _oxygen_tol(p::Point{F}, s::Settings, si, mi) where {F}
    cap = _iron_capacity(si, mi)
    T   = typeof(primal(zero(F)))
    return max(tol_for(s.tol, T) * max(abs(p.Oex), cap / 10^6), tol_for(s.tol_floor, T) * (p.C + p.H + cap))
end


# System
# ======================================================================================================

struct System{F<:Real,S,W}
    law::LiquidLaw{F}
    free::LiqVec{Bool}      # species of a free fluid
    iron_melt::MeltIronTerm{F}
    iron_solid::S
    C_solid::SolidCarbonTerm{F}
    water_solid::W
    N::SVector{3,F}         # budgets: carbon, hydrogen (as H2O) [mol / g point], excess oxygen [g O / g point]
    Nm::F                   # silicate oxygens of the melt [mol / g point]
    Nr::F                   # and of the rock without melt: the most a liquid can take from it
    las::F                  # ln a_s of a liquid beside the solid
    set::SVector{4,F}       # imposed ln a_C, ln fH2, log10 fO2, ln n of the fluid
    rows::NTuple{3,Balance} # carbon, hydrogen, oxygen
    melt::Bool              # the point has melt
    fluid::Bool             # a free fluid may form
    tol::F                  # closure of the oxygen in units of its row
    lin::F                  # oxygen misfit up to which its row is linear, logarithmic beyond [g O / g point]
    ref::F                  # unit of the row
end

const OXYGEN_LINEAR = 0.1                                      # `lin` as a share of the point's C + H + iron capacity

function System(p::Point, s::Settings, tm)
    fix  = tm.fix
    w    = tm.liquid
    F    = promote_type(typeof(w.rK2), typeof(p.Oex), typeof(tm.iron_solid.Ms), typeof(tm.C_solid.fE), typeof(tm.iron_melt.logK),
                        _dual_type(fix))
    c(x) = convert(F, x)

    # What closes, or is imposed
    hasC, hasH = w.on[LQ.CO3], w.on[LQ.H2O]
    amount(o, k) = n_fixed(fix) && o === k
    o    = opened_budget(fix)
    rows = (aC_fixed(fix)  ? IMPOSED : amount(o, :C) ? AMOUNT : hasC ? CLOSED : ABSENT,
            fH2_fixed(fix) ? IMPOSED : amount(o, :H) ? AMOUNT : hasH ? CLOSED : ABSENT,
            fO2_fixed(fix) ? IMPOSED : amount(o, :O) ? AMOUNT : CLOSED)

    # Closure of the oxygen
    tol  = _oxygen_tol(p, s, tm.iron_solid, tm.iron_melt)
    lin  = c(OXYGEN_LINEAR) * (p.C + p.H + _iron_capacity(tm.iron_solid, tm.iron_melt))
    ref  = sqrt(lin * tol / tol_for(s.tol, typeof(primal(zero(F)))))

    free = LiqVec{Bool}(ntuple(i -> w.on[i] && (s.silicate || i <= N_SPECIES), Val(N_LIQ)))
    melt = !no_melt(p)

    return System(_in(F, w), free, _in(F, tm.iron_melt), tm.iron_solid, _in(F, tm.C_solid), tm.water_solid,
                  SVector{3,F}(p.C / c(ATOMIC_MASS.C), p.H / c(SPECIES_MASS.H2O), p.Oex),
                  c(p.phi * silicate_oxygens(oxide_moles(p.melt))), c((1 - p.phi) * silicate_oxygens(oxide_moles(p.solid))),
                  c(ln_as_solid(p.T, tdry(p))), SVector{4,F}(fix.lnaC, fix.lnfH2, fix.logfO2, fix.lnn), rows, melt,
                  !fluid_off(fix), c(tol / ref), lin, c(ref))
end

# --- Terms in the number type F; a Fix's own type counts only where it carries a derivative
@inline _in(::Type{F}, t::MeltIronTerm) where {F}    = MeltIronTerm{F}(t.cap, t.logK)
@inline _in(::Type{F}, t::SolidCarbonTerm) where {F} = SolidCarbonTerm{F}(t.NC, t.fE, t.w, t.cw, t.carb)
@inline _in(::Type{F}, w::LiquidLaw) where {F}       = LiquidLaw{F}(w.A, w.B, w.q0, w.rK2, w.on, w.lnf_H2)
@inline _dual_type(::Fix{G}) where {G}               = G <: AbstractFloat ? Bool : G


# Unknowns
# ======================================================================================================

struct Unknowns{K,F<:Real}
    h::SVector{4,F}                 # X, la, σ, s
    u::SVector{K,F}                 # ln amount of each liquid
    l::NTuple{K,LiqVec{F}}          # their ln shares
    whole::Bool                     # without melt: the liquid holds the whole rock, not the share the solid lets go
end

# --- What the solid, the melt's iron and the budgets see at h: ln a_C, log10 fO2, their slopes in σ, the oxygen of the iron
@inline function _surroundings(sys::System{F}, h) where {F}
    f, df, O, dO = along(sys.iron_solid, h[3])
    Om, dOm = oxygen(sys.iron_melt, f)
    cap, dcap = aCcap(sys.C_solid, f)
    return (x = h[1] + cap, dx = dcap * df, f = f, df = df, O = O + Om, dO = dO + dOm * df)
end

# --- Offers of the surroundings to liquid k (the melt, where there is one, is the first)
@inline _offers(sys::System, h, e, k) = offers(sys.law, e.x, h[2], e.f, h[4], sys.melt && k == 1 ? sys.law.on : sys.free)

# --- Carbon of the solid, given what the liquids hold: (carbon, slope in X, slope in the liquids' carbon). At an imposed a_C what the
#     liquids leave of the budget, at most what the solid holds at that activity
@inline function _solid_carbon(sys::System{F}, X, held) where {F}
    sys.rows[1] == ABSENT && return zero(X), zero(X), zero(F)
    C, dC = carbon(sys.C_solid, X)
    sys.rows[1] == IMPOSED || return C, dC, zero(F)
    left = sys.N[1] - held
    left <= 0 && return zero(C), zero(C), zero(F)
    return left < C ? (left, zero(C), -one(F)) : (C, dC, zero(F))
end


# Rows
# ======================================================================================================

# --- Residuals of the balances and their slopes, the liquids' own misfit already undone (r: right-hand side)
struct Rows{N,K,F<:Real,N2}
    F::SVector{N,F}
    r::SVector{N,F}
    J::SMatrix{N,N,F,N2}
    liquids::NTuple{K,Liquid{F}}
    P::SMatrix{4,4,F,16}            # slopes of the offers' (x, la, ½ ln10 f, s) in h
end

@inline function balances(sys::System{F}, z::Unknowns{K,F}) where {K,F}
    X, la = z.h[1], z.h[2]
    e  = _surroundings(sys, z.h)
    k2 = convert(F, LN10) / 2
    o1, o0 = one(F), zero(F)
    P  = SMatrix{4,4,F}(o1, o0, o0, o0, o0, o1, o0, o0, e.dx, o0, k2 * e.df, o0, o0, o0, o0, o1)
    Q  = ntuple(k -> liquid(sys.law, z.l[k], _offers(sys, z.h, e, k)), Val(K))
    n  = map(exp, z.u)

    # What the liquids hold (carbon, hydrogen, oxygen, silicate), its slopes in h, and its change as their misfit is undone
    a, da, a0 = zero(SVector{4,F}), zero(SMatrix{4,4,F}), zero(SVector{4,F})
    for k in 1:K
        G   = Q[k].Γ
        a  += n[k] * Q[k].m
        da += n[k] * _heads(G) * P
        a0 -= n[k] * SVector(G[1, 6], G[2, 6], G[3, 6], G[4, 6])
    end

    # A row: its value, its slopes in h beside the liquids, its slopes in what the liquids hold
    MO = convert(F, ATOMIC_MASS.O)
    Cs, dCsX, dCsa = _solid_carbon(sys, X, a[1])
    share, dshare  = carbonate_share(sys.C_solid, e.f)
    Hs, dHs = hydrogen(sys.water_solid, la)
    v0 = zero(SVector{4,F})
    fluid = K > 0 && AMOUNT in sys.rows ? _molecules(sys, z, Q, P) : (o0, v0, zero(SVector{K,F}), o0)

    # Carbon
    DC = Cs + a[1]
    rC = sys.rows[1] == CLOSED  ? (log(DC / sys.N[1]), SVector(dCsX, o0, o0, o0) / DC, SVector(o1, o0, o0, o0) / DC) :
         sys.rows[1] == IMPOSED ? _imposed_carbon(sys, X, e) : (X, SVector(o1, o0, o0, o0), v0)

    # Hydrogen
    DH = Hs + a[2]
    rH = sys.rows[2] == CLOSED  ? (_floor(sys) ? (la - convert(F, LA_FLOOR), SVector(o0, o1, o0, o0), v0) :
                                   (log(DH / sys.N[2]), SVector(o0, dHs, o0, o0) / DH, SVector(o0, o1, o0, o0) / DH)) :
         sys.rows[2] == IMPOSED ? (la - (sys.set[2] - sys.law.lnf_H2 + k2 * e.f), SVector(o0, o1, -k2 * e.df, o0), v0) :
                                  (la, SVector(o0, o1, o0, o0), v0)

    # Oxygen
    x  = (e.O + MO * (2share * Cs + a[3]) - sys.N[3]) / sys.lin
    dx = 1 / (sys.ref * sqrt(1 + x^2))
    rO = sys.rows[3] == CLOSED ?
         (sys.lin / sys.ref * asinh(x), dx * SVector(2MO * share * dCsX, o0, e.dO + 2MO * dshare * e.df * Cs, o0),
          dx * MO * SVector(2share * dCsa, o0, o1, o0)) :
         (e.f - sys.set[3], SVector(o0, o0, e.df > 0 ? e.df : o1, o0), v0)          # on a vertical stretch f stays as it is

    # Silicate: all of the melt's is in the liquids (or all of the rock's), else the solid's activity
    all_in = K > 0 && (sys.melt || z.whole)
    rS = all_in ? (log(a[4] / _all_silicate(sys)), v0, SVector(o0, o0, o0, o1) / a[4]) :
                  (z.h[4] - sys.las, SVector(o0, o0, o0, o1), v0)

    # Assembled
    N = 4 + K
    R, r, J = MVector{N,F}(undef), MVector{N,F}(undef), MMatrix{N,N,F}(undef)
    rows = (rC, rH, rO, rS)

    @inbounds for i in 1:4
        if i < 4 && sys.rows[i] == AMOUNT                      # the opened budget's row: the fluid's amount
            R[i], r[i] = fluid[1], fluid[1] + fluid[4]
            for j in 1:4; J[i, j] = fluid[2][j]; end
            for k in 1:K; J[i, 4+k] = fluid[3][k]; end
            continue
        end

        v, dh, dl = rows[i]
        t = dh + da' * dl
        R[i], r[i] = v, v + sum(dl .* a0)
        for j in 1:4; J[i, j] = t[j]; end
        for k in 1:K; J[i, 4+k] = n[k] * sum(dl .* Q[k].m); end
    end

    @inbounds for k in 1:K
        G, S = Q[k].Γ, Q[k].S
        t = P' * SVector(G[1, 5], G[2, 5], G[3, 5], G[4, 5]) / S
        R[4+k], r[4+k] = log(S), log(S) - G[5, 6] / S
        for j in 1:4; J[4+k, j] = t[j]; end
        for j in 1:K; J[4+k, 4+j] = o0; end
    end

    return Rows(SVector(R), SVector(r), SMatrix(J), Q, P)
end

@inline _heads(G::SMatrix{6,6,F}) where {F} = SMatrix{4,4,F}(ntuple(k -> G[(k-1)%4+1, (k-1)÷4+1], Val(16)))
@inline _all_silicate(sys::System) = sys.melt ? sys.Nm : sys.Nr
@inline _floor(sys::System{F}) where {F} = first(hydrogen(sys.water_solid, convert(F, LA_FLOOR))) >= sys.N[2]

# --- An imposed a_C, held at saturation where it is above it
@inline function _imposed_carbon(sys::System{F}, X, e) where {F}
    t = sys.set[1] - (e.x - X)
    return t < 0 ? (X - t, SVector(one(F), zero(F), e.dx, zero(F)), zero(SVector{4,F})) :
                   (X, SVector(one(F), zero(F), zero(F), zero(F)), zero(SVector{4,F}))
end

# --- The amount of the free fluid (the last liquid) without its silicate against the imposed one: ln ratio, slopes in h and in the
#     liquids' u, change as the misfit is undone
@inline function _molecules(sys::System{F}, z::Unknowns{K,F}, Q, P) where {K,F}
    q  = Q[K]
    M  = q.S - q.z[LQ.O]
    g  = SVector{6,F}(ntuple(j -> q.Γ[5, j], Val(6))) - _share_response(q, LQ.O)
    t  = P' * SVector(g[1], g[2], g[3], g[4]) / M
    return z.u[K] + log(M) - sys.set[4], t, setindex(zero(SVector{K,F}), one(F), K), -g[6] / M
end
