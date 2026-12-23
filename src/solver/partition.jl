# What each host holds at the solved state, and the result of a point.
# ======================================================================================================
# ======================================================================================================

"""
    Hosts{F}

Carbon and hydrogen (as H2O) [mol / g point] and excess oxygen [g O / g point] of each host at a state, and the species of its melt
and of its free liquids [mol / g point, slots of `LQ`].
"""
struct Hosts{F<:Real}
    melt::LiqVec{F}
    fluid::LiqVec{F}
    C_solid::F
    share::F                        # carbonate share of C_solid
    H_solid::F
    O_solid::F                      # iron
    O_melt::F                       # iron
end

@inline function Hosts(sys::System{F}, e::Equilibrium{F}) where {F}
    a, b  = ntuple(k -> ifelse.(sys.law.on, e.n[k] * shares(sys.law, e.l[k])[1], zero(F)), Val(2))
    m, v  = sys.melt ? (a, b) : (zero(a), a + b)
    held  = _elements(m + v)
    C     = sys.rows[1] == ABSENT ? sys.N[1] : first(_solid_carbon(sys, e.h[1], held[1]))
    H     = sys.rows[2] == ABSENT ? sys.N[2] : e.hfloor ? sys.N[2] - held[2] : first(hydrogen(sys.water_solid, e.la))
    O     = along(sys.iron_solid, e.h[3])[3]
    return Hosts{F}(m, v, C, first(carbonate_share(sys.C_solid, e.f)), H, O, first(oxygen(sys.iron_melt, e.f)))
end

# --- Carbon, hydrogen, oxygen and silicate oxygen of the species z
@inline _elements(z::LiqVec{F}) where {F} = transpose(SMatrix{N_LIQ,4,F}(LIQ_ALL)) * z

# --- Excess oxygen of all hosts [g O / g point]: the budget an imposed fO2 implies
@inline _held_oxygen(a::Hosts{F}) where {F} =
    a.O_solid + a.O_melt + convert(F, ATOMIC_MASS.O) * (2a.share * a.C_solid + _elements(a.melt + a.fluid)[3])

# --- The species of the melt that carry hydrogen but no water: its reduced gases
const LIQ_REDUCED = LiqVec(ntuple(i -> i in (SP.H2, SP.CH4, SP.C2H6), Val(N_LIQ)))


# Result
# ======================================================================================================

"""
    solve_balances(p::Point, pc::PointConstants, s::Settings, tm[, dev::Device, from]) -> (result, eq::Equilibrium, point)

State in which all hosts `tm` of the point `p` (from `point_terms`) hold its budgets. `from`: a converged solve to start from. Where
the oxygen is opened (`Fix`) `point` carries the budget the state implies.
"""
function solve_balances(p::Point, pc::PointConstants, s::Settings, tm, dev::Device = CPUDevice(), from = nothing)
    e, sys, status = equilibrate(p, s, tm, from === nothing ? nothing : from.eq)
    a   = Hosts(sys, e)
    q   = _oxygen_open(tm.fix) ? _with_Oex(p, _held_oxygen(a), dev) : p
    res = _result(q, sys, e, a, status)
    ex  = _extras(s.extras, (p = q, pc = pc, s = s, tm = tm, sys = sys, e = e, a = a, res = res), dev)
    return (result = _with_extras(res, ex), eq = e, point = q)
end

@inline function _result(p::Point, sys::System{F}, e::Equilibrium{F}, a::Hosts{F}, status::Status) where {F}
    MC, MH, MO = convert(F, ATOMIC_MASS.C), convert(F, SPECIES_MASS.H2O), convert(F, ATOMIC_MASS.O)
    r    = LiqVec{F}(LIQ_REDUCED) .* a.melt
    m, g = _elements(a.melt - r), _elements(r)
    v    = _elements(a.fluid)
    return Result{F,Tuple{}}(status, e.iters, e.f, a.O_solid, a.O_melt, MO * m[3], 2MO * a.share * a.C_solid, MO * v[3], MO * g[3],
                             MC * (1 - a.share) * a.C_solid, MC * a.share * a.C_solid, MC * (m[1] + g[1]), MC * v[1],
                             MH * a.H_solid, MH * m[2], MH * g[2], MH * v[2],
                             first(capacity(sys.water_solid, zero(F))),
                             water_wt(water_tie(sys.law).n, silicate_oxygens(oxide_moles(p.melt))), ())
end

@inline _oxygen_open(fix::Fix) = fO2_fixed(fix) || opened_budget(fix) === :O

# --- The point with the excess-oxygen budget Oex: the checked constructor; in a kernel the other fields as they are (no throw)
@inline _with_Oex(p::Point, Oex, ::Device) = Point(P = p.P, T = p.T, phi = p.phi, Oex = isfinite(Oex) ? Oex : oftype(Oex, p.Oex),
                                                   C = p.C, H = p.H, solid = p.solid, melt = p.melt, Tdry = p.Tdry)
@inline _with_Oex(p::Point{F}, Oex::F, ::GPUDevice) where {F<:Real} =
    Point{F}(Val(:unchecked), p.P, p.T, p.phi, Oex, p.C, p.H, p.solid, p.melt, p.Tdry)
