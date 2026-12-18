# At a trial f = log10 fO2 and x = ln aC each returns the carbon it demands.
#   Melt:  dissolved CO2 and CO, r = mol / mol oxides, from f_CO2 = K aC fO2 and f_CO = K aC √fO2 (laws: thermo/melt_solubility.jl,
#          the melt with its solid; fitted in melt_carbon_fit.jl), their sum softly capped.
#   Solid: graphite/diamond below EMOG(D), carbonate above; saturated at the cap, ramping down below it.
# ======================================================================================================
# ======================================================================================================

# Melt
# ======================================================================================================

struct MeltCarbonTerm{F<:Real}
    n_ox::F         # melt oxide moles [mol / g point]
    lnB2::F         # ln(K′ f G) of CO2 at aC = fO2 = 1: ln r where dilute
    lnBl::F         # ln a of the carbonate (f_CO2 over the carbonate liquid's) at aC = fO2 = 1
    lnB1::F         # ln r_CO at aC = fO2 = 1
    lnr_max::F      # ln r at the ceiling of the dissolved carbon's mole fraction
end

function MeltCarbonTerm(p::Point, pc::PointConstants, s::Settings)
    n    = oxide_moles(p.melt)
    X    = melt_network(n)
    law  = MELT_C.CO2
    lnB2 = pc.lnB_CO2 + _law(typeof(X.Ca), law.cCa) * X.Ca + ln_carbonate_sites(X.N, X.M)
    Xmax = clamp(s.XCO2_max, oftype(s.XCO2_max, 1e-6), oftype(s.XCO2_max, 0.95))
    n_ox = p.phi * sum(n)
    F    = promote_type(typeof(n_ox), typeof(lnB2), typeof(pc.lnB_CO), typeof(Xmax))
    return MeltCarbonTerm{F}(n_ox, lnB2, pc.lnB_liq, pc.lnB_CO, log(Xmax / (1 - Xmax)))
end

# --- Dissolved carbon, capped: (r: mol C / mol oxides, share held as CO2). The cap acts on ln r, lr − ln(1 + exp(z))/k:
#     no effect (below rounding) further than 40/k under it, and not evaluated there
@inline function _melt_carbon(t::MeltCarbonTerm{F}, x, f) where {F}
    k  = convert(F, 30)
    φ  = convert(F, LN10) * f
    l2 = ln_carbonate_open(x + φ + t.lnB2, x + φ + t.lnBl)                # ln r_CO2
    l1 = x + φ / 2 + t.lnB1                                               # ln r_CO
    up = l2 >= l1
    e  = exp(up ? l1 - l2 : l2 - l1)                                      # the minor species over the major one
    s  = up ? 1 / (1 + e) : e / (1 + e)
    lr = (up ? l2 : l1) + log(1 + e)                                      # ln(r_CO2 + r_CO)
    z  = k * (lr - t.lnr_max)
    z < -40 && return exp(lr), s
    return exp(z > 0 ? t.lnr_max - log(1 + exp(-z)) / k : lr - log(1 + exp(z)) / k), s
end

# --- Mole fractions of CO2 and CO in the melt
@inline XCO2(t::MeltCarbonTerm, x, f) = ((r, s) = _melt_carbon(t, x, f); r * s / (1 + r))
@inline XCO(t::MeltCarbonTerm, x, f)  = ((r, s) = _melt_carbon(t, x, f); r * (1 - s) / (1 + r))

# --- Carbon dissolved [mol C / g point]: all species, as CO2
@inline carbon(t::MeltCarbonTerm, x, f)     = t.n_ox * first(_melt_carbon(t, x, f))
@inline carbon_CO2(t::MeltCarbonTerm, x, f) = ((r, s) = _melt_carbon(t, x, f); t.n_ox * r * s)

# --- Excess oxygen of the dissolved carbon, 2 O per CO2 and 1 per CO [g O / g point]
@inline function oxygen(t::MeltCarbonTerm{F}, x, f) where {F}
    r, s = _melt_carbon(t, x, f)
    return convert(F, ATOMIC_MASS.O) * t.n_ox * r * (1 + s)
end


# Solid
# ======================================================================================================

struct SolidCarbonTerm{F<:Real}
    NC::F           # carbon budget [mol / g point]
    fE::F           # log10 fO2 of EMOG(D)
    w::F            # ramp width below saturation [ln aC]
    cw::F           # graphite ⇄ carbonate switch width [log10 fO2]
    carb::Bool      # silicate carbonate cap (false: pure C-O-H, graphite at any fO2)
end

function SolidCarbonTerm(p::Point, pc::PointConstants, s::Settings)
    NC = p.C / convert(float_type(p.C), ATOMIC_MASS.C)
    w  = s.C_ramp * convert(float_type(s.C_ramp), LN10)
    F  = promote_type(typeof(NC), typeof(pc.logfO2_EMOG), typeof(w), typeof(s.carbonate_width))
    return SolidCarbonTerm{F}(NC, pc.logfO2_EMOG, w, s.carbonate_width, s.carbonate)
end

# --- With the solid's own carbonate-graphite buffer (Fe curve emog: oxide potentials of the assemblage, the lowest
#     carbonate), the P-T EMOG where the curve carries none
function SolidCarbonTerm(p::Point, pc::PointConstants, s::Settings, fe::SolidFeCurve)
    NC = p.C / convert(float_type(p.C), ATOMIC_MASS.C)
    w  = s.C_ramp * convert(float_type(s.C_ramp), LN10)
    F  = promote_type(typeof(NC), typeof(pc.logfO2_EMOG), typeof(fe.emog), typeof(w), typeof(s.carbonate_width))
    fE = isfinite(fe.emog) ? convert(F, fe.emog) : convert(F, pc.logfO2_EMOG)
    return SolidCarbonTerm{F}(NC, fE, w, s.carbonate_width, s.carbonate)
end

# --- ln aC at saturation
@inline aCcap(t::SolidCarbonTerm{F}, f) where {F} =
    t.carb ? min(zero(f), convert(F, LN10) * (t.fE - f)) : zero(convert(F, LN10) * f)

# --- Carbonate share of the solid carbon (0 below EMOG(D), 1 above; 0 in pure C-O-H)
@inline carbonate_share(t::SolidCarbonTerm, f) = t.carb ? logistic((f - t.fE) / t.cw) : zero(logistic((f - t.fE) / t.cw))

# --- Saturation ramp of the solid carbon at ln aC = x: 1 at the cap, falling below it
@inline function carbon_ramp(t::SolidCarbonTerm, x, f)
    d = x - aCcap(t, f)
    return exp((primal(d) <= 0 ? d : zero(d)) / t.w)                   # at the cap: slope from below
end

# --- Solid carbon [mol C / g point]
@inline carbon(t::SolidCarbonTerm, x, f) = t.NC * carbon_ramp(t, x, f)

# --- Carbon as carbonate [mol C / g point]
@inline carbonate(t::SolidCarbonTerm, x, f) = carbonate_share(t, f) * carbon(t, x, f)

# --- Excess oxygen as carbonate, 2 O per C [g O / g point]
@inline oxygen(t::SolidCarbonTerm{F}, x, f) where {F} = 2convert(F, ATOMIC_MASS.O) * carbonate(t, x, f)
