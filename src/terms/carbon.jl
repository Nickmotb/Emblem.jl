# At a trial f = log10 fO2 and x = ln aC each returns the carbon it demands.
#   Melt:  dissolved CO2, graphite-saturation buffer of Stagno & Frost (2010) scaled by aC, softly capped.
#   Solid: graphite/diamond below EMOG(D), carbonate above; saturated at the cap, ramping down below it.
# ======================================================================================================
# ======================================================================================================

# Melt
# ======================================================================================================

struct MeltCarbonTerm{F<:Real}
    n_ox::F         # melt oxide moles [mol / g point]
    logB::F         # (P, T) part of log10 melt CO2 at graphite saturation
    Xmax::F         # melt CO2 mole-fraction ceiling
end

function MeltCarbonTerm(p::Point, pc::PointConstants, s::Settings)
    n_ox = p.phi * sum(oxide_moles(p.melt))
    Xmax = clamp(s.XCO2_max, oftype(s.XCO2_max, 1e-6), oftype(s.XCO2_max, 0.95))
    F    = promote_type(typeof(n_ox), typeof(pc.logB_melt), typeof(Xmax))
    return MeltCarbonTerm{F}(n_ox, pc.logB_melt, Xmax)
end

# --- Melt CO2 mole fraction
@inline function XCO2(t::MeltCarbonTerm{F}, x, f) where {F}
    lnv = min(x + convert(F, LN10) * (f + t.logB), oftype(x * f, 50))
    return softcap(exp(lnv), t.Xmax)
end

# --- Carbon dissolved [mol C / g point]
@inline function carbon(t::MeltCarbonTerm, x, f)
    X = XCO2(t, x, f)
    return t.n_ox * X / (1 - X)
end

# --- Excess oxygen as dissolved CO2 [g O / g point]
@inline oxygen(t::MeltCarbonTerm{F}, x, f) where {F} = 2convert(F, ATOMIC_MASS.O) * carbon(t, x, f)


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
