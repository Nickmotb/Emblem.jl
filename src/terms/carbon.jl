# The solid's carbon at log10 fO2 = f and ln a_C = cap + X: graphite/diamond below EMOG(D), carbonate above; saturated at the
# cap (X = 0), ramping down below it.
# ======================================================================================================
# ======================================================================================================

struct SolidCarbonTerm{F<:Real}
    NC::F           # carbon budget [mol / g point]
    fE::F           # log10 fO2 of EMOG(D)
    w::F            # ramp width below saturation [ln aC]
    cw::F           # graphite ⇄ carbonate switch width [log10 fO2]
    carb::Bool      # silicate carbonate cap (false: pure C-O-H, graphite at any fO2)
end

# --- With the solid's own carbonate-graphite buffer (Fe curve emog: oxide potentials of the assemblage, the lowest
#     carbonate), the P-T EMOG where the curve carries none
function SolidCarbonTerm(p::Point, pc::PointConstants, s::Settings, fe::SolidFeCurve)
    NC = p.C / convert(float_type(p.C), ATOMIC_MASS.C)
    F  = promote_type(typeof(NC), typeof(pc.logfO2_EMOG), typeof(fe.emog))
    fE = isfinite(fe.emog) ? convert(F, fe.emog) : convert(F, pc.logfO2_EMOG)
    return SolidCarbonTerm{F}(NC, fE, convert(F, s.C_ramp) * convert(F, LN10), s.carbonate_width, s.carbonate)
end

# --- ln aC at saturation, and its slope in f
@inline function aCcap(t::SolidCarbonTerm{F}, f) where {F}
    v = convert(F, LN10) * (t.fE - f)
    return t.carb && v < 0 ? (v, -convert(F, LN10)) : (zero(v), zero(F))
end

# --- Carbonate share of the solid carbon (0 below EMOG(D), 1 above; 0 in pure C-O-H), and its slope in f
@inline function carbonate_share(t::SolidCarbonTerm, f)
    r = logistic((f - t.fE) / t.cw)
    return t.carb ? (r, r * (1 - r) / t.cw) : (zero(r), zero(r))
end

# --- Solid carbon [mol C / g point], and its slope in X
@inline carbon(t::SolidCarbonTerm, X) = (c = t.NC * exp(X / t.w); (c, c / t.w))
