# The solid's water at ln a_H2O = la: its capacity curve, a power law between nodes.
# ======================================================================================================
# ======================================================================================================

struct SolidWaterTerm{F<:Real,C<:SolidWaterCurve}
    curve::C
    scale::F        # wt% of the solid → mol H2O / g point
end

function SolidWaterTerm(p::Point, curve::SolidWaterCurve)
    F     = float_type(p.phi)
    scale = (1 - p.phi) / (100 * convert(F, SPECIES_MASS.H2O))
    return SolidWaterTerm{typeof(scale),typeof(curve)}(curve, scale)
end

# --- Water capacity at ln a_H2O = la [wt%], and its slope in la. The end segments go on outside the nodes: above a_H2O = 1 the
#     solid is supersaturated, a state the solver only passes through
@inline function capacity(t::SolidWaterTerm, la)
    xs, ys = t.curve.la, t.curve.lC
    n = length(xs)
    k = la <= xs[2] ? 1 : min(searchsortedlast(xs, la), n - 1)
    s = (ys[k+1] - ys[k]) / (xs[k+1] - xs[k])
    c = exp(ys[k] + s * (la - xs[k]))
    return c, c * s
end

# --- Water held [mol H2O / g point], and its slope in la
@inline hydrogen(t::SolidWaterTerm, la) = t.scale .* capacity(t, la)

# --- ln a_H2O at which the solid holds `n` [mol H2O / g point], at most 0
@inline function hydrogen_la(t::SolidWaterTerm, n)
    xs, ys = t.curve.la, t.curve.lC
    l = log(n / t.scale)
    l >= ys[end] && return zero(l)
    for k in length(xs)-1:-1:1
        s = (ys[k+1] - ys[k]) / (xs[k+1] - xs[k])
        (k == 1 || l >= ys[k]) && return s > 0 ? xs[k] + (l - ys[k]) / s : oftype(l, xs[k])
    end
    return zero(l)
end
