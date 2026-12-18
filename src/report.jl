# Report of a solved point: inputs, redox, C / H / O by host, fluid, water, notes. `report` prints it for a
# solve_point return value (with the post-hoc pass of `outputs` when extras = true); `show` of an `Outputs`
# prints the same sections without the inputs.
# ======================================================================================================
# ======================================================================================================

"""
    report([io::IO = stdout,] sol; extras::Bool = true)
    report([io::IO = stdout,] p::Point, sol, s::Settings = Settings(); extras::Bool = true)
    report([io::IO = stdout,] p::Point, r::Result, s::Settings = Settings())
    report([io::IO = stdout,] r::Result)

Prints the solution `sol = solve_point(p, src, s, …)`, which carries its point and settings, section by
section:
- status and iterations;
- inputs and budgets;
- redox;
- carbon, hydrogen and excess oxygen by host;
- fluid;
- water;
- notes;
- the selected `Result.extras`.

Amounts are in wt% (of the point, the solid or the melt, as stated), shares of the budgets in %, and the fluid
composition in mol%.

`extras = true` (default) adds the fields of the post-hoc pass (`outputs(p, sol, s)`, CPU):
- buffers and Fe redox;
- regimes;
- fluid and water state;
- flags.

`extras = false` prints the lean `Result` only.

A `Result` (one entry of a bulk solve) has no post-hoc state, so it prints the lean sections only, whatever
`extras` says:
- **`report(pts[i], res[i], s)`:** with the inputs, the budgets and the extras' names;
- **`report(res[i])`:** without them, each volatile's total being its sum over hosts.

For the full report of that point, re-solve it: `report(solve_point(pts[i], src, s))`. For a cold bulk solve
this equals `res[i]`.
"""
report(sol::NamedTuple; extras::Bool = true) = report(stdout, sol; extras)
report(io::IO, sol::NamedTuple; extras::Bool = true) = report(io, sol.point, sol, sol.settings; extras)
report(p::Point, sol, s::Settings = Settings(); extras::Bool = true) = report(stdout, p, sol, s; extras)
report(r::Result) = report(stdout, r)

function report(io::IO, p::Point, sol, s::Settings = Settings(); extras::Bool = true)
    r = sol.result
    o = extras ? outputs(p, sol, s) : nothing
    _report(io, p, r, o, s, sol.inner_iters, get(sol, :out_of_grid, false), get(sol, :fix, nothing))
    return nothing
end

function report(io::IO, r::Result)
    _report(io, nothing, r, nothing, nothing, nothing, false)
    return nothing
end

# --- One entry of a bulk solve with its point: the lean sections with the inputs (extras: no post-hoc state here)
function report(io::IO, p::Point, r::Result, s::Settings = Settings(); extras::Bool = true)
    _report(io, p, r, nothing, s, nothing, false)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", o::Outputs)
    _report(io, nothing, o.result, o, nothing, o.inner_iters, o.out_of_grid)
    return nothing
end

# --- All sections; p, o, s may be nothing (no inputs / no post-hoc pass / no extras names), inner nothing for a
#     bare Result (no post-hoc pass possible)
function _report(io::IO, p, r::Result, o, s, inner, oog, fix = nothing)
    _report_head(io, p, r, inner, fix, o)
    isfinite(primal(r.logfO2)) || return nothing
    melt = _has_melt(p, r)
    _report_redox(io, r, o, melt)
    _report_volatile(io, "Carbon", _C_ROWS, r, p === nothing ? nothing : p.C, melt)
    _report_volatile(io, "Hydrogen (as H2O)", _H_ROWS, r, p === nothing ? nothing : p.H, melt)
    _report_volatile(io, "Excess oxygen", _O_ROWS, r, p === nothing ? nothing : p.Oex, melt)
    o === nothing || _report_fluid(io, o)
    _report_water(io, r, o, melt)
    _report_notes(io, o, melt, oog)
    _report_selected(io, r, s)
    o === nothing && println(io, "\npost-hoc fields: ", inner === nothing ?
                             "re-solve the point, report(solve_point(p, src, s))" : "report(sol) or outputs(sol)")
    _rule(io, '═')
    return nothing
end

# --- Separators: the width of the volatile tables
const _W = 56
_rule(io, c = '─') = println(io, c^_W)
_section(io, title) = (println(io); println(io, title); _rule(io))


# Numbers
# ======================================================================================================

# --- x with exactly d decimals
function _fixed(x::Real, d::Int)
    x = Float64(primal(x))
    isfinite(x) || return string(x)
    n  = round(Int, abs(x) * 10.0^d)
    q, f = divrem(n, 10^d)
    sg = x < 0 && n > 0 ? "-" : ""
    return d > 0 ? string(sg, q, ".", lpad(f, d, '0')) : string(sg, q)
end

# --- 3 significant digits; scientific below 1e-3 and from 1e5; exact 0 as "0"
function _g(x::Real)
    x = Float64(primal(x))
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    x == 0 && return "0"
    a = abs(x)
    e = floor(Int, log10(a))
    round(Int, a * 10.0^(2 - e)) >= 1000 && (e += 1)                  # rounds up a decade: 9.996 -> 10.0
    a < 1e-3 || a >= 1e5 ? string(_fixed(x / 10.0^e, 2), "e", e) : _fixed(x, max(0, 2 - e))
end

_signed(x, d) = (v = _fixed(x, d); startswith(v, "-") || !isfinite(primal(x)) ? v : "+" * v)
_wt(x)  = _g(100 * primal(x))                                       # mass fraction -> wt%
_pct(x) = _g(100 * primal(x)) * " %"                                # fraction -> %
_line(io, label, text) = println(io, "  ", rpad(label, 12), text)


# Sections
# ======================================================================================================

const _STATUS_TEXT = Dict(
    NOT_SOLVED      => "not solved",
    BRACKET_FAILED  => "no root of the oxygen balance inside the fO2 window",
    MAXITER_REACHED => "outer iteration limit reached",
    CLOSURE_FAILED  => "C / H / O closure check failed at the root",
    DEFERRED        => "handed back by the GPU profile: re-solve on the CPU",
    OVER_BUDGET     => "Oex above what all hosts hold at the upper fO2 bound: state at that bound",
    UNDER_BUDGET    => "Oex below what all hosts hold at the lower fO2 bound: state at that bound",
    C_UNDERSATURATED => "saturated a_C imposed, but melt and fluid hold more carbon than the budget C",
    INVALID_INPUT   => "input rejected (non-finite, P < 0, T ≤ 0, phi outside [0, 1], C or H < 0): not solved")

function _report_head(io, p, r, inner, fix = nothing, o = nothing)
    _rule(io, '═')
    imposed = r.iters == 0 && r.status != NOT_SOLVED                          # solve_at_fO2: no outer root
    println(io, "Emblem solution: ", r.status, "  (", imposed ? "fO2 imposed" : string(r.iters, " outer"),
            inner === nothing ? "" : string(imposed ? ", " : " / ", inner, " inner"), " iterations)")
    r.status == CONVERGED || println(io, "  ", _STATUS_TEXT[r.status])
    _rule(io, '═')
    p === nothing && return nothing
    println(io)
    println(io, rpad("Point", 11), "P ", _g(p.P), " GPa · T ", _g(p.T), " K · melt fraction ", _wt(p.phi), " wt%")
    open = fix isa Fix && !is_closed(fix)
    oopen = open && (fO2_fixed(fix) || opened_budget(fix) === :O)
    println(io, rpad("Budgets", 11), "Oex ", _wt(p.Oex), oopen ? " (implied)" : "", " · C ", _wt(p.C), " · H (as H2O) ",
            _wt(p.H), "   [wt% of the point]")
    open || return nothing
    println(io, rpad("Imposed", 11), sprint(show, fix)[5:end-1])
    if o !== nothing && (aC_fixed(fix) || fH2_fixed(fix))
        println(io, rpad("Exchanged", 11), "C ", _wt(o.C_exchange), " · H (as H2O) ", _wt(o.H_exchange),
                "   [wt% of the point, given to the outside]", o.aC_capped ? "  (a_C held at its cap)" : "")
    end
    return nothing
end

# --- Melt present: from φ with the inputs, else from any melt-hosted amount
_has_melt(p::Point, _) = p.phi > 0
_has_melt(::Nothing, r) = any(!iszero, (r.C_melt, r.H_melt, r.H_meltH2, r.O_melt, r.O_meltCO2, r.O_meltH2))

const _REDOX_TEXT = Dict(
    REDOX_UNSOLVED        => "unsolved",
    IRON_BUFFERED         => "solid and melt iron between their metal floors and ferric caps",
    SOLID_SATURATED       => "solid iron at its ferric cap: further oxygen goes to the melt and the volatiles",
    MELT_SATURATED        => "melt iron at its ferric cap: further oxygen goes to the solid and the volatiles",
    OXIDANT_EXHAUSTED     => "solid and melt iron both at their ferric caps: no iron sink left",
    SOLID_METAL_SATURATED => "solid iron at its metal floor (most reduced state of the assemblage)",
    MELT_DEPLETED         => "melt ferric iron near zero")

const _CARBON_TEXT = Dict(
    CARBON_UNSOLVED             => "unsolved",
    NO_CARBON                   => "no carbon",
    CARBON_UNDERSATURATED       => "below graphite and carbonate saturation: carbon in the melt and the fluid",
    GRAPHITE_BUFFERED           => "graphite/diamond present (a_C = 1): holds carbon, does not set fO2",
    CARBONATE_SATURATED         => "carbonate present: holds carbon and oxygen",
    CARBONATE_GRAPHITE_BUFFERED => "graphite/diamond + carbonate: they trade oxygen, fO2 held at EMOG/D")

function _report_redox(io, r, o, melt)
    _section(io, "Redox")
    o === nothing && return _line(io, "log10 fO2", _fixed(r.logfO2, 3))
    _line(io, "log10 fO2", string(_fixed(r.logfO2, 3), "   (ΔFMQ ", _signed(o.dFMQ, 2), ", ΔIW ", _signed(o.dIW, 2), ")"))
    _line(io, "iron", o.redox_regime == IRON_BUFFERED && !melt ? "solid iron between its metal floor and ferric cap" :
                      _REDOX_TEXT[o.redox_regime])
    _line(io, "Fe³⁺/ΣFe", string("solid ", _pct(o.FeR_solid), " · melt ", melt ? _pct(o.FeR_melt) : "—"))
    _line(io, "metal", o.metal_wt == 0 ? "none" :
          string(_wt(o.metal_wt), " wt% of the solid · Fe⁰/ΣFe ", _pct(o.FeM_solid), " (oxygen loss ",
                 _pct(o.FeM_diss), " + disproportionation ", _pct(o.FeM_disp), ")"))
    _line(io, "carbon", _CARBON_TEXT[o.carbon_regime])
    return nothing
end

# --- Volatile tables: (phase, part, Result field); the phase name on its first row only
const _C_ROWS = (("solid", "graphite/diamond", :C_graphite), ("", "carbonate", :C_carbonate),
                 ("melt", "CO2 + CO", :C_melt), ("fluid", "", :C_fluid))
const _H_ROWS = (("solid", "water (NAM + hydrous)", :H_solid), ("melt", "H2O + OH", :H_melt),
                 ("", "H2", :H_meltH2), ("fluid", "", :H_fluid))
const _O_ROWS = (("solid", "iron", :O_solid), ("", "carbonate", :O_carbonate), ("melt", "iron", :O_melt),
                 ("", "CO2 + CO", :O_meltCO2), ("", "H2", :O_meltH2), ("fluid", "", :O_fluid))

_row(io, a, b, x, y) = println(io, "  ", rpad(a, 8), rpad(b, 23), lpad(x, 12), " ", lpad(y, 10))

# --- Amounts below 1e-9 of the budget (round-off of the hosts' ramps) print as 0
function _report_volatile(io, title, rows, r, budget, melt)
    v = map(t -> primal(getfield(r, t[3])), rows)
    B = budget === nothing ? sum(v) : primal(budget)
    v = map(x -> abs(x) < 1e-9 * abs(B) ? zero(x) : x, v)
    _section(io, string(rpad(title, 33), lpad("wt% of point", 12), " ", lpad("share", 10)))
    inmelt = false
    for (k, (ph, part, _)) in enumerate(rows)
        ph == "" || (inmelt = ph == "melt")
        inmelt && !melt ? _row(io, ph, part, "—", "—") : _row(io, ph, part, _wt(v[k]), _pct(_share(v[k], B)))
    end
    _rule(io)
    _row(io, "total", "", _wt(sum(v)), _pct(_share(sum(v), B)))
    return nothing
end

function _report_fluid(io, o)
    _section(io, "Fluid")
    X = map(x -> Float64(primal(x)), o.X_fluid)
    if o.has_fluid
        _line(io, "amount", string("n ", _g(o.n_fluid), " mol/g · V ", _g(o.V_fluid), " cm³/g   [per g of point]"))
    else
        _line(io, "amount", "none" * (all(isfinite, X) && sum(X) > 0 ? " (composition below is the incipient fluid)" : ""))
    end
    (all(isfinite, X) && sum(X) > 0) || return nothing
    sp   = sort([(100X[i], k) for (k, i) in pairs(SP)]; rev = true)
    kept = filter(t -> t[1] >= 1e-6, sp)
    _line(io, "mol%", join((string(k, " ", _g(x)) for (x, k) in kept), " · ") *
                      (length(kept) < length(sp) ? "   (others < 1e-6 mol%)" : ""))
    return nothing
end

function _report_water(io, r, o, melt)
    _section(io, "Water")
    if o === nothing
        _line(io, "ceilings", string("solid ", _g(r.Csat_solid), " wt% of the solid · melt ",
                                     melt ? _g(r.Csat_melt) * " wt% of the melt" : "—", "   (at a_H2O = 1)"))
        return nothing
    end
    if o.aH2O == 0
        _line(io, "a_H2O", "0 (no hydrogen)")
    else
        fH2 = isfinite(primal(o.fH2)) ? _g(o.fH2) * " bar" : o.deep ? "n/a (above fluid_Pmax: pure ideal water)" : "n/a"
        _line(io, "a_H2O", string(_g(o.aH2O), " · fH2 ", fH2))
    end
    _line(io, "solid", string(_g(o.Cw_solid), " wt% of the solid (saturation ", _g(r.Csat_solid), ")"))
    _line(io, "melt", melt ? string("H2O ", _g(o.S_H2O_melt), " + OH ", _g(o.S_OH_melt), " wt% of the melt (saturation ",
                                    _g(r.Csat_melt), ")") : "no melt")
    return nothing
end

# --- Flags that are set, each explained (pinned only when both iron sinks exist: otherwise it is expected)
function _report_notes(io, o, melt, oog)
    notes = String[]
    if o !== nothing
        o.pinned && melt && o.redox_regime == IRON_BUFFERED &&
            push!(notes, "an iron sink is absent: no solid–melt fO2 equality")
        o.pinned && o.redox_regime != IRON_BUFFERED && push!(notes, "an iron sink is at an end: the solid–melt fO2 equality may not hold")
        o.deep       && push!(notes, "above fluid_Pmax: the fluid is ideal pure water")
        o.hfloor     && push!(notes, "hydrogen floor: the solid holds the whole budget at vanishing a_H2O")
        o.escalated  && push!(notes, "coupled (z, ln φ) Newton used in the inner solve")
        o.fallback   && push!(notes, "nested fallback used in the inner solve")
        o.fe_clipped && push!(notes, "disproportionated metal clipped to the iron balance")
    end
    oog && push!(notes, "P or T outside the table grid: solid records taken at its edge")
    isempty(notes) && return nothing
    _section(io, "Notes")
    foreach(n -> println(io, "  ", n), notes)
    return nothing
end

function _report_selected(io, r, s)
    isempty(r.extras) && return nothing
    names = s === nothing ? ntuple(i -> "extra $i", length(r.extras)) : map(e -> string(_name(e)), s.extras)
    _section(io, "Selected (Result.extras, as stored)")
    _line(io, "", join((string(n, " ", _g(x)) for (n, x) in zip(names, r.extras)), " · "))
    return nothing
end
