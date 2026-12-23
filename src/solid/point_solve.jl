# Record sources and the point solve shared by both: curves → solve_balances, with the water curve
# rebuilt at the solid's Fe³⁺/ΣFe of the solution.
# ======================================================================================================
# ======================================================================================================

# --- Parental type of a source
abstract type RecordSource end

"""
    LiveSource(cs = CurveSettings())

Thermodynamic data for the solid is evaluated live through a MAGEMin call.
"""
struct LiveSource <: RecordSource
    cs::CurveSettings
end
LiveSource() = LiveSource(CurveSettings())

"""
    TableSource(ts::TableSet)
    TableSource(tag; dir = GEN_DIR, exotic = (), edges = true, span_tol = 0.002)
    TableSource(res, scenario; dir = GEN_DIR, exotic = (), edges = true, span_tol = 0.002)

Uses a tabulated thermodynamic database for the solid. Such data can be generated through `generate_tables` and `generate_set`.
"""
struct TableSource <: RecordSource
    ts::TableSet
end
# --- Constructors
TableSource(tag::Union{Symbol,AbstractString}; dir = GEN_DIR, exotic = (), edges::Bool = true, span_tol = SPAN_TOL) =
    TableSource(load_tables(tag; dir, exotic, edges, span_tol))
TableSource(res::Union{Symbol,AbstractString}, scenario::Union{Symbol,AbstractString}; dir = GEN_DIR, exotic = (),
            edges::Bool = true, span_tol = SPAN_TOL) = TableSource(load_tables(set_tag(res, scenario); dir, exotic, edges, span_tol))

settings(src::LiveSource)  = src.cs
settings(src::TableSource) = src.ts.spec.cs

# --- Table source printing (short / full)
function Base.show(io::IO, src::TableSource)
    K = length(src.ts.exotic)
    print(io, "TableSource(\"", _set_name(src.ts), "\": line", K == 0 ? "" : " + $(join(src.ts.spec.exotic, ", "))", ")")
end

function Base.show(io::IO, ::MIME"text/plain", src::TableSource)
    ts = src.ts; sp = ts.spec; cs = sp.cs
    ox(c) = join(("$(keys(OX)[k]) $(round(100c[k]; digits = 2))" for k in 1:N_OXIDES), "  ")
    H, B = line_endmembers(cs)
    db = cs.um_db === :auto ? "ume below x = $(cs.pmbe), mbe above" : string(cs.um_db)
    println(io, "TableSource \"", _set_name(ts), "\" (", cs.scenario, ")")
    println(io, "  line (x)    em0, x = 0:  ", ox(H ./ sum(H)))
    println(io, "              em1, x = 1:  ", ox(B ./ sum(B)))
    println(io, "              upper-mantle database: ", db)
    w = maximum(length, sp.exotic; init = 0)
    for (j, n) in enumerate(sp.exotic)
        c  = _slice_comp(ts.exotic[j])
        pr = findfirst(v -> isapprox(c, SVector(v.comp) ./ sum(v.comp); atol = 1e-9), EXOTIC_PRESETS)
        println(io, j == 1 ? "  slices (y)  " : "              ", rpad(n, w), "  ", ts.exotic[j].spec.cs.um_db, "  ", ox(c),
                pr === nothing ? "" : "  (preset :$pr)")
        ed = ts.edges[j]
        on = isempty(ed.t) ? (isempty(_read_edges(ts.dir, n).t) ? "none" : "none loaded (edges = false)") :
             "y = " * join(("$(_lvl(ed.t[i])) ($(ts.nodes[ed.a[i]].spec.cs.um_db)/$(ts.nodes[ed.b[i]].spec.cs.um_db))"
                            for i in eachindex(ed.t)), ", ") * ", $(join(unique(ed.from), ", "))  [em0/em1-edge databases]" 
        println(io, "              ", " "^w, "  edges ", on)
    end
    hdr = joinpath(ts.dir, "set.toml")
    off = isfile(hdr) ? setdiff(_read_header(ts.dir)[1].exotic, sp.exotic) : String[]
    isempty(off) || println(io, "  not loaded  ", join(off, ", "))
    K = length(ts.exotic)
    println(io, "  dimensions  x", K == 0 ? "" : " + $K ($(join(sp.exotic, ", ")))", "  ·  span_tol ", ts.span_tol)
    println(io, "  axes        ", length(sp.sectors), " P-T sectors of $(sp.nP)×$(sp.nT), $(length(sp.X)) X, $(length(sp.R)) R, ",
            "$(length(sp.Rw)) Rw, $(length(sp.la)) a, $(length(sp.Ru)) Ru")
    print(io, "  memory      ", _human(_mapped_bytes(ts)), " mapped")
end

# --- Printing helpers
_set_name(ts::TableSet) = isempty(ts.dir) ? "in memory" : basename(ts.dir)
_mapped_bytes(ts::TableSet) = sum(sizeof, (ts.f, ts.metal, ts.qfm, ts.deep, ts.um, ts.emog)) +
                              sum(_mapped_bytes, ts.nodes; init = 0)

# --- Composition at basalt fraction x on a source's line
table_solid(x, src::RecordSource) = table_solid(x, settings(src))

"""
    table_solid(x, y, src::TableSource) -> Composition

Composition at coordinates (`x`, `y`) of a table set with exotic slices: `(1 − Σy)·line(x) + Σ y_k·slice_k`, the slices'
fractions `y` by name (`(crust = 0.3,)`) or in the set's order (a tuple or vector, `exotic_names(src)`), each ≥ 0 with
`Σy ≤ 1`. `solid_position` recovers them (to rounding); a melt takes the same form.
"""
function table_solid(x, y, src::TableSource)
    ts = src.ts
    ye = _exotic_tuple(y, ts)
    (all(>=(0), ye) && sum(ye) <= 1 + 1e-12) || throw(ArgumentError("exotic fractions must be ≥ 0 with a sum ≤ 1, got $y"))
    _noexo(ye) && return table_solid(x, ts.spec.cs)
    wl = max(1 - sum(ye), 0.0)
    v  = wl * table_solid(x, ts.spec.cs).w
    for j in eachindex(ts.exotic)
        v = v + ye[j] * _slice_comp(ts.exotic[j])
    end
    return Composition(v)
end

# --- Exotic fractions as the set's MAX_EXOTIC tuple (Float64, or the fractions' dual type): by name, or positional
#     in the set's order
function _exotic_tuple(y::NamedTuple, ts::TableSet)
    names = ts.spec.exotic
    for k in keys(y)
        string(k) in names || throw(ArgumentError("no exotic slice :$k in the set (slices: $(join(names, ", ")))"))
    end
    F = promote_type(Float64, map(typeof, values(y))...)
    return ntuple(j -> j <= length(names) ? convert(F, get(y, Symbol(names[j]), 0.0)) : zero(F), Val(MAX_EXOTIC))
end
function _exotic_tuple(y::Union{Tuple,AbstractVector}, ts::TableSet)
    K = length(ts.exotic)
    length(y) <= MAX_EXOTIC && all(j -> iszero(y[j]), K+1:length(y)) ||
        throw(ArgumentError("exotic fractions beyond the set's $K slices must be 0"))
    F = promote_type(Float64, (typeof(y[j]) for j in eachindex(y))...)
    return ntuple(j -> j <= length(y) ? convert(F, y[j]) : zero(F), Val(MAX_EXOTIC))
end

"""
    exotic_names(src::TableSource) -> Vector{String}

The set's exotic slices in order (the positions of exotic fractions in `table_solid`, `solid_position` and the C/Fortran
layout).
"""
exotic_names(src::TableSource) = copy(src.ts.spec.exotic)

record(p::Point{F}, src::LiveSource) where {F} = (_live_check(F); solid_record(p, src.cs))
record(p::Point, src::TableSource) = solid_record(p, src.ts)

refresh(rec::SolidRecord, p::Point, R, src::LiveSource)  = (_live_check(typeof(R)); um_refresh(rec, p, R, src.cs))
refresh(rec::SolidRecord, p::Point, R, src::TableSource) = um_refresh(rec, p, R, src.ts)

# --- MAGEMin runs at plain numbers: live records have no derivatives (a dual point, or a dual Fe³⁺/ΣFe from a dual
#     budget or imposed value)
_live_check(::Type{<:AbstractFloat}) = nothing
_live_check(::Type{T}) where {T} = throw(ArgumentError("LiveSource: MAGEMin records are not differentiable ($T " *
    "inputs). Differentiate with a TableSource (records interpolated from a table set)"))

# --- Number type of a solve's records and curves (at least Float64): of the point and the imposed values
_solve_type(::Point{F}, ::Fix{G}) where {F,G} = _rec_type(promote_type(F, G))

"""
    solve_point(p::Point, src::RecordSource, s = Settings(); fix = Fix())

One point on the CPU (many points, on CPU threads or a GPU: `solve_points!`). Solid curves from `src`, then
`solve_balances`. With `R_consistent`, the water curve is rebuilt at the solid's Fe³⁺/ΣFe of the solution and the point
re-solved until it settles. Returns the `solve_balances` output (`result`, the state `eq`, `point`) plus `curves`,
`record`, the final `R`, `out_of_grid` and the inputs `settings` and `fix` (so `report(sol)` and `outputs(sol)` need
nothing else).

`fix` imposes intensive variables (`Fix`: fO2, a_C, fH2, fluid amount); each opens its budget, which becomes an
output. Where O is opened (fO2 imposed, or fO2 from fluid saturation) `point` carries the implied `Oex`.

`ws = Emblem.workspace(src)` kept by the caller (one per task) saves the buffers of each call (table sources). The
`curves` and `record` of a solution then live in it until the next point solved with it: take `outputs(sol)` or
`report(sol)` before that.
"""
function solve_point(p::Point, src::RecordSource, s::Settings = Settings(); fix::Fix = Fix(), ws = workspace(src))
    check_extras(s, CPUDevice())
    return _solve_point(ws, p, src, s, CPUDevice(); fix)
end

"""
    solve_point(p::Point, src::RecordSource, s, prev; fix = Fix())

As `solve_point(p, src, s)`, seeded with `prev`, the `solve_point` result of the same cell at the previous
step: the water curve is built at its Fe³⁺/ΣFe and the solve starts from its state. A `prev` that did not
converge is ignored (cold solve). `ws`: as above (`prev` may come from the same workspace).
"""
function solve_point(p::Point, src::RecordSource, s::Settings, prev; fix::Fix = Fix(), ws = workspace(src))
    check_extras(s, CPUDevice())
    return _solve_point(ws, p, src, s, CPUDevice(), prev; fix)
end

"""
    solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2; fix = Fix())

State of the point `p` at an imposed log10 fO2 (buffered or sensor-measured experiments, buffered rocks); `p.Oex` is
not used. Same as `solve_point(p, src, s; fix = Fix(fO2 = logfO2, ...))`; `fix` adds other imposed variables (not fO2).

Returns the `solve_point` output plus `Oex`, the excess oxygen this fO2 implies: the budget at which `solve_point` finds
this state (`NaN` where there is none). `point` carries that `Oex`, so `outputs(sol)` and `report(sol)` give the O
shares of it.
"""
function solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2::Real; fix::Fix = Fix())
    sol = solve_point(p, src, s; fix = _with_fO2(fix, logfO2))
    Oex = sol.point.Oex
    return merge(sol, (Oex = sol.result.status == CONVERGED ? Oex : oftype(Oex, NaN),))
end

# --- The point solve, records and curves built in ws (a Workspace, or nothing: allocating path); cold, and from prev
_solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device; fix::Fix = Fix()) =
    _solve_from(ws, p, src, s, dev, fix, settings(src).Rsol, nothing)
_solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device, prev; fix::Fix = Fix()) =
    prev.result.status == CONVERGED ? _solve_from(ws, p, src, s, dev, fix, prev.R, prev) : _solve_point(ws, p, src, s, dev; fix)

# --- With the water curve first at Fe³⁺/ΣFe R
function _solve_from(ws, p::Point, src::RecordSource, s::Settings, dev::Device, fix::Fix, R, prev)
    t0 = time_ns()
    ws = _ws_for(ws, src, promote_type(_solve_type(p, fix), typeof(R)))
    p, low = _T_floor(p, src)
    pc = point_constants(p.P * GPA_TO_BAR, p.T)
    rec, fe, wc = _curves(ws, p, src, R)
    tm = point_terms(p, pc, s, fe, wc, fix)
    o  = _R_passes(ws, p, src, s, dev, pc, rec, fe, R, wc, tm, solve_balances(p, pc, s, tm, dev, prev), low)
    return _timed(_with_slopes(ws, o, src, s, dev), s, t0)
end

# --- Record and curves of a point, the water curve at Fe³⁺/ΣFe R (cold: Rsol; seeded: the previous step's)
function _curves(ws, p::Point, src::RecordSource, R)
    cs  = settings(src)
    rec = _record(ws, p, src)
    R == cs.Rsol || (rec = _refresh(ws, rec, p, R, src))
    fe  = _fe_curve(ws, rec.scan)
    wc  = _water_curve(ws, nothing, rec, R, cs)
    return rec, fe, wc
end

# --- Allocating path, the default (no workspace: live and custom sources); table-mode workspace methods in source_tables_workspace.jl
_record(_, p::Point, src::RecordSource)                    = record(p, src)
_refresh(_, rec::SolidRecord, p::Point, R, src::RecordSource) = refresh(rec, p, R, src)
_fe_curve(_, scan::FeScan)                                 = fe_curve(scan)
_water_curve(_, _, rec::SolidRecord, R, cs::CurveSettings)  = water_curve(rec, R, cs)
_water_pt(_, P, T, _)                                      = water_pt(P, T)        # all laws

# --- R-consistency passes after the first solve
function _R_passes(ws, p::Point, src::RecordSource, s::Settings, dev::Device, pc, rec, fe, R, wc, tm, o, low::Bool)
    cs = settings(src)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        st = _R_step(ws, p, src, cs, rec, R, wc, tm, o)
        st.go || break
        R, rec, wc, tm = st.R, st.rec, st.wc, st.tm
        o = solve_balances(p, pc, s, tm, dev, o)
    end
    oog = _out_of_grid(src, rec) | low
    r   = _set_extra(_csat_at_root(ws, p, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return merge(o, (result = r, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog, settings = s,
                     fix = tm.fix))
end

# --- (P, T) outside the table grid (records at its edge); live and custom sources compute at the point itself
_out_of_grid(::RecordSource, rec::SolidRecord) = false
_out_of_grid(src::TableSource, rec::SolidRecord) = out_of_grid(src.ts.spec, rec)

# --- Table sources: a point below the lowest grid T of its P sector is solved at that edge (records, constants and
#     fluid at one T; flagged out_of_grid). Live and custom sources solve at the point itself
_T_floor(p::Point, ::RecordSource) = (p, false)
@inline function _T_floor(p::Point{F}, src::TableSource) where {F<:Real}
    sp = src.ts.spec
    Tl = convert(F, sp.sectors[_sector(sp, p.P)][3])
    p.T >= Tl && return (p, false)
    return (Point{F}(Val(:unchecked), p.P, Tl, p.phi, p.Oex, p.C, p.H, p.solid, p.melt, p.Tdry), true)
end

# --- Wall time of the solve since t0 [µs] into sol: field solve_us, and the extra when selected (CPU paths only)
@inline function _timed(sol, s::Settings, t0::UInt64)
    us = (time_ns() - t0) / 1e3
    return merge(sol, (result = _set_extra(sol.result, s.extras, Extra{:solve_us}(), us), solve_us = us))
end

# Slopes of the melting-temperature depression (Settings.slopes; outputs ddT_dphi, ddT_dT)
# ======================================================================================================
# Two more solves of the point, seeded with its solution: the melt fraction raised by SLOPE_DPHI of itself (at least
# SLOPE_PHI0), the temperature by SLOPE_DT, at the same budgets and Tdry. Without melt the slope is the first melt's: from
# SLOPE_PHI0 on, a third solve (the step from no melt to a first trace of it is a change of state, not a slope).
const SLOPE_DPHI = 1e-3
const SLOPE_PHI0 = 1e-7
const SLOPE_DT   = 0.5              # K

@inline _wants_slopes(s::Settings) = s.slopes && any(e -> e isa Extra{:ddT_dphi} || e isa Extra{:ddT_dT}, s.extras)

# --- s carrying dT alone (the seeded solves' only output)
_dT_settings(s::Settings{F}) where {F} =
    Settings{F,Tuple{Extra{:dT}}}(ntuple(k -> fieldname(typeof(s), k) === :extras ? (Extra{:dT}(),) : getfield(s, k),
                                         Val(fieldcount(typeof(s))))...)

# --- dT of a solved point, and whether it is a melt-free point whose liquid holds silicate: less melt than that is this liquid with
#     too little silicate, so there is no slope from no melt on, and S_eq is the melt fraction to start from
function _dT_of(sol)
    c = _context(sol.point, sol, sol.settings)
    return _out(Extra{:dT}(), c), no_melt(c.p) && _silicate(c) > 0
end

function _with_slopes(ws, sol, src::RecordSource, s::Settings, dev::Device)
    (_wants_slopes(s) && _full(dev) && sol.result.status == CONVERGED) || return sol
    p  = sol.point
    F  = typeof(p.P)
    (F <: AbstractFloat && !fO2_fixed(sol.fix)) || return sol
    s1 = _dT_settings(s)
    pc = point_constants(p.P * GPA_TO_BAR, p.T)
    d0, wet = _dT_of(sol)
    at(T, phi) = Point{F}(Val(:unchecked), p.P, T, phi, p.Oex, p.C, p.H, p.solid, p.melt, tdry(p))     # Tdry held
    slope(o, d, h) = o.result.status == CONVERGED ? (o.result.extras[1] - d) / h : convert(F, NaN)
    # In the spare workspace: the point's record and curves (the ones sol holds) stay as they are
    w  = _spare(ws, src)
    # Another melt fraction on the point's own constants, and on the record and curves of o: the seeded solve from its terms on
    function melted(phi, o)
        q  = at(p.T, phi)
        tm = point_terms(q, pc, s1, o.curves.fe, o.curves.water, sol.fix)
        return _R_passes(w, q, src, s1, dev, pc, o.record, o.curves.fe, o.R, o.curves.water, tm,
                         solve_balances(q, pc, s1, tm, dev, o), false)
    end
    dF = convert(F, NaN)
    if !wet
        dry = no_melt(p)
        F0  = dry ? convert(F, SLOPE_PHI0) : p.phi
        h   = max(convert(F, SLOPE_DPHI) * F0, convert(F, SLOPE_PHI0))
        h   = F0 + h <= 1 ? h : -h
        if dry
            o0 = melted(F0, sol)
            o0.result.status == CONVERGED && (dF = slope(melted(F0 + h, o0), o0.result.extras[1], h))
        else
            dF = slope(melted(F0 + h, sol), d0, h)
        end
    end
    hT = convert(F, SLOPE_DT)
    dT = slope(_solve_point(w, at(p.T + hT, p.phi), src, s1, dev, sol; fix = sol.fix), d0, hT)
    r  = _set_extra(sol.result, s.extras, Extra{:ddT_dphi}(), dF)
    return merge(sol, (result = _set_extra(r, s.extras, Extra{:ddT_dT}(), dT),))
end

# --- Result with the solid water solubility (a_H2O = 1) at the solid's Fe³⁺/ΣFe of the solution, not at the R the
#     water curve was built at (the curve's capacity barely moves the state, the ceiling can move a lot)
function _csat_at_root(ws, p::Point, src::RecordSource, cs, rec, tm, r::Result)
    r.status == CONVERGED || return r
    Rs = solid_R(rec.scan, tm.iron_solid, r.O_solid)
    um = _um_top(ws, rec, p, Rs, src)
    return _with_csat(r, top_capacity(rec, um, Rs, cs, _water_pt(ws, rec.P, rec.T, laws_needed(rec, cs, um))))
end

# --- Buffered record at a_H2O = 1 and Fe³⁺/ΣFe R (any record from rec where none is used: the deep-only range)
function _um_top(ws, rec::SolidRecord, p::Point, R, src::RecordSource)
    isempty(rec.um) && return rec.deep[1]
    return _refresh(ws, rec, p, R, src).um[end]
end

"""
    water_capacity(P, T, x_solid, x_melt, R, src::TableSource[, ws]; a = 1, y_solid = (), y_melt = ()) -> (solid, melt)

Water capacities at water activity `a` ∈ (0, 1] (default 1) without a solve, in wt% H2O: of the solid at basalt
fraction `x_solid` of the set's line and Fe³⁺/ΣFe `R` ∈ [-2, 1], and the solubility (H2O + OH) of the melt at basalt
fraction `x_melt`, at `P` [GPa] and `T` [K]. The same assembly as a solve's `Csat_solid` (at its Fe³⁺/ΣFe) and
`Csat_melt`; at a < 1 the solid's value is read on the water curve a solve builds at `R` (power law between the set's
activity nodes, last slope continued below the lowest). Below the set's lowest T of the P sector the point is taken at
it, as in a solve. Outside the grid the edge values are taken (not flagged).
`ws = Emblem.workspace(src)` reused across calls (one per task) avoids the per-call buffers: no allocation at a = 1.
In a set with exotic slices, `y_solid` and `y_melt` give the solid's and melt's fractions in them (by name or in the
set's order, as `table_solid(x, y, src)`); empty: none. Differentiable (ForwardDiff) in every argument.
"""
function water_capacity(P::Real, T::Real, x_solid::Real, x_melt::Real, R::Real, src::TableSource,
                        ws = workspace(src, float_type(P, T, x_solid, x_melt)); a::Real = 1, y_solid = (), y_melt = ())
    (0 <= x_solid <= 1 && 0 <= x_melt <= 1) || throw(ArgumentError("basalt fractions must lie in [0, 1]"))
    (isfinite(R) && -2 <= R <= 1) || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $R"))
    0 < a <= 1 || throw(ArgumentError("water activity a must lie in (0, 1], got $a"))
    cs = settings(src)
    sol = isempty(y_solid) ? table_solid(x_solid, cs) : table_solid(x_solid, y_solid, src)
    mel = isempty(y_melt) ? table_solid(x_melt, cs) : table_solid(x_melt, y_melt, src)
    p  = Point(P = P, T = T, phi = 0, Oex = 0, C = 0, H = 0, solid = sol, melt = mel)
    return _water_capacity(ws, p, R, src, log(one(float_type(P, T, x_solid, x_melt)) * a))   # plain a: points' precision
end

# --- Same for the point p (its solid and melt compositions) in the workspace ws, at ln a_H2O = la. At a plain a = 1:
#     the lean top read (records' top node); otherwise (a < 1, or a dual a) the full water curve at R
function _water_capacity(ws, p::Point{F}, R, src::TableSource, la = zero(F)) where {F}
    ws   = _ws_for(ws, src, _rec_type(F))                               # (a dual R needs no dual workspace)
    q, _ = _T_floor(p, src)
    melt = _melt_capacity(q, la)
    la isa AbstractFloat && iszero(la) && return (solid = _top_capacity(ws, q, R, src.ts), melt = melt)
    cs   = settings(src)
    rec  = _record(ws, q, src)
    R == cs.Rsol || (rec = _refresh(ws, rec, q, R, src))
    wc   = _water_curve(ws, nothing, rec, R, cs)
    return (solid = first(capacity(SolidWaterTerm(wc, one(F)), la)), melt = melt)
end

# --- Water of the melt of p [wt% H2O] without other volatiles at ln a_H2O = la; at most what it holds beside a watery liquid (where the
#     two are one, 100 at a = 1)
function _melt_capacity(p::Point, la)
    on  = LiqVec{Bool}(ntuple(i -> i == LQ.H2O || i == LQ.O, Val(N_LIQ)))
    w   = LiquidLaw(p.P, p.T, p.melt, lnK_formation(p.P * GPA_TO_BAR, p.T), on)
    Og  = silicate_oxygens(oxide_moles(p.melt))
    tie = water_tie(w)
    la >= tie.la - convert(typeof(tie.la), TIE_MARGIN) && return water_wt(tie.n, Og)
    z   = shares(w, first(melt_beside(w, zero(la), la, zero(la))))[1]
    return water_wt(z[LQ.H2O] / z[LQ.O], Og)
end

# --- Names a caller may give a NAM slot (case-insensitive): the slot names, then the MAGEMin phase names that map to one
#     slot (q, qtz -> coe; pl4tr -> pl; g -> grt; ...). cpx-type phases (aug, dio, omph, cpx) split over di, jd and cpxAl
#     by composition in the records: give those slots instead
const NAM_NAMES = let v = Pair{Symbol,Int}[s => NAM_SLOT[s] for s in NAM_SLOTS]
    for (ph, law) in pairs(NAM_PHASE)
        haskey(NAM_SLOT, law) && all(p -> lowercase(string(p.first)) != lowercase(string(ph)), v) &&
            push!(v, ph => NAM_SLOT[law])
    end
    Tuple(v)
end

"""
    nam_slot(name) -> Int

Slot of the NAM `name` (`Symbol` or string, case-insensitive) in `NAM_SLOTS`: a slot name or a MAGEMin phase name of
one slot (see `NAM_NAMES`); 0 if unknown.
"""
function nam_slot(name::Union{Symbol,AbstractString})
    s = lowercase(string(name))
    for (k, j) in NAM_NAMES
        lowercase(string(k)) == s && return j
    end
    return 0
end

@inline nam_mask(W) = reduce(|, ntuple(k -> W[k] != 0 ? nam_bit(k) : zero(UInt32), Val(N_NAM)))

# --- Weights a NAMModes takes: finite, ≥ 0, mass fractions summing to ≤ 1 (the rest: dry phases)
@inline nam_weights_ok(W) = all(w -> isfinite(w) & (w >= 0), W) &&
                            sum(W) - W[NAM_SLOT.opxAl] - W[NAM_SLOT.cpxAl] <= 1 + 1e-9

"""
    NAMModes(; name = fraction, ...)
    NAMModes(W::AbstractVector)

Nominally anhydrous minerals of a rock of fixed mineralogy: mass fractions [g g⁻¹] per law slot of `NAM_SLOTS`, by name
(`nam_slot`: e.g. `NAMModes(pl = 0.9, opx = 0.05, di = 0.05)`, repeated slots add up) or as the full slot vector. The
fractions sum to ≤ 1; the rest counts as dry phases. The Al-term slots are not mass fractions (`opxAl`: mass × Al
saturation, `cpxAl`: mass × IV-Al p.f.u., as the records build them) and stay 0 unless given: plain `opx`/`di` take the
Al-free laws. For `water_capacity(P, T, m)`.
"""
struct NAMModes
    W::SVector{N_NAM,Float64}
    mask::UInt32                                  # slots with weight (what nam_laws evaluates)
    function NAMModes(W::SVector{N_NAM,Float64})
        nam_weights_ok(W) || throw(ArgumentError("NAM fractions must be finite and ≥ 0, mass fractions summing to ≤ 1"))
        return new(W, nam_mask(W))
    end
end
function NAMModes(W::AbstractVector{<:Real})
    length(W) == N_NAM || throw(ArgumentError("NAMModes takes $N_NAM slot weights (NAM_SLOTS), got $(length(W))"))
    return NAMModes(SVector{N_NAM,Float64}(W))
end
function NAMModes(; kw...)
    W = zeros(MVector{N_NAM,Float64})
    for (k, v) in kw
        j = nam_slot(k)
        j == 0 && throw(ArgumentError("unknown NAM :$k; slots: $(join(NAM_SLOTS, ", "))"))
        W[j] += v
    end
    return NAMModes(SVector(W))
end
Base.broadcastable(m::NAMModes) = Ref(m)
Base.show(io::IO, m::NAMModes) =
    print(io, "NAMModes(", join(("$(NAM_SLOTS[k]) = $(m.W[k])" for k in 1:N_NAM if m.W[k] != 0), ", "), ")")

"""
    water_capacity(P, T, m::NAMModes) -> wt%

Water capacity at a_H2O = 1 of a rock of fixed NAM mineralogy `m` at `P` [GPa] and `T` [K]: Σ fraction × law, with the
laws of the solves (each clamped to its calibration box; bridgmanite and post-perovskite at their Al-free laws). No
tables, MAGEMin or Fe³⁺/ΣFe; hydrous phases, the DHMS and the melt are not part of it. Allocation-free, AD-compatible.
"""
function water_capacity(P::Real, T::Real, m::NAMModes)
    (isfinite(P) && isfinite(T) && P >= 0 && T > 0) ||
        throw(ArgumentError("P [GPa] must be ≥ 0 and T [K] > 0, both finite; got P = $P, T = $T"))
    return nam_capacity(P, T, m.W, m.mask)
end

# --- Σ W·law at a = 1 for the slot weights W and their mask (unchecked)
@inline function nam_capacity(P, T, W, mask::UInt32)
    L = nam_laws(P, T, mask)
    return sum(W .* nam_lslot(L)) + (W[NAM_SLOT.pv] + W[NAM_SLOT.ppv] * L.rNo) * L.pv
end

const _CSAT = Base.fieldindex(Result, :Csat_solid)
@inline _with_csat(r::Result{F,E}, C) where {F,E} =
    Result{F,E}(ntuple(i -> i == _CSAT ? convert(F, C) : getfield(r, i), Val(fieldcount(Result{F,E})))...)

# --- One R-consistency decision after a solve `o` (shared by the CPU passes and the GPU host stage):
#     go = re-solve with the record, water curve and terms rebuilt at the solid's Fe³⁺/ΣFe of the solution
function _R_step(ws, p::Point, src::RecordSource, cs, rec, R, wc, tm, o)
    stay = (go = false, R = R, rec = rec, wc = wc, tm = tm)
    o.result.status == CONVERGED || return stay
    Rn = solid_R(rec.scan, tm.iron_solid, o.result.O_solid)
    abs(Rn - R) <= cs.R_tol && return stay
    recn = _refresh(ws, rec, p, Rn, src)
    wcn  = _water_curve(ws, wc, recn, Rn, cs)
    tmn  = merge(tm, (water_solid = SolidWaterTerm(p, wcn),))          # the only term on the water curve
    # Solid water at the solution barely changes: keep this pass (at an imposed fO2 one more is exact)
    fO2_fixed(tm.fix) || _water_change(tm, tmn, o.eq.la) > cs.R_skip || return stay
    return (go = true, R = Rn, rec = recn, wc = wcn, tm = tmn)
end

# --- Relative change of the solid's water capacity at ln a_H2O = la between two sets of terms (no hydrogen: none)
@inline _water_change(tm, tmn, la) =
    isfinite(la) ? abs(first(capacity(tmn.water_solid, la)) / first(capacity(tm.water_solid, la)) - 1) : zero(la)
