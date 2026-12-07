# Record sources and the point solve shared by both: curves → solve_fO2, with the water curve 
# rebuilt at the solid's Fe³⁺/ΣFe at the root.
# ======================================================================================================
# ======================================================================================================

abstract type RecordSource end

"""
    LiveSource(cs = CurveSettings())

Records from live MAGEMin calls at the point (loads MAGEMin_C on first use).
"""
struct LiveSource <: RecordSource
    cs::CurveSettings               # curve settings (also used at assembly)
end
LiveSource() = LiveSource(CurveSettings())

"""
    TableSource(ts::TableSet)
    TableSource(tag; dir = GEN_DIR, exotic = :all, edges = true, span_tol = 0.002)
    TableSource(res, scenario; dir = GEN_DIR, exotic = :all, edges = true, span_tol = 0.002)

Records interpolated from a loaded table set; assembly uses the settings the set was generated with (its
harzburgite-basalt line included: compositions are placed on it by basalt fraction). A set is named by its folder
`tag`, or by resolution and scenario: `TableSource(:default)` is Earth's, `TableSource(:default, :moon)` loads
`moon_default` (see `generate_tables`).

Compositional dimensions: the line (basalt fraction x) and the exotic slices loaded, `exotic = :all` (default), `()`
(the line only: no slice is read) or names (`[:crust]`, in the set's order); a slice not loaded takes no memory and
is no dimension (fractions in it are refused). A slice's edge slices (`add_edges`) are read with it unless
`edges = false` (the line-to-slice mixing is then linear). A table set takes mixtures of its end-members only: a composition
further than `span_tol` (mass-fraction norm) from the line and loaded slices throws (in `solve_points`: that point
is unsolved); give (x, y) through `table_solid`, add the slice (`add_slices`), or use `LiveSource` for arbitrary
oxides. `show(src)` prints the line, the slices and the active dimensions.

Domain: the set's P-T sectors (default 1e-4–7 GPa at 500–2000 K, 7–25 and 25–135 GPa at 700–4000 K; the buffered
records up to 10 GPa at 500–2000 K). Outside it the records are taken at the grid's edge and the point is still
solved; `outputs(p, sol).out_of_grid` (or the extra `:out_of_grid`) flags it. Such points fail more often.
"""
struct TableSource <: RecordSource
    ts::TableSet                    # loaded table set
end
TableSource(tag::Union{Symbol,AbstractString}; dir = GEN_DIR, exotic = :all, edges::Bool = true, span_tol = SPAN_TOL) =
    TableSource(load_tables(tag; dir, exotic, edges, span_tol))
TableSource(res::Union{Symbol,AbstractString}, scenario::Union{Symbol,AbstractString}; dir = GEN_DIR, exotic = :all,
            edges::Bool = true, span_tol = SPAN_TOL) = TableSource(load_tables(set_tag(res, scenario); dir, exotic, edges, span_tol))

settings(src::LiveSource)  = src.cs
settings(src::TableSource) = src.ts.spec.cs

# --- Shown: the line, the loaded slices, the set's other slices, the active dimensions, axes and mapped memory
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

_set_name(ts::TableSet) = isempty(ts.dir) ? "in memory" : basename(ts.dir)
_mapped_bytes(ts::TableSet) = sum(sizeof, (ts.f, ts.metal, ts.qfm, ts.deep, ts.um, ts.emog)) +
                              sum(_mapped_bytes, ts.nodes; init = 0)

# --- Composition at basalt fraction x on a source's line (a non-Earth table set: its own end-members)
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
    _noexo(ye) && return table_solid(x, ts.spec.cs)                  # no exotic material: the line's own, bitwise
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

# --- Number type of a solve's records and curves (at least Float64): of the point, the imposed values and a seed
_solve_type(::Point{F}, ::Fix{G}) where {F,G} = _rec_type(promote_type(F, G))
_solve_type(p::Point, fix::Fix, prev) = promote_type(_solve_type(p, fix), typeof(prev.R))

"""
    solve_point(p::Point, src::RecordSource, s = Settings(), dev = CPUDevice(); fix = Fix())

Solid curves from `src`, then `solve_fO2`. With `R_consistent`, the water curve is rebuilt at the solid's
Fe³⁺/ΣFe at the root and the point re-solved until it settles. Returns the `solve_fO2` output plus `curves`,
`record`, the final `R`, `out_of_grid` and the inputs `point`, `settings` and `fix` (so `report(sol)` and
`outputs(sol)` need nothing else).

`fix` imposes intensive variables (`Fix`: fO2, a_C, fH2, fluid amount); each opens its budget, which becomes an
output. Where O is opened (fO2 imposed, or fO2 from fluid saturation) `point` carries the implied `Oex`.
"""
function solve_point(p::Point, src::RecordSource, s::Settings = Settings(), dev::Device = CPUDevice(); fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev; fix)
end

"""
    solve_point(p::Point, src::RecordSource, s, dev, prev; fix = Fix())

As `solve_point(p, src, s, dev)`, seeded with `prev`, the `solve_point` result of the same cell at the previous
step: the water curve is built at its Fe³⁺/ΣFe and the solve starts at its root and inner state. A `prev`
that did not converge is ignored (cold solve).
"""
function solve_point(p::Point, src::RecordSource, s::Settings, dev::Device, prev; fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_point(workspace(src), p, src, s, dev, prev; fix)
end

"""
    solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2[, dev = CPUDevice()]; fix = Fix())

State of the point `p` at an imposed log10 fO2 (buffered or sensor-measured experiments, buffered rocks): solid
curves from `src`, the water curve at the solid's Fe³⁺/ΣFe at that fO2, the inner C–H–fluid closure there and the
O / C / H partition. No outer root: `p.Oex` is not used. Same as `solve_point(p, src, s, dev; fix = Fix(fO2 =
logfO2, ...))`; `fix` adds other imposed variables (not fO2).

Returns the `solve_point` output (`result.iters = 0`; status `CONVERGED` when C and H close at `logfO2`) plus `Oex`,
the excess oxygen this fO2 implies: the budget at which `solve_point` finds this state. `point` carries that `Oex`,
so `outputs(sol)` and `report(sol)` give the O shares of it.
"""
function solve_at_fO2(p::Point, src::RecordSource, s::Settings, logfO2::Real, dev::Device = CPUDevice(); fix::Fix = Fix())
    check_extras(s, dev)
    return _solve_at_fO2(workspace(src), p, src, s, _with_fO2(fix, logfO2), dev)
end

_solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, logfO2::Real, dev::Device) =
    _solve_at_fO2(ws, p, src, s, _with_fO2(Fix(), logfO2), dev)

_solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device) =
    _fO2_point(ws, p, src, s, fix, dev, settings(src).Rsol, nothing)

# --- Seeded: curves at the previous solve's Fe³⁺/ΣFe (no refresh when the solid's R at f is within R_tol of it),
#     inner solve started from its state; cold when the previous solve did not converge
function _solve_at_fO2(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device, prev)
    prev.result.status == CONVERGED || return _solve_at_fO2(ws, p, src, s, fix, dev)
    return _fO2_point(ws, p, src, s, fix, dev, prev.R, prev.inner)
end

function _fO2_point(ws, p::Point, src::RecordSource, s::Settings, fix::Fix, dev::Device, R0, warm)
    t0  = time_ns()
    ws  = _ws_for(ws, src, promote_type(_solve_type(p, fix), typeof(R0)))
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    f   = convert(float_type(p.P, p.Oex, pc.lnK[1], fix.logfO2), fix.logfO2)
    rec, fe, wc = _curves(ws, p, src, R0)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    # Water curve at the solid's Fe³⁺/ΣFe at f: one step is exact (the iron terms do not depend on the water curve)
    Rn  = solid_R(rec.scan, tm.iron_solid, f)
    go  = cs.R_consistent && abs(Rn - R0) > cs.R_tol
    R   = go ? Rn : oftype(Rn, R0)
    if go
        rec = _refresh(ws, rec, p, R, src)
        wc  = _water_curve(ws, wc, rec, R, cs)
        tm  = merge(tm, (water_solid = SolidWaterTerm(p, pc, s, wc),))
    end
    o   = _at_fO2(p, pc, s, tm, f, dev, warm)
    q, Oex = o.point, o.Oex
    oog = _out_of_grid(src, rec) | low
    res = _set_extra(_csat_at_root(ws, q, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return _timed(merge(o, (result = res, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog,
                            point = q, settings = s, fix = fix, Oex = Oex)), s, t0)
end

# --- State at the imposed log10 fO2 f with the terms tm (one inner solve, no outer root) and the point with the
#     excess oxygen it implies (generic: also the GPU kernel's fixed-fO2 path)
@inline function _at_fO2(p::Point, pc::PointConstants, s::Settings, tm, f, dev::Device, warm = nothing)
    tr  = InnerTrial(p, pc, s, tm, f)
    r   = warm === nothing ? solve_inner(tr, tm, s, dev) : solve_inner(tr, tm, s, _as_inner(tr, warm), dev)
    Oex = oxygen_demand(tr, tm, r)
    q   = with_Oex(p, Oex, dev)
    o   = _root_result(q, pc, s, tm, f, r, r.iters, 0, CONVERGED, dev)
    return merge(o, (point = q, Oex = Oex))
end

# --- The point solve, records and curves built in ws (a Workspace, or nothing: allocating path)
function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device; fix::Fix = Fix())
    fO2_fixed(fix) && return _solve_at_fO2(ws, p, src, s, fix, dev)
    t0  = time_ns()
    ws  = _ws_for(ws, src, _solve_type(p, fix))
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = cs.Rsol
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    o   = solve_fO2(p, pc, s, tm, dev)
    return _timed(_R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o, low), s, t0)
end

function _solve_point(ws, p::Point, src::RecordSource, s::Settings, dev::Device, prev; fix::Fix = Fix())
    fO2_fixed(fix) && return _solve_at_fO2(ws, p, src, s, fix, dev, prev)
    prev.result.status == CONVERGED || return _solve_point(ws, p, src, s, dev; fix)
    t0  = time_ns()
    ws  = _ws_for(ws, src, _solve_type(p, fix, prev))
    p, low = _T_floor(p, src)
    cs  = settings(src)
    pc  = point_constants(p.P * GPA_TO_BAR, p.T)
    R   = prev.R
    rec, fe, wc = _curves(ws, p, src, R)
    tm  = point_terms(p, pc, s, fe, wc, fix)
    o   = solve_fO2(p, pc, s, tm, dev, prev)
    return _timed(_R_passes(ws, p, src, s, dev, cs, pc, rec, fe, R, wc, tm, o, low), s, t0)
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
function _R_passes(ws, p::Point, src::RecordSource, s::Settings, dev::Device, cs, pc, rec, fe, R, wc, tm, o, low::Bool)
    for _ in 2:(cs.R_consistent ? cs.R_maxpass : 1)
        st = _R_step(ws, p, src, s, cs, pc, rec, R, wc, tm, o)
        st.go || break
        R, rec, wc, tm = st.R, st.rec, st.wc, st.tm
        o = solve_fO2(p, pc, s, tm, dev, o)                          # warm: from the previous pass's root
    end
    oog = _out_of_grid(src, rec) | low
    q   = haskey(o, :point) ? o.point : p                     # fO2 from fluid saturation: the implied budget
    r   = _set_extra(_csat_at_root(ws, q, src, cs, rec, tm, o.result), s.extras, Extra{:out_of_grid}(), oog)
    return merge(o, (result = r, curves = (fe = fe, water = wc), record = rec, R = R, out_of_grid = oog, point = q,
                     settings = s, fix = _fix(tm)))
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
    return (Point{F}(Val(:unchecked), p.P, Tl, p.phi, p.Oex, p.C, p.H, p.solid, p.melt), true)
end

# --- Wall time of the solve since t0 [µs] into sol: field solve_us, and the extra when selected (CPU paths only)
@inline function _timed(sol, s::Settings, t0::UInt64)
    us = (time_ns() - t0) / 1e3
    return merge(sol, (result = _set_extra(sol.result, s.extras, Extra{:solve_us}(), us), solve_us = us))
end

# --- Result with the solid water solubility (a_H2O = 1) at the solid's Fe³⁺/ΣFe at the root, not at the R the
#     water curve was built at (the curve's capacity barely moves the root, the ceiling can move a lot)
function _csat_at_root(ws, p::Point, src::RecordSource, cs, rec, tm, r::Result)
    r.status == CONVERGED || return r
    Rs = solid_R(rec.scan, tm.iron_solid, r.logfO2)
    um = _um_top(ws, rec, p, Rs, src)
    return _with_csat(r, top_capacity(rec, um, Rs, cs, _water_pt(ws, rec.P, rec.T, laws_needed(rec, cs, um))))
end

# --- Buffered record at a_H2O = 1 and Fe³⁺/ΣFe R (any record from rec where none is used: the deep-only range)
function _um_top(ws, rec::SolidRecord, p::Point, R, src::RecordSource)
    isempty(rec.um) && return rec.deep[1]
    return _refresh(ws, rec, p, R, src).um[end]
end

"""
    water_capacity(P, T, x_solid, x_melt, R, src::TableSource[, ws]; y_solid = (), y_melt = ()) -> (solid, melt)

Water capacities at a_H2O = 1 without a solve, in wt% H2O: of the solid at basalt fraction `x_solid` of the set's line
and Fe³⁺/ΣFe `R` ∈ [-2, 1], and the solubility (H2O + OH) of the melt at basalt fraction `x_melt`, at `P` [GPa] and `T`
[K]. The same assembly as a solve's `Csat_solid` (at its Fe³⁺/ΣFe) and `Csat_melt`; below the set's lowest T of the
P sector the point is taken at it, as in a solve. Outside the grid the edge values are taken (not flagged).
`ws = Emblem.workspace(src)` reused across calls (one per task) avoids the per-call buffers: no allocation.
In a set with exotic slices, `y_solid` and `y_melt` give the solid's and melt's fractions in them (by name or in the
set's order, as `table_solid(x, y, src)`); empty: none. Differentiable (ForwardDiff) in every argument.
"""
function water_capacity(P::Real, T::Real, x_solid::Real, x_melt::Real, R::Real, src::TableSource,
                        ws = workspace(src, float_type(P, T, x_solid, x_melt)); y_solid = (), y_melt = ())
    (0 <= x_solid <= 1 && 0 <= x_melt <= 1) || throw(ArgumentError("basalt fractions must lie in [0, 1]"))
    (isfinite(R) && -2 <= R <= 1) || throw(ArgumentError("R = Fe³⁺/ΣFe must lie in [-2, 1], got $R"))
    cs = settings(src)
    sol = isempty(y_solid) ? table_solid(x_solid, cs) : table_solid(x_solid, y_solid, src)
    mel = isempty(y_melt) ? table_solid(x_melt, cs) : table_solid(x_melt, y_melt, src)
    p  = Point(P = P, T = T, phi = 0, Oex = 0, C = 0, H = 0, solid = sol, melt = mel)
    return _water_capacity(ws, p, R, src)
end

# --- Same for the point p (its solid and melt compositions) in the workspace ws
function _water_capacity(ws, p::Point{F}, R, src::TableSource) where {F}
    ws   = _ws_for(ws, src, _rec_type(F))                               # (a dual R needs no dual workspace)
    q, _ = _T_floor(p, src)
    S    = solubility(MeltWaterTerm(q), zero(q.T))
    return (solid = _top_capacity(ws, q, R, src.ts), melt = S.H2O + S.OH)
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

# --- Slots whose weight is not a mass fraction: the pyroxene Al terms (mass × Al saturation for opxAl, mass × IV-Al p.f.u.
#     for cpxAl, as the records build them)
const NAM_AL_SLOTS = (NAM_SLOT.opxAl, NAM_SLOT.cpxAl)

@inline nam_mask(W) = reduce(|, ntuple(k -> W[k] != 0 ? nam_bit(k) : zero(UInt32), Val(N_NAM)))

# --- Weights a NAMModes takes: finite, ≥ 0, mass fractions summing to ≤ 1 (the rest: dry phases)
@inline nam_weights_ok(W) = all(w -> isfinite(w) & (w >= 0), W) &&
                            sum(W) - W[NAM_SLOT.opxAl] - W[NAM_SLOT.cpxAl] <= 1 + 1e-9

"""
    NAMModes(; name = fraction, ...)
    NAMModes(W::AbstractVector)

Nominally anhydrous minerals of a rock of fixed mineralogy: mass fractions [g g⁻¹] per law slot of `NAM_SLOTS`, by name
(`nam_slot`: e.g. `NAMModes(pl = 0.9, opx = 0.05, di = 0.05)`, repeated slots add up) or as the full slot vector. The
fractions sum to ≤ 1; the rest counts as dry phases. The Al-term slots (`opxAl`, `cpxAl`) are not mass fractions (see
`NAM_AL_SLOTS`) and stay 0 unless given: plain `opx`/`di` take the Al-free laws. For `water_capacity(P, T, m)`.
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
#     go = re-solve with the record, water curve and terms rebuilt at the solid's Fe³⁺/ΣFe at the root
function _R_step(ws, p::Point, src::RecordSource, s::Settings, cs, pc, rec, R, wc, tm, o)
    stay = (go = false, R = R, rec = rec, wc = wc, tm = tm)
    o.result.status == CONVERGED || return stay
    Rn = solid_R(rec.scan, tm.iron_solid, o.result.logfO2)
    abs(Rn - R) <= cs.R_tol && return stay
    recn = _refresh(ws, rec, p, Rn, src)
    wcn  = _water_curve(ws, wc, recn, Rn, cs)
    tmn  = merge(tm, (water_solid = SolidWaterTerm(p, pc, s, wcn),))   # the only term on the water curve
    # Solid water at the solution barely changes (saturated: the ingassed amount): keep this pass
    _water_change(p, s, tm, tmn, o) <= cs.R_skip && return stay
    return (go = true, R = Rn, rec = recn, wc = wcn, tm = tmn)
end

# --- Relative change of the solid water capacity at the solution's ln a_H2O between two sets of terms
#     (no hydrogen: nothing depends on the water curve)
function _water_change(p::Point, s::Settings, tm, tmn, o)
    y = o.inner.y
    isfinite(y) || return zero(y)
    la = p.P > s.fluid_Pmax ? min(y, zero(y)) : ln_aw(tm.water, y, o.result.logfO2)
    return abs(capacity(tmn.water_solid, la) / capacity(tm.water_solid, la) - 1)
end
