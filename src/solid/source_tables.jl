# Precomputed MAGEMin tables: spec and presets, sizes, gen entry point, file format,
# set management in gen/, and interpolation of a SolidRecord from a loaded set.
# ======================================================================================================
# ======================================================================================================


# Spec
# ======================================================================================================

const GEN_DIR       = normpath(joinpath(@__DIR__, "..", "..", "gen"))
const TABLE_FORMAT  = 1
const WATER_FORMAT  = 2    # packed NAM-record layout of the water tables (2: cpxAl slot); fe tables do not depend on it
const TABLE_NAMES   = (:fe, :water, :carb)   # carb: the solid's carbonate-graphite buffer (optional)
const TABLE_SECTORS = ((1e-4, 7.0, 500.0, 2000.0), (7.0, 25.0, 700.0, 4000.0), (25.0, 135.0, 700.0, 4000.0))
#                         [GPa]         [K]           [GPa]         [K]             [GPa]         [K] 

# --- Resolution presets
const TABLE_PRESETS = (coarse  = (nP = 25,  nT = 25,  nX = 3,  nR = 24,  nRw = 4, na = 8,  nRu = 2),
                       default = (nP = 75,  nT = 75,  nX = 13, nR = 48,  nRw = 6, na = 16, nRu = 4),
                       fine    = (nP = 150, nT = 150, nX = 13, nR = 72,  nRw = 8, na = 16, nRu = 4))

# --- Packed record lengths: deep = W, Wmsh, mass-weighted pv/ppv Al, hyd, MSH subsystem; UM = W, hyd
const N_DEEP  = 2N_NAM + 7
const N_UMREC = N_NAM + 1

"""
    TableSpec

Axes of one table set; P and T nodes are uniform within each sector.
"""
struct TableSpec
    # Grid
    sectors::NTuple{3,NTuple{4,Float64}}   # (Pmin, Pmax [GPa], Tmin, Tmax [K]) per sector
    nP::Int                                # P nodes per sector (and in the UM grid)
    nT::Int                                # T nodes per sector (and in the UM grid)
    X::Vector{Float64}                     # basalt fractions (cosine spacing)
    # Redox
    R::Vector{Float64}                     # Fe scan nodes, signed Fe³⁺/ΣFe
    # Water
    Rw::Vector{Float64}                    # Fe³⁺/ΣFe of the sb24 records (⊂ R, includes Rsol)
    la::Vector{Float64}                    # ln a_H2O nodes of the buffered records, last 0
    Ru::Vector{Float64}                    # Fe³⁺/ΣFe of the buffered records
    um::NTuple{4,Float64}                  # UM grid (Pmin, Pmax [GPa], Tmin, Tmax [K])
    # Settings used for generation and assembly
    cs::CurveSettings
    # Exotic slices of the set (crust, KREEP, ...), in order: folders exotic/<name> (empty in a slice itself)
    exotic::Vector{String}
end
TableSpec(sectors, nP, nT, X, R, Rw, la, Ru, um, cs) = TableSpec(sectors, nP, nT, X, R, Rw, la, Ru, um, cs, String[])

# --- CurveSettings with some fields replaced
_with(cs::CurveSettings; kw...) = CurveSettings(; (f => getfield(cs, f) for f in fieldnames(CurveSettings))..., kw...)

"""
    table_spec(res = :default; fe = (;), water = (;), sectors = TABLE_SECTORS, cs = CurveSettings()) -> TableSpec

Axes from a preset (`:coarse`, `:default`, `:fine`) or a NamedTuple of shared axes (`nP`, `nT`, `nX`; missing ones
from `:default`), overridden per table: `fe = (nR = ...)`, `water = (nRw = ..., na = ..., nRu = ...)`.
"""
function table_spec(res = :default; fe = (;), water = (;), sectors = TABLE_SECTORS, cs::CurveSettings = CurveSettings())
    base = res isa Symbol ? (res in keys(TABLE_PRESETS) ? getfield(TABLE_PRESETS, res) :
                             throw(ArgumentError("unknown preset :$res (use $(keys(TABLE_PRESETS)))"))) :
                            merge(TABLE_PRESETS.default, res)
    for (nt, ok) in ((res isa NamedTuple ? res : (;), (:nP, :nT, :nX)), (fe, (:nR,)), (water, (:nRw, :na, :nRu)))
        for k in keys(nt)
            k in ok || throw(ArgumentError("unknown axis `$k` here (allowed: $ok)"))
        end
    end
    a = merge(base, fe, water)
    lo = (nP = 2, nT = 2, nX = 2, nR = 4, nRw = 2, na = 2, nRu = 2)
    for k in keys(lo)
        (a[k] isa Integer && a[k] >= lo[k]) || throw(ArgumentError("$k must be an integer ≥ $(lo[k]), got $(a[k])"))
    end
    for (i, s) in enumerate(sectors)
        (s[1] < s[2] && s[3] < s[4]) || throw(ArgumentError("sector $i: need Pmin < Pmax and Tmin < Tmax, got $s"))
        i > 1 && s[1] != sectors[i-1][2] && throw(ArgumentError("sectors must be contiguous in P"))
    end
    cs.Rmin < cs.Rsol < cs.Rmax || throw(ArgumentError("Rsol must lie inside (Rmin, Rmax)"))
    R  = sort!(unique!(vcat(rasinh_space(cs.Rmin, cs.Rmax, a.nR; R0 = cs.R0), cs.Rsol)))
    iw = sort!(unique!(vcat(round.(Int, range(1, length(R), length = a.nRw)), findfirst(==(cs.Rsol), R)::Int)))
    la = [log(10.0^(-3k / (a.na - 1))) for k in a.na-1:-1:0]                    # a from 1e-3 to 1
    Ru = sort!(unique!(vcat(cs.Rsol, collect(range(0.0, cs.Rmax, length = a.nRu)))))
    um = (sectors[1][1], max(cs.Phand[2], cs.Pmbe[2]), sectors[1][3], sectors[1][4])
    X  = [(1 - cospi(k / (a.nX - 1))) / 2 for k in 0:a.nX-1]                  # cosine: dense at both endmembers
    return TableSpec(Tuple(Tuple(Float64.(s)) for s in sectors), a.nP, a.nT, X,
                     R, R[iw], la, Ru, um, _with(cs; la = la))
end

# --- Node coordinates
grid_P(sp::TableSpec, s) = range(sp.sectors[s][1], sp.sectors[s][2], length = sp.nP)
grid_T(sp::TableSpec, s) = range(sp.sectors[s][3], sp.sectors[s][4], length = sp.nT)
um_P(sp::TableSpec)      = range(sp.um[1], sp.um[2], length = sp.nP)
um_T(sp::TableSpec)      = range(sp.um[3], sp.um[4], length = sp.nT)
"""
    table_solid(x) -> Composition
    table_solid(x, cs::CurveSettings) -> Composition
    table_solid(x, src) -> Composition

Composition at fraction `x` ∈ [0, 1] along the em0-em1 line: Earth's `HARZBURGITE`-`BASALT` line, or the line of the
end-members in `cs` or of a source's settings (a non-Earth table set). Melts are given the same way (`x = 1`: the em1
melt).
"""
table_solid(x)           = Composition(HARZBURGITE + x * (BASALT - HARZBURGITE))            # Earth's line
table_solid(x, cs::CurveSettings) = ((H, B) = line_endmembers(cs); Composition(H + x * (B - H)))

# --- Array dimensions per file
_dims(sp::TableSpec) = (f = (length(sp.R), length(sp.X), sp.nT, sp.nP, 3), qfm = (sp.nT, sp.nP, 3),
                        deep = (N_DEEP, length(sp.Rw), length(sp.X), sp.nT, sp.nP, 3),
                        um = (N_UMREC, length(sp.Ru), length(sp.la), length(sp.X), sp.nT, sp.nP),
                        umok = (length(sp.Ru), length(sp.la), length(sp.X), sp.nT, sp.nP),
                        carb = (length(sp.X), sp.nT, sp.nP, 3))
const _FILES = (fe = (("fe_f.bin", Float64, :f), ("fe_metal.bin", Float32, :f), ("fe_ok.bin", UInt8, :f),
                      ("fe_qfm.bin", Float64, :qfm)),
                water = (("water_deep.bin", Float32, :deep), ("water_um.bin", Float32, :um), ("water_um_ok.bin", UInt8, :umok)),
                carb = (("carb_emog.bin", Float64, :carb),))

# --- Nodes and MAGEMin runs of the two passes (sb24: sector × P × T × X; UM: P × T × X)
nodes_sb24(sp::TableSpec) = 3 * sp.nP * sp.nT * length(sp.X)
nodes_um(sp::TableSpec)   = sp.nP * sp.nT * length(sp.X)

"""
    table_sizes(sp::TableSpec) -> NamedTuple

Bytes on disk per table and the MAGEMin runs of each pass.
"""
function table_sizes(sp::TableSpec)
    d = _dims(sp)
    b(name) = sum(prod(getfield(d, k)) * sizeof(T) for (_, T, k) in getfield(_FILES, name))
    return (fe = b(:fe), water = b(:water), carb = b(:carb),
            runs = (sb24 = nodes_sb24(sp) * length(sp.R), um = nodes_um(sp) * length(sp.la) * length(sp.Ru)))
end

# --- Rough wall time [s]: ~1 ms per sb24 and ~2 ms per buffered minimization on 8 threads
_est_time(n_sb24, n_um) = (1.4e-3n_sb24 + 2.2e-3n_um) * 8 / max(Threads.nthreads(), 1)   # measured, M3 8 threads

function _human(b)
    for (u, s) in ((1e9, "GB"), (1e6, "MB"), (1e3, "kB"))
        b >= u && return string(round(b / u; sigdigits = 3), " ", s)
    end
    return string(b, " B")
end
_hms(t) = t < 60 ? "$(round(Int, t)) s" : t < 3600 ? "$(round(t / 60; digits = 1)) min" : "$(round(t / 3600; digits = 1)) h"


# Header (set.toml)
# ======================================================================================================

_toml(v::Symbol) = string(v)
_toml(v::Tuple)  = collect(v)
_toml(v)         = v

# --- progress[:water_format]: the layout of the water tables on disk (WATER_FORMAT when written by this EMBLEM)
function _header_dict(sp::TableSpec, progress)
    return Dict("format" => TABLE_FORMAT, "water_format" => get(progress, :water_format, WATER_FORMAT),
                "sectors" => [collect(s) for s in sp.sectors], "nP" => sp.nP,
                "nT" => sp.nT, "X" => sp.X, "R" => sp.R, "Rw" => sp.Rw, "la" => sp.la, "Ru" => sp.Ru,
                "um" => collect(sp.um), "exotic" => sp.exotic,
                "progress" => Dict(string(k) => v for (k, v) in progress if k !== :water_format),
                "settings" => Dict(string(f) => _toml(getfield(sp.cs, f)) for f in fieldnames(CurveSettings)),
                "julia" => string(VERSION))
end

function _write_header(path, sp::TableSpec, progress)
    mkpath(path)
    tmp = joinpath(path, "set.toml.tmp")
    open(io -> TOML.print(io, _header_dict(sp, progress)), tmp, "w")
    mv(tmp, joinpath(path, "set.toml"); force = true)                         # atomic: a crash keeps the old header
end

function _read_header(path)
    d = TOML.parsefile(joinpath(path, "set.toml"))
    for (old, new) in (("harz", "em0"), ("basalt", "em1"))          # line keys before the em0/em1 names
        haskey(d["settings"], old) && !haskey(d["settings"], new) && (d["settings"][new] = pop!(d["settings"], old))
    end
    d["format"] == TABLE_FORMAT || error("table set at $path has format $(d["format"]), this EMBLEM reads $TABLE_FORMAT")
    set(f) = (T = fieldtype(CurveSettings, f); v = d["settings"][string(f)];
              T === Symbol ? Symbol(v) : T <: Tuple ? T(Tuple(v)) : convert(T, v))
    # settings added after the set was written take their defaults
    cs = CurveSettings(; (f => set(f) for f in fieldnames(CurveSettings) if haskey(d["settings"], string(f)))...)
    sp = TableSpec(Tuple(Tuple(Float64.(s)) for s in d["sectors"]), d["nP"], d["nT"], Float64.(d["X"]),
                   Float64.(d["R"]), Float64.(d["Rw"]), Float64.(d["la"]), Float64.(d["Ru"]), Tuple(Float64.(d["um"])), cs,
                   String.(get(d, "exotic", String[])))                # sets before slices: none
    progress = Dict(Symbol(k) => Int(v) for (k, v) in d["progress"])
    progress[:water_format] = get(d, "water_format", 1)                     # sets before the key: layout 1
    return sp, progress
end

# --- First field in which two specs differ (axes, then the set's identity: its line and its phases), nothing if none.
#     The line is compared to rounding: the same end-members given in other units normalise to other bits
function _axes_diff(a::TableSpec, b::TableSpec)
    for f in (:sectors, :nP, :nT, :X, :R, :Rw, :la, :Ru, :um)
        getfield(a, f) == getfield(b, f) || return f
    end
    a.cs.scenario === b.cs.scenario || return :scenario
    for f in (:em0, :em1, :h2o_excess)
        all(isapprox.(getfield(a.cs, f), getfield(b.cs, f); rtol = 1e-12)) || return f
    end
    a.cs.hydrous == b.cs.hydrous || return :hydrous
    return nothing
end
_same_axes(a::TableSpec, b::TableSpec) = _axes_diff(a, b) === nothing

# --- Folder of a set: the resolution tag, prefixed by the scenario unless Earth (Earth sets keep bare tags)
set_tag(res, scenario = :earth) = Symbol(scenario) === :earth ? string(res) : string(scenario, "_", res)

# --- End-members (em0 at x = 0, em1 at x = 1: Compositions or mass vectors in OX order, any units; h2o_excess optional) as
#     CurveSettings fields, normalised
function _line_fields(em::NamedTuple)
    (haskey(em, :em0) && haskey(em, :em1) && all(k -> k in (:em0, :em1, :h2o_excess), keys(em))) ||
        throw(ArgumentError("endmembers: give (em0 = ..., em1 = ...[, h2o_excess = (x0, x1)]), got keys $(keys(em))"))
    w(c) = Tuple((c isa Composition ? c : Composition(SVector{N_OXIDES,Float64}(c))).w)
    nt = (em0 = w(em.em0), em1 = w(em.em1))
    nt.em0 == nt.em1 && throw(ArgumentError("endmembers: em0 and em1 are the same composition"))
    return haskey(em, :h2o_excess) ? merge(nt, (h2o_excess = Tuple(Float64.(em.h2o_excess))::NTuple{2,Float64},)) : nt
end


# Arrays (memory-mapped)
# ======================================================================================================

# --- Map one file; `create` makes it at full size (zero-filled) if absent
function table_array(path::AbstractString, ::Type{T}, dims; write = false) where {T}
    n = prod(dims) * sizeof(T)
    if write && !isfile(path)
        open(path, "w+") do io
            truncate(io, n)
        end
    end
    filesize(path) == n || error("$path: size $(filesize(path)) B, expected $n B")
    return open(io -> Mmap.mmap(io, Array{T,length(dims)}, dims), path, write ? "r+" : "r")
end

table_arrays(path, sp::TableSpec, name::Symbol; write = false) =
    Tuple(table_array(joinpath(path, file), T, getfield(_dims(sp), k); write) for (file, T, k) in getfield(_FILES, name))


# Packing
# ======================================================================================================

# --- Mass-weighted pv/ppv means, so linear interpolation of packed records is a convex mix of assemblages
function pack_deep(r::NAMRecord)
    pv, ppv = r.W[NAM_SLOT.pv], r.W[NAM_SLOT.ppv]
    return SVector{N_DEEP,Float32}(r.W..., r.Wmsh..., pv * r.pv_al, ppv * r.ppv_al, ppv * r.ppv_xal, r.hyd, r.nM,
                                   r.nS, r.mMS)
end

unpack_deep(v::SVector{N,Float32}) where {N} = unpack_deep(SVector{N,Float64}(v))
function unpack_deep(v::SVector{N,F}) where {N,F}
    W  = SVector{N_NAM,F}(ntuple(i -> v[i], Val(N_NAM)))
    Wm = SVector{N_NAM,F}(ntuple(i -> v[N_NAM+i], Val(N_NAM)))
    k  = 2N_NAM
    pv, ppv = W[NAM_SLOT.pv], W[NAM_SLOT.ppv]
    z  = zero(F)
    return NAMRecord{F}(W, Wm, pv > 0 ? v[k+1] / pv : z, ppv > 0 ? v[k+2] / ppv : z, ppv > 0 ? v[k+3] / ppv : z,
                        v[k+4], v[k+5], v[k+6], v[k+7])
end

pack_um(r::NAMRecord) = SVector{N_UMREC,Float32}(r.W..., r.hyd)
unpack_um(v::SVector{N,Float32}) where {N} = unpack_um(SVector{N,Float64}(v))
function unpack_um(v::SVector{N,F}) where {N,F}
    z = zero(F)
    return NAMRecord{F}(SVector{N_NAM,F}(ntuple(i -> v[i], Val(N_NAM))), zero(SVector{N_NAM,F}), z, z, z, v[N_NAM+1], z, z, z)
end


# Set management
# ======================================================================================================

# --- Edge slices of one exotic slice E (a loaded set's nodes): at levels t on the em0-E edge ((1 − t)·em0 + t·E) and
#     on the em1-E edge, the same levels on both
struct ExoEdges
    t::Vector{Float64}              # levels in (0, 1), increasing
    a::Vector{Int}                  # em0-edge slices at t (indices into TableSet.nodes)
    b::Vector{Int}                  # em1-edge slices at t
    from::Vector{String}            # "auto" (scouted) or "manual", per level
end
ExoEdges() = ExoEdges(Float64[], Int[], Int[], String[])

# --- Exotic stencil of a solid: weight wl of the line point and weights w of one-node sets i (TableSet.nodes; 0 and
#     weight 0 unused), at most 4 per slice. on = false: no exotic material (the line's lookup, bitwise)
const N_STENCIL = 4MAX_EXOTIC
struct ExoStencil{F<:Real}
    on::Bool
    wl::F
    i::NTuple{N_STENCIL,Int}
    w::NTuple{N_STENCIL,F}
end
ExoStencil(on::Bool, wl::F, i, w::NTuple{N_STENCIL,F}) where {F} = ExoStencil{F}(on, wl, i, w)
const NOSTENCIL = ExoStencil(false, 1.0, ntuple(_ -> 0, N_STENCIL), ntuple(_ -> 0.0, N_STENCIL))

# --- No exotic material: the line's lookup (bitwise NOEXO / NOSTENCIL in Float64; zeros of a dual type otherwise)
@inline _noexo(ye::NTuple{MAX_EXOTIC,Float64}) = ye === NOEXO
@inline _noexo(ye::NTuple{MAX_EXOTIC,Real})    = all(y -> y == 0, ye)
@inline _zero_exo(::Type{F}) where {F} = ntuple(_ -> zero(F), Val(MAX_EXOTIC))
_nostencil(::Type{Float64}) = NOSTENCIL
_nostencil(::Type{F}) where {F} = ExoStencil{F}(false, one(F), NOSTENCIL.i, ntuple(_ -> zero(F), N_STENCIL))

"""
    TableSet

A loaded (memory-mapped, read-only) table set.
"""
struct TableSet
    dir::String                     # set folder
    spec::TableSpec                 # axes and settings
    # Redox
    f::Array{Float64,5}             # log10 fO2 (R, X, T, P, sector)
    metal::Array{Float32,5}         # metal mass fraction of the solid (R, X, T, P, sector)
    qfm::Array{Float64,3}           # log10 fO2 of QFM (T, P, sector)
    # Water
    deep::Array{Float32,6}          # packed sb24 records (field, Rw, X, T, P, sector)
    um::Array{Float32,6}            # packed buffered records (field, Ru, a, X, T, P) on the UM grid
    # Carbon (optional: empty in sets without the carb table, which keep the P-T EMOG)
    emog::Array{Float64,4}          # log10 fO2 of the carbonate-graphite buffer (X, T, P, sector)
    # Exotic slices loaded (spec.exotic order: the loaded ones): one-node sets on the same P, T, R axes
    exotic::Vector{TableSet}
    # Largest misfit of a composition from the line and loaded slices (mass-fraction norm; load setting, not on disk)
    span_tol::Float64
    # Edge slices of each loaded exotic slice (none: an empty ExoEdges), and every one-node set read: the exotic
    # slices first (node k = exotic[k]), then the edge slices
    edges::Vector{ExoEdges}
    nodes::Vector{TableSet}
end
TableSet(dir, spec, f, metal, qfm, deep, um) = TableSet(dir, spec, f, metal, qfm, deep, um, Array{Float64,4}(undef, 0, 0, 0, 0))
TableSet(dir, spec, f, metal, qfm, deep, um, emog) = TableSet(dir, spec, f, metal, qfm, deep, um, emog, TableSet[])
TableSet(dir, spec, f, metal, qfm, deep, um, emog, exotic) = TableSet(dir, spec, f, metal, qfm, deep, um, emog, exotic, SPAN_TOL)
TableSet(dir, spec, f, metal, qfm, deep, um, emog, exotic, span_tol) =
    TableSet(dir, spec, f, metal, qfm, deep, um, emog, exotic, span_tol, [ExoEdges() for _ in exotic], copy(exotic))

"""
    load_tables(tag; dir = GEN_DIR, exotic = :all, edges = true, span_tol = SPAN_TOL) -> TableSet

Load a complete table set from `dir/tag` with the exotic slices `exotic` (`:all`, `()` for none, or names; see
`TableSource`), their edge slices unless `edges = false`, and the composition misfit tolerance `span_tol`.
"""
function load_tables(tag; dir::AbstractString = GEN_DIR, exotic = :all, edges::Bool = true, span_tol::Real = SPAN_TOL)
    (isfinite(span_tol) && span_tol >= 0) || throw(ArgumentError("span_tol must be finite and ≥ 0, got $span_tol"))
    path = joinpath(dir, string(tag))
    isfile(joinpath(path, "set.toml")) || error("no table set \"$tag\" in $dir (see list_tables(), generate_tables())")
    sp, pr = _read_header(path)
    get(pr, :fe, 0) == nodes_sb24(sp) || error("table set \"$tag\": fe incomplete, resume with generate_tables")
    (get(pr, :water_deep, 0) == nodes_sb24(sp) && get(pr, :water_um, 0) == nodes_um(sp)) ||
        error("table set \"$tag\": water incomplete, resume with generate_tables")
    pr[:water_format] == WATER_FORMAT ||
        error("table set \"$tag\": water tables in layout $(pr[:water_format]), this EMBLEM reads $WATER_FORMAT (NAM ",
              "slots changed): regenerate them with generate_tables(res = <the set's axes>, tag = \"$tag\", tables = :water)")
    f, metal, _, qfm = table_arrays(path, sp, :fe)
    deep, um, _ = table_arrays(path, sp, :water)
    emog = get(pr, :carb, 0) == nodes_sb24(sp) ? table_arrays(path, sp, :carb)[1] : Array{Float64,4}(undef, 0, 0, 0, 0)
    length(sp.exotic) <= MAX_EXOTIC || error("table set \"$tag\": $(length(sp.exotic)) exotic slices, at most $MAX_EXOTIC")
    names = _exotic_select(exotic, sp.exotic, tag)
    carb  = !isempty(emog)
    exo   = TableSet[_load_slice(path, sp, n, carb) for n in names]
    nodes = copy(exo)
    eds   = ExoEdges[]
    for (k, n) in enumerate(names)
        lv, a, b = edges ? _load_edges(path, sp, n, exo[k], carb) : ((t = Float64[], from = String[]), TableSet[], TableSet[])
        ia = collect(length(nodes) .+ eachindex(a)); append!(nodes, a)
        ib = collect(length(nodes) .+ eachindex(b)); append!(nodes, b)
        push!(eds, ExoEdges(lv.t, ia, ib, lv.from))
    end
    ts = TableSet(path, _with_exotic(sp, names), f, metal, qfm, deep, um, emog, exo, Float64(span_tol), eds, nodes)
    return isempty(exo) ? ts : _check_slices(ts)
end

# --- Slices to load: all the set's (avail), none, or the given names (each in the set, once), in the set's order
function _exotic_select(sel, avail::Vector{String}, tag)
    sel === :all && return copy(avail)
    want = sel isa Union{Symbol,AbstractString} ? [string(sel)] : String[string(n) for n in sel]
    allunique(want) || throw(ArgumentError("exotic: a slice named twice in $want"))
    for n in want
        n in avail || throw(ArgumentError("table set \"$tag\" has no exotic slice \"$n\" (its slices: " *
                                          (isempty(avail) ? "none" : join(avail, ", ")) * "; see add_slices)"))
    end
    return [n for n in avail if n in want]
end

# --- Exotic slice `name` of the set at path (spec sp): complete, one node, the parent's axes, no slices of its own; a
#     carbonate buffer whenever the parent has one
_load_slice(path, sp::TableSpec, name, carb::Bool) =
    _load_node(joinpath(path, "exotic"), name, sp, carb, "exotic slice \"$name\" of $path")

# --- One-node set `name` in dir (a slice, or an edge slice: `what`) checked against its parent's spec sp
function _load_node(dir, name, sp::TableSpec, carb::Bool, what)
    e = load_tables(name; dir, edges = false)
    es = e.spec
    d = findfirst(f -> getfield(es, f) != getfield(sp, f), (:sectors, :nP, :nT, :R, :Rw, :la, :Ru, :um))
    d === nothing || error("$what: axis $((:sectors, :nP, :nT, :R, :Rw, :la, :Ru, :um)[d]) differs from the set's")
    (es.X == [0.0] && isempty(es.exotic) && es.cs.em0 == es.cs.em1 && es.cs.um_db in (:ume, :mbe)) ||
        error("$what is not a slice (one composition, one database)")
    carb && isempty(e.emog) && error("$what has no carbonate buffer (the set has)")
    return e
end


# Edge slices of an exotic slice: <set>/exotic/<name>/edges/{edges.toml, e0_<t>, e1_<t>}
# ======================================================================================================

const MAX_EDGES = 4                     # edge levels per exotic slice (each: a slice on the em0 and on the em1 edge)
const EDGE_N    = 2                     # levels by default (scouted)
const EdgeReq   = NamedTuple{(:n, :t),Tuple{Int,Vector{Float64}}}   # (levels, given levels): _edge_request

_lvl(t) = string(round(t; digits = 4))
_edge_dir(path, n) = joinpath(path, "exotic", string(n), "edges")
_edge_name(side, t) = "e$(side)_$(_lvl(t))"

# --- Stored levels of slice n of the set at path (increasing), their origin ("auto" | "manual") and the scout's report
function _read_edges(path, n)
    f = joinpath(_edge_dir(path, n), "edges.toml")
    isfile(f) || return (t = Float64[], from = String[], scout = Dict{String,Any}())
    d = TOML.parsefile(f)
    return (t = Float64[x for x in d["levels"]], from = String[x for x in d["from"]],
            scout = Dict{String,Any}(get(d, "scout", Dict())))
end

# --- Store them (sorted; none: the edges folder goes)
function _write_edges(path, n, t, from, scout)
    dir = _edge_dir(path, n)
    isempty(t) && (isdir(dir) && _rm_table(dir; recursive = true); return nothing)
    mkpath(dir)
    p   = sortperm(t)
    tmp = joinpath(dir, "edges.toml.tmp")
    open(io -> TOML.print(io, Dict("levels" => t[p], "from" => from[p], "scout" => scout)), tmp, "w")
    mv(tmp, joinpath(dir, "edges.toml"); force = true)
    return nothing
end

# --- Composition of the edge slice at level t on side 0 (em0-E) or 1 (em1-E): (1 − t)·em + t·E, normalised
function _edge_comp(cs::CurveSettings, E::SVector{N_OXIDES,Float64}, side, t)
    H, B = line_endmembers(cs)
    L = side == 0 ? H / sum(H) : B / sum(B)
    return Tuple(Composition((1 - t) * L + t * E).w)
end

# --- Spec of slice n's edge slice (side, t) in the set sp, vs the slice's spec: the line end's database below t = 0.5,
#     the slice's from 0.5; water excess linear along the edge (as along the line)
function _edge_spec(sp::TableSpec, vs::TableSpec, n, side, t)
    db = t < 0.5 ? _um_db(Float64(side), sp.cs) : vs.cs.um_db
    h  = (1 - t) * um_h2o_excess(sp.cs, side) + t * vs.cs.h2o_excess[1]
    return _slice_spec(sp, "$(n)_$(_edge_name(side, t))", _edge_comp(sp.cs, SVector{N_OXIDES,Float64}(vs.cs.em0), side, t), db, h)
end

# --- Whether the one-node set at pe is complete (its parent has a carbonate buffer: carb)
function _node_done(pe, carb::Bool)
    isfile(joinpath(pe, "set.toml")) || return false
    sp, pr = _read_header(pe)
    ns = nodes_sb24(sp)
    return pr[:water_format] == WATER_FORMAT && get(pr, :fe, 0) == ns && get(pr, :water_deep, 0) == ns &&
           get(pr, :water_um, 0) == nodes_um(sp) && (!carb || get(pr, :carb, 0) == ns)
end

# --- Edge slices of the loaded slice v (name n) of the set at path: stored levels, em0-edge and em1-edge sets
function _load_edges(path, sp::TableSpec, n, v::TableSet, carb::Bool)
    lv = _read_edges(path, n)
    isempty(lv.t) && return lv, TableSet[], TableSet[]
    dir  = _edge_dir(path, n)
    todo = [_lvl(t) for t in lv.t if !all(s -> _node_done(joinpath(dir, _edge_name(s, t)), carb), (0, 1))]
    isempty(todo) ||
        error("exotic slice \"$n\" of $path: edge slices at y = $(join(todo, ", ")) incomplete; resume them with ",
              "add_edges(\"$(basename(path))\", :$n, [$(join(todo, ", "))]), or load with edges = false")
    E = SVector{N_OXIDES,Float64}(v.spec.cs.em0)
    function ld(s::Int, t::Float64)
        e = _load_node(dir, _edge_name(s, t), sp, carb, "edge slice $(_edge_name(s, t)) of \"$n\" in $path")
        c = SVector{N_OXIDES,Float64}(_edge_comp(sp.cs, E, s, t))
        maximum(abs, SVector{N_OXIDES,Float64}(e.spec.cs.em0) - c) <= 1e-9 ||
            error("edge slice $(_edge_name(s, t)) of \"$n\" in $path: its composition is not the edge's at y = $(_lvl(t))")
        return e
    end
    return lv, TableSet[ld(0, t) for t in lv.t], TableSet[ld(1, t) for t in lv.t]
end

"""
    list_tables(; dir = GEN_DIR) -> TableList

Table sets in `dir`: axes, tables, completeness and size on disk. Shown as a table; `sets[i]` gives one set's
fields (`tag`, `scenario`, `nP`, `nT`, `nX`, `nR`, `nRw`, `na`, `nRu`, `fe`, `water`, `carb`, `exotic`, `size`);
`exotic` lists the slices, with their edge levels in brackets (`crust[2]`).
"""
function list_tables(; dir::AbstractString = GEN_DIR)
    out = TableList(String(dir), NamedTuple[])
    isdir(dir) || return out
    for tag in sort(readdir(dir))
        path = joinpath(dir, tag)
        isfile(joinpath(path, "set.toml")) || continue
        sp, pr = _read_header(path)
        size = sum(filesize(joinpath(r, f)) for (r, _, fs) in walkdir(path) for f in fs; init = 0)
        st(n, tot) = n == tot ? "complete" : n == 0 ? "absent" : "$(round(100n / tot; digits = 1)) %"
        push!(out.sets, (tag = tag, scenario = sp.cs.scenario, nP = sp.nP, nT = sp.nT, nX = length(sp.X), nR = length(sp.R), nRw = length(sp.Rw),
                         na = length(sp.la), nRu = length(sp.Ru), fe = st(get(pr, :fe, 0), nodes_sb24(sp)),
                         water = pr[:water_format] != WATER_FORMAT ? "old layout" :
                                 st(min(get(pr, :water_deep, 0), nodes_sb24(sp)) + get(pr, :water_um, 0),
                                    nodes_sb24(sp) + nodes_um(sp)), carb = st(get(pr, :carb, 0), nodes_sb24(sp)),
                         exotic = isempty(sp.exotic) ? "-" :
                                  join((n * (isempty(_read_edges(path, n).t) ? "" : "[$(length(_read_edges(path, n).t))]")
                                        for n in sp.exotic), ","), size = _human(size)))
    end
    return out
end

"""
    TableList

The table sets found by `list_tables`: shown as an aligned table, indexable and iterable over the sets' fields.
"""
struct TableList
    dir::String                     # folder searched
    sets::Vector{NamedTuple}        # one entry per set (see list_tables)
end
Base.length(l::TableList) = length(l.sets)
Base.getindex(l::TableList, i) = l.sets[i]
Base.iterate(l::TableList, st...) = iterate(l.sets, st...)
Base.show(io::IO, l::TableList) =
    print(io, "TableList(", length(l), length(l) == 1 ? " set in " : " sets in ", Base.contractuser(l.dir), ")")

function Base.show(io::IO, ::MIME"text/plain", l::TableList)
    isempty(l.sets) && return print(io, "No table sets in ", Base.contractuser(l.dir), " (see generate_tables)")
    head = ("set", "line", "P×T per sector", "X", "R", "Rw", "a", "Ru", "fe", "water", "carb", "exotic", "size")
    rows = [(r.tag, r.scenario, "$(r.nP)×$(r.nT)", r.nX, r.nR, r.nRw, r.na, r.nRu, r.fe, r.water, r.carb, r.exotic, r.size)
            for r in l.sets]
    w = [maximum(length ∘ string, (h, (r[k] for r in rows)...)) for (k, h) in enumerate(head)]
    line(c) = join((k == length(c) ? lpad(string(x), w[k]) : rpad(string(x), w[k]) for (k, x) in enumerate(c)), "  ")
    println(io, "Table sets in ", Base.contractuser(l.dir))
    println(io, "  ", line(head))
    for (i, r) in enumerate(rows)
        print(io, "  ", line(r)); i < length(rows) && println(io)
    end
end

"""
    clear_tables(tag = :all; tables = :all, exotic = nothing, dir = GEN_DIR, io = stdout)

Delete table sets (or only some of their tables, `tables = :fe`, `:water` or `:carb`) from `dir`; `gen/.gitignore`
stays.
What was removed is reported to `io` with the disk freed (`devnull` for none). `exotic = :name` removes only that exotic slice of the
set `tag` (and unlists it); the line tables and other slices stay.
"""
function clear_tables(tag = :all; tables = :all, exotic = nothing, dir::AbstractString = GEN_DIR, io::IO = stdout)
    if exotic !== nothing
        tag === :all && throw(ArgumentError("exotic: name the set it belongs to"))
        path = joinpath(dir, string(tag))
        sp, pr = _read_header(path)
        n = string(exotic)
        n in sp.exotic || isdir(joinpath(path, "exotic", n)) || (@warn "set \"$tag\" has no exotic slice \"$n\""; return nothing)
        b = _bytes(joinpath(path, "exotic", n)); ne = length(_read_edges(path, n).t)
        _rm_table(joinpath(path, "exotic", n); recursive = true, force = true)
        _write_header(path, _with_exotic(sp, filter(!=(n), sp.exotic)), pr)
        println(io, "removed exotic slice \"$n\"", ne == 0 ? "" : " and its $(2ne) edge slices", " from set \"$tag\": ",
                _human(b), " freed")
        return nothing
    end
    tags = tag === :all ? [t for t in readdir(dir) if isfile(joinpath(dir, t, "set.toml"))] : [string(tag)]
    names = tables === :all ? TABLE_NAMES : Tuple(tables isa Symbol ? (tables,) : tables)
    all(n -> n in TABLE_NAMES, names) || throw(ArgumentError("tables must be :all or among $TABLE_NAMES"))
    for t in tags
        path = joinpath(dir, t)
        isfile(joinpath(path, "set.toml")) || (@warn "no table set \"$t\" in $dir"; continue)
        if all(in(names), TABLE_NAMES)
            b = _bytes(path)
            _rm_table(path; recursive = true)
            println(io, "removed set \"$t\": ", _human(b), " freed")
            continue
        end
        sp, pr = _read_header(path)
        b = 0
        for n in names, (file, _, _) in getfield(_FILES, n)
            b += _bytes(joinpath(path, file))
            _rm_table(joinpath(path, file); force = true)
        end
        :fe in names && (pr[:fe] = 0)
        :water in names && (pr[:water_deep] = 0; pr[:water_um] = 0; pr[:water_format] = WATER_FORMAT)
        :carb in names && (pr[:carb] = 0)
        _write_header(path, sp, pr)
        println(io, "removed $(join(names, ", ")) from set \"$t\" (its exotic slices kept): ", _human(b), " freed")
    end
    return nothing
end

# --- Bytes of a file, or of everything under a folder (0 if absent)
_bytes(p) = isfile(p) ? filesize(p) : isdir(p) ? sum(filesize(joinpath(r, f)) for (r, _, fs) in walkdir(p) for f in fs; init = 0) : 0

# --- Windows cannot delete a memory-mapped file: release the maps no longer referenced (GC) and retry once
function _rm_table(path; kw...)
    try
        rm(path; kw...)
    catch e
        (e isa Base.IOError && Sys.iswindows()) || rethrow()
        GC.gc()
        try
            rm(path; kw...)
        catch
            error("cannot delete $path: the table set is still loaded (a TableSet or TableSource refers to it); " *
                  "drop those references and retry")
        end
    end
    return nothing
end


# Generation entry point
# ======================================================================================================

function _generate end                                                     # implemented by the extension

"""
    generate_tables(; res = :default, endmembers = nothing, name = nothing, hydrous = nothing, dhms = nothing,
                      fe = (;), water = (;), tables = (:fe, :water, :carb), tag = nothing, dir = GEN_DIR, resume = true,
                      confirm = true, chunk = 50_000, sectors, cs)

Build a table set with MAGEMin. Checks the inputs, prints sizes, runs and time, and asks before running
(`confirm = false` for scripts; a non-interactive session without it stops after the summary). Resumes an
interrupted set with the same axes and line. Returns the set folder, or `nothing` if not run.

The set's line runs from `em0` (basalt fraction 0) to `em1` (1): Earth's harzburgite and basalt (SLB24) by default, or
`endmembers = (em0 = ..., em1 = ...[, h2o_excess = (x0, x1)])` (Compositions or mass vectors in the order SiO2,
MgO, FeO, CaO, Al2O3, Na2O, Cr2O3; normalised) under a scenario `name` (e.g. `:moon`). The folder is the resolution
tag (`default`, `coarse`, or `P…T…X…R…` for custom axes), prefixed by the name unless Earth (`moon_default`);
`tag` overrides it. Load with `TableSource(res, name)`.

Water phases (`nothing`: the value in `cs`, default `true`): `hydrous = false` removes the hydrous phases (amphiboles,
chlorite, micas, serpentine, talc, epidote, ...) from the buffered runs, so their assemblage is anhydrous (changes the
tables); `dhms = false` leaves out the DHMS term of the sb24 records (assembly only). Both are stored with the set;
resuming or extending an existing set keeps its flags and line unless given (a different `hydrous` or line is refused,
a different `dhms` rewrites the header). Without `endmembers`, the line is the one `cs` carries (Earth's by default).

Exotic slices (at most $MAX_EXOTIC per set): compositions E off the line (crust, KREEP, TTG, ...), each tabulated once
over the set's P, T and R axes in `<set>/exotic/<name>` and listed in the set's header (order kept; new names
appended). `exotic = (:crust, :fan)` takes presets (`EXOTIC_PRESETS`, named after them); `exotic = (name = s, ...)`
names each slice, `s` a preset symbol, a composition (Composition or mass vector, OX order) or
`(comp = ..., db = :mbe | :ume, h2o_excess = ..., nedges = ..., edges = ...)`: its buffered runs' database (default
`:mbe`, or the preset's) and water excess (default the line's x = 1 value).

Edge slices: each exotic slice also gets slices on the em0-E and em1-E edges, `(1 − y)·em + y·E`, at shared levels y
(database: the line end's below y = 0.5, the slice's from 0.5): `nedges` levels (default $EDGE_N) scouted with MAGEMin
(`edges = :auto`, see `scout_edges`), or `edges = (y1, y2, ...)`; `edges = ()` or `nedges = 0` for none. Given here
for all slices, or per slice. A solid with fractions y_k in the slices (Y = Σy) is read on each slice's plane at Y,
between the levels around it (the line at 0, E at 1), and the slices' parts mixed by y_k / Y: exact in composition;
without edges the line point and the slices mix linearly. Slices are added to an existing set without touching its line
tables (`add_slices`), and edges to a slice with `add_edges` (`remove_slice`, `remove_edges`). One summary of the
slices' cost is printed with the line's, and asked for once.
"""
function generate_tables(; res = :default, endmembers = nothing, name = nothing, hydrous = nothing, dhms = nothing,
                           fe = (;), water = (;), tables = TABLE_NAMES, tag = nothing, dir::AbstractString = GEN_DIR,
                           resume::Bool = true, confirm::Bool = true, chunk::Integer = 50_000, sectors = TABLE_SECTORS,
                           cs::CurveSettings = CurveSettings(), exotic::Union{NamedTuple,Tuple{Vararg{Symbol}}} = (;),
                           nedges = nothing, edges = nothing)
    tables = Tuple(tables isa Symbol ? (tables,) : tables)
    all(n -> n in TABLE_NAMES, tables) || throw(ArgumentError("tables must be among $TABLE_NAMES"))
    chunk > 0 || throw(ArgumentError("chunk must be positive"))
    slices = _exotic_fields(exotic)
    # The line: given end-members under a name, or the one cs carries (Earth's by default), never renamed
    if endmembers !== nothing
        (name === nothing || Symbol(name) === :earth) &&
            throw(ArgumentError("endmembers given: name the set's scenario (name = :moon, ...)"))
        cs = _with(cs; scenario = Symbol(name), _line_fields(endmembers)...)
    else
        name === nothing || Symbol(name) === cs.scenario ||
            throw(ArgumentError("name = :$name needs its endmembers = (em0 = ..., em1 = ...) (cs carries the :$(cs.scenario) line)"))
        cs.scenario === :earth && (cs.em0 != Tuple(HARZBURGITE) || cs.em1 != Tuple(BASALT)) &&
            throw(ArgumentError("cs carries a non-Earth line under scenario :earth: name it (endmembers and name)"))
    end
    hydrous === nothing || (cs = _with(cs; hydrous = Bool(hydrous)))
    dhms === nothing || (cs = _with(cs; dhms = Bool(dhms)))
    sp   = table_spec(res; fe, water, sectors, cs)
    tag  = tag !== nothing ? string(tag) :
           set_tag(res isa Symbol && isempty(fe) && isempty(water) ? res : "P$(sp.nP)T$(sp.nT)X$(length(sp.X))R$(length(sp.R))",
                   cs.scenario)
    path = joinpath(dir, tag)
    pr   = Dict(:fe => 0, :water_deep => 0, :water_um => 0, :carb => 0, :water_format => WATER_FORMAT)
    wf0  = WATER_FORMAT                                                     # layout of the water tables on disk
    sp0  = nothing
    if isfile(joinpath(path, "set.toml"))
        sp0, pr0 = _read_header(path)
        # An existing set keeps the flags not given here, and its stored line (same line to rounding)
        cs = _with(cs; hydrous = hydrous === nothing ? sp0.cs.hydrous : cs.hydrous,
                       dhms = dhms === nothing ? sp0.cs.dhms : cs.dhms)
        sp = table_spec(res; fe, water, sectors, cs)
        d  = _axes_diff(sp0, sp)
        d === nothing || error("set \"$tag\" exists with another $d: clear_tables(\"$tag\") or pick another tag")
        cs = _with(cs; em0 = sp0.cs.em0, em1 = sp0.cs.em1, h2o_excess = sp0.cs.h2o_excess)
        sp = _with_exotic(table_spec(res; fe, water, sectors, cs), sp0.exotic)  # its slices stay listed
        resume && (pr = pr0)
        wf0 = pr0[:water_format]
    end
    isempty(slices) || length(union(sp.exotic, string.(keys(slices)))) <= MAX_EXOTIC ||
        throw(ArgumentError("a set holds at most $MAX_EXOTIC exotic slices (has $(join(sp.exotic, ", ")))"))
    ereq = _edge_request(nedges, edges, "generate_tables")
    isempty(slices) && ereq.n != -1 && throw(ArgumentError("nedges, edges: they apply to exotic slices (exotic = ...)"))
    plan = isempty(slices) ? nothing : _slice_plan(sp, path, tag, slices, resume, ereq)
    plan === nothing || _print_plan(plan, sp, tag, tables, dir)
    asked = Ref(false)
    out = _build_set(sp, path, tag, pr, wf0, sp0, tables, confirm, chunk, dir; asked)
    out === nothing && return nothing
    plan === nothing && return out
    return _run_slices!(plan, sp, path, tag, tables, confirm && !asked[], chunk, resume)
end

# --- Plan of the exotic slices (name => (comp, db, h2o, edge request)) of the set sp at path: each slice's node (resumed)
#     and its edge levels (stored ones kept, a request on a slice without edges; ereq: the call's request)
function _slice_plan(sp::TableSpec, path, tag, slices, resume, ereq::EdgeReq)
    plan = NamedTuple[]
    for (n, (comp, db, h2o, e)) in pairs(slices)
        v = _node_plan(_slice_spec(sp, n, comp, db, h2o), joinpath(path, "exotic", string(n)),
                       "exotic slice \"$n\" of \"$tag\"", resume, "remove_slice(\"$tag\", :$n)")
        push!(plan, (name = string(n), v = v, edges = _edge_target(path, n, e.n == -1 ? ereq : e, tag)))
    end
    return plan
end

# --- Edge levels of slice n: the stored ones (an explicit request must match them), else the request (not given:
#     EDGE_N scouted). (t, from, scout, nauto): levels t kept or given, nauto more to scout
function _edge_target(path, n, req::EdgeReq, tag)
    st = _read_edges(path, n)
    if !isempty(st.t)
        same = req.n == -1 || (isempty(req.t) ? req.n == length(st.t) && all(==("auto"), st.from) : req.t == st.t)
        same || throw(ArgumentError("exotic slice :$n of \"$tag\" has edge levels $(join(_lvl.(st.t), ", ")) " *
                                    "($(join(st.from, ", "))): change them with add_edges and remove_edges"))
        return (t = st.t, from = st.from, scout = st.scout, nauto = 0)
    end
    isempty(req.t) || return (t = copy(req.t), from = fill("manual", length(req.t)), scout = Dict{String,Any}(), nauto = 0)
    return (t = Float64[], from = String[], scout = Dict{String,Any}(), nauto = req.n == -1 ? EDGE_N : req.n)
end

# --- A one-node set to build (spec spe, folder pe): progress to resume from (axes checked; fix: what to do if they
#     differ), its water layout on disk, its stored spec
function _node_plan(spe::TableSpec, pe, label, resume, fix)
    pr = Dict(:fe => 0, :water_deep => 0, :water_um => 0, :carb => 0, :water_format => WATER_FORMAT)
    wf0 = WATER_FORMAT; sp0 = nothing
    if isfile(joinpath(pe, "set.toml"))
        sp0, pr0 = _read_header(pe)
        d = _axes_diff(sp0, spe)
        d === nothing || error("$label exists with another $d: $fix")
        resume && (pr = pr0)
        wf0 = pr0[:water_format]
    end
    return (sp = spe, path = pe, label = label, pr = pr, wf0 = wf0, sp0 = sp0)
end

# --- Its remaining work (_work), and whether building it would do nothing (no runs, no header change)
function _node_work(nd, tables)
    pr = copy(nd.pr)
    renew = nd.wf0 != WATER_FORMAT && :water in tables
    renew && (pr[:water_deep] = 0; pr[:water_um] = 0)
    w = _work(nd.sp, nd.path, pr, tables, renew)
    return w, w.sb + w.um == 0 && (nd.sp0 === nothing ? false : nd.sp0.cs.dhms == nd.sp.cs.dhms)
end

# --- Edge nodes of a planned slice at its known levels (the scouted ones are found at build)
_edge_nodes(p, sp::TableSpec, tag, resume) =
    [_node_plan(_edge_spec(sp, p.v.sp, p.name, s, t), joinpath(_edge_dir(dirname(dirname(p.v.path)), p.name), _edge_name(s, t)),
                "edge slice $(_edge_name(s, t)) of \"$(p.name)\" in \"$tag\"", resume,
                "remove_edges(\"$tag\", :$(p.name), $(_lvl(t)))") for t in p.edges.t for s in (0, 1)]

# --- Summary of a slice plan: per slice, its database, edges, slices to build, disk and MAGEMin time; the total
function _print_plan(plan, sp::TableSpec, tag, tables, dir)
    resume = true
    w  = max(maximum(p -> length(p.name), plan), 5)
    sb = um = need = 0
    println("Exotic slices of \"$tag\" ($(sp.cs.scenario) line; vertex + edge slices at levels y on the em0 and em1 edges):")
    for p in plan
        nodes = vcat([p.v], _edge_nodes(p, sp, tag, resume))
        ws = [_node_work(nd, tables)[1] for nd in nodes]
        full = _work(p.v.sp, nothing, Dict(:fe => 0, :water_deep => 0, :water_um => 0, :carb => 0), tables, false)
        nb = count(x -> x.sb + x.um > 0, ws) + 2p.edges.nauto
        s1 = sum(x -> x.sb, ws) + 2p.edges.nauto * full.sb; u1 = sum(x -> x.um, ws) + 2p.edges.nauto * full.um
        n1 = sum(x -> x.need, ws) + 2p.edges.nauto * full.need
        sb += s1; um += u1; need += n1
        e = isempty(p.edges.t) && p.edges.nauto == 0 ? "no edges" :
            join(filter(!isempty, [isempty(p.edges.t) ? "" : "edges $(join(_lvl.(p.edges.t), ", ")) ($(join(unique(p.edges.from), ", ")))",
                                   p.edges.nauto == 0 ? "" : "$(isempty(p.edges.t) ? "" : "+ ")$(p.edges.nauto) level(s) scouted at build"]), " ")
        println("  ", rpad(p.name, w), "  ", p.v.sp.cs.um_db, "  ", e, "  → ", nb == 0 ? "complete" :
                "$nb slice(s) to build, $(_human(n1)) reserved, ~$(_hms(_est_time(s1, u1)))")
    end
    mkpath(dir)
    free = Base.Filesystem.diskstat(dir).available
    println("  ", rpad("total", w), "  $sb sb24 + $um buffered minimizations, ~$(_hms(_est_time(sb, um))) on ",
            "$(Threads.nthreads()) thread(s) (rough); $(_human(need)) reserved on disk, $(_human(free)) free")
    need > free && error("not enough disk space in $dir")
    return nothing
end

# --- Build a slice plan for the set sp at path: each slice (then listed in the set's header), its scouted levels, its
#     edge slices (levels stored before: an interrupted build resumes them). The set folder, or nothing if cancelled
function _run_slices!(plan, sp::TableSpec, path, tag, tables, confirm, chunk, resume)
    if confirm
        stdin isa Base.TTY || (println("  non-interactive session: pass confirm = false to run"); return nothing)
        print("Continue? [y/N] ")
        lowercase(strip(readline())) in ("y", "yes") || (println("  cancelled"); return nothing)
    end
    for p in plan
        n = p.name
        _run_node(p.v, tables, chunk)
        if !(n in sp.exotic)
            sp = _with_exotic(sp, vcat(sp.exotic, n))
            _write_header(path, sp, _read_header(path)[2])
        end
        t, from, scout = p.edges.t, p.edges.from, p.edges.scout
        if p.edges.nauto > 0
            println("Scouting $(p.edges.nauto) edge level(s) of \"$n\" (sb24 probe along both edges, ~10 s)")
            s = _scout_levels(sp.cs, SVector{N_OXIDES,Float64}(p.v.sp.cs.em0), p.edges.nauto, t)
            t, from = vcat(t, s.levels), vcat(from, fill("auto", length(s.levels)))
            scout = Dict{String,Any}("levels" => s.levels, "fixed" => p.edges.t, "J" => s.J, "J_vertex" => s.J_vertex,
                                     "J_fixed" => s.J_fixed)
            println("  levels $(join(_lvl.(s.levels), ", ")): misfit J = $(round(s.J; digits = 3)) (vertex only ",
                    "$(round(s.J_vertex; digits = 3)))")
        end
        _write_edges(path, n, t, from, scout)
        for nd in _edge_nodes((name = n, v = p.v, edges = (t = sort(t),)), sp, tag, resume)
            _run_node(nd, tables, chunk)
        end
    end
    return path
end

# --- Build one node of a plan (nothing to do: skipped, quietly)
function _run_node(nd, tables, chunk)
    _node_work(nd, tables)[2] && return nothing
    _build_set(nd.sp, nd.path, nd.label, nd.pr, nd.wf0, nd.sp0, tables, false, chunk, dirname(nd.path))
    return nothing
end

# --- Tables to build for a set's slices: given, or those the set has
function _slice_tables(tables, pr)
    t = tables === nothing ? Tuple(t for t in TABLE_NAMES if t !== :carb || get(pr, :carb, 0) > 0) :
        Tuple(tables isa Symbol ? (tables,) : tables)
    all(n -> n in TABLE_NAMES, t) || throw(ArgumentError("tables must be among $TABLE_NAMES"))
    return t
end

"""
    add_slices(tag, presets...; nedges = 2, edges = :auto, dir = GEN_DIR, confirm = true, resume = true, chunk = 50_000,
               tables = nothing, name = composition, ...)

Add exotic slices to the existing table set `tag` (MAGEMin runs over its axes; its line tables are not touched):
presets by symbol (`add_slices("moon_default", :fan)`, see `EXOTIC_PRESETS`) and named slices as in
`generate_tables(exotic = ...)` (`add_slices("default"; mycrust = [60.0, 4.5, ...])`, a preset symbol, a composition or
`(comp = ..., db = ..., h2o_excess = ..., nedges = ..., edges = ...)`), each with its edge slices (`nedges` levels
scouted, or `edges = (y1, y2, ...)`; `edges = ()`: none). `tables`: those the set has by default. Asks once before
running; returns the set folder, or `nothing` if not run. Remove one with `remove_slice`; edges: `add_edges`,
`remove_edges`.
"""
function add_slices(tag, presets::Symbol...; dir::AbstractString = GEN_DIR, confirm::Bool = true, resume::Bool = true,
                    chunk::Integer = 50_000, tables = nothing, nedges = nothing, edges = nothing, named...)
    path = joinpath(dir, string(tag))
    isfile(joinpath(path, "set.toml")) ||
        throw(ArgumentError("no table set \"$tag\" in $dir: build its line first (generate_tables)"))
    a, b = _exotic_fields(presets), _exotic_fields(values(named))
    isempty(a) && isempty(b) && throw(ArgumentError("add_slices: name at least one slice (a preset or name = composition)"))
    for k in keys(b)
        k in keys(a) && throw(ArgumentError("add_slices: slice :$k given twice"))
    end
    slices = merge(a, b)
    sp, pr = _read_header(path)
    length(union(sp.exotic, string.(keys(slices)))) <= MAX_EXOTIC ||
        throw(ArgumentError("a set holds at most $MAX_EXOTIC exotic slices (\"$tag\" has $(join(sp.exotic, ", ")))"))
    tables = _slice_tables(tables, pr)
    chunk > 0 || throw(ArgumentError("chunk must be positive"))
    plan = _slice_plan(sp, path, string(tag), slices, resume, _edge_request(nedges, edges, "add_slices"))
    _print_plan(plan, sp, string(tag), tables, dir)
    return _run_slices!(plan, sp, path, string(tag), tables, confirm, chunk, resume)
end

"""
    remove_slice(tag, name; dir = GEN_DIR, io = stdout)

Delete the exotic slice `name` of the table set `tag` (and unlist it), its edge slices with it; the line tables and
other slices stay.
"""
remove_slice(tag, name; dir::AbstractString = GEN_DIR, io::IO = stdout) = clear_tables(tag; exotic = name, dir, io)

"""
    add_edges(tag, name, levels = :auto; nedges = 2, dir = GEN_DIR, confirm = true, resume = true, chunk = 50_000,
              tables = nothing)

Add edge slices to the exotic slice `name` of the table set `tag`: `nedges` levels scouted (`:auto`; the stored levels
kept fixed), or the levels given (`add_edges("default", :crust, (0.5, 0.95))`, y ∈ (0, 1)). Each level is a slice on
the em0-E edge, `(1 − y)·em0 + y·E`, and one on the em1-E edge (database: the line end's below y = 0.5, the slice's from
0.5), at most $MAX_EDGES levels. Levels already stored and incomplete are resumed by naming them. Asks before
running; returns the set folder, or `nothing` if not run. Remove with `remove_edges`; preview the scout with `scout_edges`.
"""
function add_edges(tag, name, levels = :auto; nedges::Integer = EDGE_N, dir::AbstractString = GEN_DIR,
                   confirm::Bool = true, resume::Bool = true, chunk::Integer = 50_000, tables = nothing)
    path, n, sp, pr = _slice_of(tag, name, dir)
    tables = _slice_tables(tables, pr)
    chunk > 0 || throw(ArgumentError("chunk must be positive"))
    st = _read_edges(path, n)
    if levels === :auto
        carb = :carb in tables
        bad  = [_lvl(t) for t in st.t if !all(s -> _node_done(joinpath(_edge_dir(path, n), _edge_name(s, t)), carb), (0, 1))]
        isempty(bad) || throw(ArgumentError("edge levels $(join(bad, ", ")) of \"$n\" are incomplete: resume them first, " *
                                            "add_edges(\"$tag\", :$n, [$(join(bad, ", "))])"))
        1 <= nedges <= MAX_EDGES - length(st.t) ||
            throw(ArgumentError("add_edges: nedges must be 1 to $(MAX_EDGES - length(st.t)) (\"$n\" has $(length(st.t)) " *
                                "of at most $MAX_EDGES levels), got $nedges"))
        target = (t = st.t, from = st.from, scout = st.scout, nauto = Int(nedges))
    else
        lv = _edge_levels(levels, "add_edges")
        t  = sort(union(st.t, lv))
        length(t) <= MAX_EDGES || throw(ArgumentError("add_edges: \"$n\" would have $(length(t)) levels, at most $MAX_EDGES"))
        target = (t = t, from = [(i = findfirst(==(x), st.t); i === nothing ? "manual" : st.from[i]) for x in t],
                  scout = st.scout, nauto = 0)
    end
    ve = joinpath(path, "exotic", n)
    v  = _node_plan(_read_header(ve)[1], ve, "exotic slice \"$n\" of \"$tag\"", true, "")
    plan = [(name = n, v = v, edges = target)]
    _print_plan(plan, sp, string(tag), tables, dir)
    return _run_slices!(plan, sp, path, string(tag), tables, confirm, chunk, resume)
end

"""
    remove_edges(tag, name, levels = :all; dir = GEN_DIR, io = stdout)

Delete edge slices of the exotic slice `name` of the table set `tag`: all, or those at the levels given; the slice
stays (without edges: the line-to-slice mixing is linear).
"""
function remove_edges(tag, name, levels = :all; dir::AbstractString = GEN_DIR, io::IO = stdout)
    path, n, _, _ = _slice_of(tag, name, dir)
    st = _read_edges(path, n)
    isempty(st.t) && (@warn "exotic slice \"$n\" of \"$tag\" has no edge slices"; return nothing)
    lv = levels === :all ? st.t : _edge_levels(levels, "remove_edges")
    miss = setdiff(lv, st.t)
    isempty(miss) || throw(ArgumentError("exotic slice \"$n\" of \"$tag\" has no edge level $(join(_lvl.(miss), ", ")) " *
                                         "(its levels: $(join(_lvl.(st.t), ", ")))"))
    b = 0
    for t in lv, s in (0, 1)
        b += _bytes(joinpath(_edge_dir(path, n), _edge_name(s, t)))
        _rm_table(joinpath(_edge_dir(path, n), _edge_name(s, t)); recursive = true, force = true)
    end
    keep = findall(!in(lv), st.t)
    _write_edges(path, n, st.t[keep], st.from[keep], Dict{String,Any}())
    println(io, "removed edge levels $(join(_lvl.(lv), ", ")) of exotic slice \"$n\" in set \"$tag\" ($(2length(lv)) ",
            "slices): ", _human(b), " freed")
    return nothing
end

# --- Folder, name, header of the set `tag` holding the exotic slice `name` (refused if either is missing)
function _slice_of(tag, name, dir)
    path = joinpath(dir, string(tag)); n = string(name)
    isfile(joinpath(path, "set.toml")) || throw(ArgumentError("no table set \"$tag\" in $dir"))
    sp, pr = _read_header(path)
    (n in sp.exotic && isfile(joinpath(path, "exotic", n, "set.toml"))) ||
        throw(ArgumentError("table set \"$tag\" has no exotic slice \"$n\" (its slices: " *
                            (isempty(sp.exotic) ? "none" : join(sp.exotic, ", ")) * "; add_slices builds one)"))
    return path, n, sp, pr
end

"""
    scout_edges(comp; nedges = 2, fixed = (), cs = CurveSettings()) -> (levels, J, J_vertex, J_fixed)
    scout_edges(tag, name; nedges = 2, dir = GEN_DIR)

Edge levels for an exotic composition `comp` (a preset symbol, Composition or mass vector) against the line of `cs`,
or for the slice `name` of the table set `tag` (its line; its stored levels fixed), without building anything
(MAGEMin, ~10 s). An sb24 probe along the em0-E and em1-E edges (`SCOUT_PROBE`: P, T, Fe³⁺/ΣFe, y nodes) gives the
misfit of linear interpolation between the nodes y = 0, the levels and y = 1: RMS of log10 fO2 plus
`mode_weight` × the phase-mode distance, each scaled by its vertex-only value and weighted along y by 1/√(y(1 − y))
(the ends, where the assemblage switches, count most). The `nedges` levels (with `fixed`) minimising it over the probe's
y nodes are returned with the misfit J, its vertex-only value (1 + mode_weight) and the fixed levels' alone.
"""
function scout_edges(comp; nedges::Integer = EDGE_N, fixed = (), cs::CurveSettings = CurveSettings())
    c  = comp isa Symbol ? _preset(comp).comp : comp
    E  = SVector{N_OXIDES,Float64}((c isa Composition ? c : Composition(SVector{N_OXIDES,Float64}(c))).w)
    fx = isempty(fixed) ? Float64[] : _edge_levels(fixed, "scout_edges")
    1 <= nedges <= MAX_EDGES - length(fx) ||
        throw(ArgumentError("scout_edges: nedges must be 1 to $(MAX_EDGES - length(fx)), got $nedges"))
    return _scout_levels(cs, E, Int(nedges), fx)
end
function scout_edges(tag, name; nedges::Integer = EDGE_N, dir::AbstractString = GEN_DIR)
    path, n, sp, _ = _slice_of(tag, name, dir)
    vs = _read_header(joinpath(path, "exotic", n))[1]
    return scout_edges(SVector{N_OXIDES,Float64}(vs.cs.em0); nedges, fixed = _read_edges(path, n).t, cs = sp.cs)
end

# --- Probe of the edge scout: sb24 runs along both edges at these P [GPa], T [K], Fe³⁺/ΣFe and y; the mode term's weight
const SCOUT_PROBE = (P = (1.0, 3.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 23.0),
                     T = (700.0, 900.0, 1100.0, 1300.0, 1600.0, 1900.0), R = (0.01, 0.03, 0.1),
                     y = (0.0, 0.025, ntuple(i -> round(0.05i; digits = 4), 19)..., 0.975, 1.0), mode_weight = 0.25)

function _scout end                                                        # implemented by the extension
function _scout_levels(cs::CurveSettings, E::SVector{N_OXIDES,Float64}, n::Int, fixed::Vector{Float64})
    _load_magemin()
    return Base.invokelatest(_scout, cs, E, n, fixed)::NamedTuple{(:levels, :J, :J_vertex, :J_fixed),
                                                                    Tuple{Vector{Float64},Float64,Float64,Float64}}
end

# --- A spec with its slice list replaced
_with_exotic(sp::TableSpec, names) =
    TableSpec(sp.sectors, sp.nP, sp.nT, sp.X, sp.R, sp.Rw, sp.la, sp.Ru, sp.um, sp.cs, String.(names))

# --- Spec of slice `name`: the line set's axes, one node (X = [0]) on a one-point line (em0 = em1 = its composition),
#     its database and water excess
function _slice_spec(sp::TableSpec, name, comp, db, h2o)
    h  = isnan(h2o) ? sp.cs.h2o_excess[2] : h2o
    cs = _with(sp.cs; scenario = Symbol(name), em0 = comp, em1 = comp, um_db = db, h2o_excess = (h, h))
    return TableSpec(sp.sectors, sp.nP, sp.nT, [0.0], sp.R, sp.Rw, sp.la, sp.Ru, sp.um, cs)
end

# --- exotic = (name = comp | preset | (comp = comp | preset, db = ..., h2o_excess = ...), ...) or (preset, ...)
#     → name => (comp tuple, db, h2o)
_exotic_fields(ex::Tuple{Vararg{Symbol}}) = _exotic_fields(NamedTuple{ex}(ex))
_exotic_fields(::Tuple{}) = NamedTuple()

# --- Preset s of EXOTIC_PRESETS
_preset(s::Symbol) = haskey(EXOTIC_PRESETS, s) ? EXOTIC_PRESETS[s] :
    throw(ArgumentError("no exotic preset :$s (presets: $(join(keys(EXOTIC_PRESETS), ", ")); or give its composition)"))

function _exotic_fields(ex::NamedTuple)
    length(ex) <= MAX_EXOTIC || throw(ArgumentError("at most $MAX_EXOTIC exotic slices per set"))
    norm(c) = Tuple((c isa Composition ? c : Composition(SVector{N_OXIDES,Float64}(c))).w)
    out = Pair{Symbol,Tuple{NTuple{N_OXIDES,Float64},Symbol,Float64,EdgeReq}}[]
    for (n, v) in pairs(ex)
        occursin(r"^[a-z][a-z0-9_]{0,15}$", string(n)) ||
            throw(ArgumentError("exotic slice name :$n: lowercase letters, digits, _, at most 16 characters"))
        e = (n = -1, t = Float64[])
        if v isa NamedTuple
            all(k -> k in (:comp, :db, :h2o_excess, :nedges, :edges), keys(v)) && haskey(v, :comp) ||
                throw(ArgumentError("exotic slice :$n: give (comp = ...[, db = :mbe, h2o_excess = ..., nedges = 2, " *
                                    "edges = :auto | (y1, y2, ...)])"))
            pr = v.comp isa Symbol ? _preset(v.comp) : nothing
            c  = norm(pr === nothing ? v.comp : pr.comp)
            db, h = Symbol(get(v, :db, pr === nothing ? :mbe : pr.db)), Float64(get(v, :h2o_excess, NaN))
            e  = _edge_request(get(v, :nedges, nothing), get(v, :edges, nothing), "exotic slice :$n")
        elseif v isa Symbol
            pr = _preset(v)
            c, db, h = norm(pr.comp), pr.db, NaN
        else
            c, db, h = norm(v), :mbe, NaN
        end
        db in (:ume, :mbe) || throw(ArgumentError("exotic slice :$n: db must be :ume or :mbe, got :$db"))
        push!(out, n => (c, db, h, e))
    end
    return NamedTuple(out)
end

# --- Edge request (nedges levels, edges = :auto | levels; nothing: not given) → (n, t): n = -1 not given, t empty:
#     n levels scouted, else the levels t (n = their number; () or nedges = 0: none)
function _edge_request(nedges, edges, what)
    if edges === nothing || edges === :auto
        n = nedges === nothing ? -1 : Int(nedges)
        (n == -1 || 0 <= n <= MAX_EDGES) || throw(ArgumentError("$what: nedges must be 0 to $MAX_EDGES, got $nedges"))
        return (n = n, t = Float64[])
    end
    edges isa Symbol && throw(ArgumentError("$what: edges must be :auto or levels in (0, 1), got :$edges"))
    t = _edge_levels(edges, what)
    nedges === nothing || nedges == length(t) ||
        throw(ArgumentError("$what: nedges = $nedges but $(length(t)) edge levels given"))
    return (n = length(t), t = t)
end

# --- Levels y ∈ (0, 1) (rounded to 1e-4, sorted, distinct, at most MAX_EDGES)
function _edge_levels(v, what)
    t = sort!(Float64[round(x; digits = 4) for x in (v isa Real ? (v,) : v)])
    all(x -> 0 < x < 1, t) || throw(ArgumentError("$what: edge levels must lie in (0, 1) (to 1e-4), got $v"))
    allunique(t) || throw(ArgumentError("$what: an edge level given twice in $v"))
    length(t) <= MAX_EDGES || throw(ArgumentError("$what: at most $MAX_EDGES edge levels, got $(length(t))"))
    return t
end
_exotic_fields(::NamedTuple{(),Tuple{}}) = NamedTuple()

# --- Remaining work of a set at path (nothing: a new one; progress pr; renew: its water files replaced): nodes per
#     pass, MAGEMin runs (sb24, buffered), new disk [B]
function _work(sp::TableSpec, path, pr, tables, renew::Bool)
    ns, nu = nodes_sb24(sp), nodes_um(sp)
    fe = :fe in tables ? ns - pr[:fe] : 0
    wd = :water in tables ? ns - pr[:water_deep] : 0
    wu = :water in tables ? nu - pr[:water_um] : 0
    c  = :carb in tables ? ns - get(pr, :carb, 0) : 0
    need = sum(name in tables ? sum(path !== nothing && isfile(joinpath(path, f)) && !(renew && name === :water) ? 0 :
                                    prod(getfield(_dims(sp), k)) * sizeof(T)
                                    for (f, T, k) in getfield(_FILES, name)) : 0 for name in TABLE_NAMES)
    return (fe = fe, wd = wd, wu = wu, c = c, sb = max(fe, wd) * length(sp.R) + c,
            um = wu * length(sp.la) * length(sp.Ru) + c, need = need)
end

# --- Sizes, confirmation, header and MAGEMin runs of one set (a line set or a slice); nothing if cancelled
function _build_set(sp::TableSpec, path, tag, pr, wf0, sp0, tables, confirm, chunk, dir; asked::Ref{Bool} = Ref(false))
    stale = wf0 != WATER_FORMAT
    renew = stale && :water in tables
    if renew                                                                # rebuilt from scratch (files replaced)
        pr[:water_deep] = 0; pr[:water_um] = 0
    elseif stale
        pr[:water_format] = wf0                                             # untouched: keep their layout
    end
    # Remaining work and sizes
    wk   = _work(sp, path, pr, tables, renew)
    todo_fe, todo_wd, todo_wu, todo_c = wk.fe, wk.wd, wk.wu, wk.c
    runs_sb, runs_um, need = wk.sb, wk.um, wk.need
    sz   = table_sizes(sp)
    mkpath(dir)
    free = Base.Filesystem.diskstat(dir).available
    println("Table set \"$tag\" ($(sp.cs.scenario) line) in $dir")
    println("  grid   : 3 sectors × P $(sp.nP) × T $(sp.nT), basalt fraction X $(length(sp.X))")
    println("  fe     : R $(length(sp.R)) nodes in [$(round(sp.R[1]; digits = 3)), $(sp.R[end])]  → ",
            _human(sz.fe), :fe in tables ? (todo_fe == 0 ? " (complete)" : "") : " (not requested)")
    println("  phases : hydrous $(sp.cs.hydrous ? "in" : "removed from") the buffered runs, DHMS term $(sp.cs.dhms ? "on" : "off")")
    println("  water  : sb24 Rw $(length(sp.Rw)); UM grid P ≤ $(sp.um[2]) GPa, a $(length(sp.la)) × Ru $(length(sp.Ru))",
            "  → ", _human(sz.water), :water in tables ? (todo_wd + todo_wu == 0 ? " (complete)" : "") : " (not requested)")
    println("  carb   : carbonate-graphite buffer per node (1 sb24 + 1 buffered run)  → ", _human(sz.carb),
            :carb in tables ? (todo_c == 0 ? " (complete)" : "") : " (not requested)")
    stale && println("           stored in layout $wf0 (this EMBLEM: $WATER_FORMAT): ",
                     renew ? "the old water files are replaced" : "regenerate them with tables = :water")
    println("  MAGEMin: $(runs_sb) sb24 + $(runs_um) buffered minimizations, ~$(_hms(_est_time(runs_sb, runs_um))) on ",
            "$(Threads.nthreads()) thread(s) (rough)")
    println("  disk   : $(_human(need)) reserved, $(_human(free)) free")
    need > free && error("not enough disk space in $dir")
    if runs_sb + runs_um == 0
        if sp0 !== nothing && sp0.cs.dhms != sp.cs.dhms                     # assembly setting only: the header
            _write_header(path, sp, pr)
            println("  nothing to run: header updated (DHMS term $(sp.cs.dhms ? "on" : "off"))")
        else
            println("  nothing to do")
        end
        return path
    end
    if confirm
        stdin isa Base.TTY || (println("  non-interactive session: pass confirm = false to run"); return nothing)
        print("Continue? [y/N] ")
        lowercase(strip(readline())) in ("y", "yes") || (println("  cancelled"); return nothing)
        asked[] = true
    end
    if renew
        for (file, _, _) in _FILES.water
            _rm_table(joinpath(path, file); force = true)
        end
        pr[:water_format] = WATER_FORMAT
    end
    _write_header(path, sp, pr)
    _load_magemin()
    Base.invokelatest(_generate, sp, path, tables, chunk)
    return path
end


# Interpolation into a SolidRecord
# ======================================================================================================

@inline function _uaxis(x, lo, hi, n) # uniform nodes, clamped
    u = 1 + clamp((x - lo) / (hi - lo), 0.0, 1.0) * (n - 1)
    i = min(floor(Int, u), n - 1)
    return i, u - i
end

@inline function _vaxis(x, v) # sorted nodes, clamped
    F = typeof(zero(x) / oneunit(eltype(v)))
    x <= v[1] && return 1, zero(F)
    x >= v[end] && return length(v) - 1, one(F)
    i = searchsortedlast(v, x)
    return i, (x - v[i]) / (v[i+1] - v[i])
end

_sector(sp::TableSpec, P) = P < sp.sectors[2][1] ? 1 : P < sp.sectors[3][1] ? 2 : 3

"""
    out_of_grid(sp::TableSpec, rec::SolidRecord) -> Bool

Whether the record's (P, T) lies outside the table grid, where the interpolation takes the grid's edge values: the
sb24 sector of its P, and the upper-mantle grid where the buffered records are used.
"""
function out_of_grid(sp::TableSpec, rec::SolidRecord)
    sec = sp.sectors[_sector(sp, rec.P)]
    out = !(sp.sectors[1][1] <= rec.P <= sp.sectors[3][2] && sec[3] <= rec.T <= sec[4])
    deep_weight(rec, sp.cs) < 1 && (out |= !(sp.um[1] <= rec.P <= sp.um[2] && sp.um[3] <= rec.T <= sp.um[4]))
    return out
end

# --- X nodes whose buffered records ran on database db (a contiguous range: the db rule is monotone in X)
function _um_xrange(sp::TableSpec, db::Symbol)
    cs = sp.cs
    on(x) = (cs.um_db === :auto ? (x >= cs.pmbe ? :mbe : :ume) : cs.um_db) === db
    lo = findfirst(on, sp.X)
    lo === nothing && throw(ArgumentError("table set has no buffered records on :$db"))
    return lo, findlast(on, sp.X)::Int
end

# --- One packed buffered record (first array dimension) as a Float64 SVector
Base.@propagate_inbounds _um_col(A, I...) = SVector{N_UMREC,Float64}(ntuple(k -> Float64(A[k, I...]), Val(N_UMREC)))

# --- Buffered records along the activity nodes at Fe³⁺/ΣFe R (UM grid; linear in P, T, X, Ru).
#     X only between nodes of the point's own database: the ume/mbe switch stays sharp, as in live mode
function table_um(ts::TableSet, P, T, db::Symbol, pb, R, ye::NTuple{MAX_EXOTIC,Real} = NOEXO)
    F = float_type(P, T, pb, R, ye..., 1.0)
    return table_um!(Vector{NAMRecord{F}}(undef, length(ts.spec.la)), Matrix{F}(undef, N_UMREC, length(ts.spec.la)), ts,
                     _um_coords(ts.spec, P, T, db, pb, R), _exo_stencil(ts, pb, ye))
end

# --- Same, into buf at the cell c (_um_coords), U the accumulator (field, activity node): each corner's columns
#     read in one pass; every value sums the corners in the order of _um_node. Exotic material (stencil st): the line's
#     corners weighted by its share, then each one-node set's P, T, Ru corners by its weight (they share the UM grid)
function table_um!(buf::Vector{<:NAMRecord}, U::Matrix{F}, ts::TableSet, c, st::ExoStencil = NOSTENCIL) where {F}
    fill!(U, zero(F))
    wl = st.wl
    @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (a, wa) in ((0, 1 - c.tX), (1, c.tX)),
                  (b, wb) in ((0, 1 - c.tT), (1, c.tT)), (d, wd) in ((0, 1 - c.tP), (1, c.tP))
        w = wr * wa * wb * wd * wl
        w > 0 || continue
        q, x, y, z = c.iR + r, c.iX + a, c.iT + b, c.iP + d
        for ia in axes(U, 2), k in axes(U, 1)
            U[k, ia] += w * Float64(ts.um[k, q, ia, x, y, z])
        end
    end
    for m in 1:N_STENCIL
        yj = st.w[m]
        yj > 0 || continue
        E = ts.nodes[st.i[m]].um
        @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (b, wb) in ((0, 1 - c.tT), (1, c.tT)),
                      (d, wd) in ((0, 1 - c.tP), (1, c.tP))
            w = yj * (wr * wb * wd)
            w > 0 || continue
            q, y, z = c.iR + r, c.iT + b, c.iP + d
            for ia in axes(U, 2), k in axes(U, 1)
                U[k, ia] += w * Float64(E[k, q, ia, 1, y, z])
            end
        end
    end
    resize!(buf, size(U, 2))
    for ia in eachindex(buf)
        buf[ia] = unpack_um(SVector{N_UMREC,F}(ntuple(k -> U[k, ia], Val(N_UMREC))))
    end
    return buf
end

# --- The buffered record at the top activity node alone (a_H2O = 1)
table_um_top(ts::TableSet, P, T, db::Symbol, pb, R, ye::NTuple{MAX_EXOTIC,Real} = NOEXO) =
    _um_node(ts, length(ts.spec.la), _um_coords(ts.spec, P, T, db, pb, R), _exo_stencil(ts, pb, ye))

# --- Cell and weights in the UM grid: of (P, T, basalt fraction), and of Fe³⁺/ΣFe on the Ru axis
const UMPoint{F} = NamedTuple{(:iP, :tP, :iT, :tT, :iX, :tX),Tuple{Int,F,Int,F,Int,F}}

function _um_point(sp::TableSpec, P, T, db::Symbol, pb)
    iP, tP = _uaxis(P, sp.um[1], sp.um[2], sp.nP); iT, tT = _uaxis(T, sp.um[3], sp.um[4], sp.nT)
    x0, x1 = _um_xrange(sp, db)
    iX, tX = x0 == x1 ? (x0, zero(pb / 1.0)) : (i = _vaxis(pb, view(sp.X, x0:x1)); (x0 + i[1] - 1, i[2]))
    return UMPoint{float_type(tP, tT, tX)}((iP, tP, iT, tT, iX, tX))
end
_um_Ru(sp::TableSpec, R) = (i = _vaxis(clamp(R, 0.0, 1.0), sp.Ru); (iR = i[1], tR = i[2]))
_um_coords(sp::TableSpec, P, T, db::Symbol, pb, R) = merge(_um_point(sp, P, T, db, pb), _um_Ru(sp, R))

# --- One activity node interpolated at the cell c (exotic stencil st: as table_um!)
function _um_node(ts::TableSet, ia, c, st::ExoStencil = NOSTENCIL)
    v = zero(SVector{N_UMREC,float_type(c.tR, c.tX, c.tT, c.tP, st.wl)})
    wl = st.wl
    @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (a, wa) in ((0, 1 - c.tX), (1, c.tX)),
                  (b, wb) in ((0, 1 - c.tT), (1, c.tT)), (d, wd) in ((0, 1 - c.tP), (1, c.tP))
        w = wr * wa * wb * wd * wl
        w > 0 && (v += w * _um_col(ts.um, c.iR + r, ia, c.iX + a, c.iT + b, c.iP + d))
    end
    for m in 1:N_STENCIL
        yj = st.w[m]
        yj > 0 || continue
        E = ts.nodes[st.i[m]].um
        @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (b, wb) in ((0, 1 - c.tT), (1, c.tT)),
                      (d, wd) in ((0, 1 - c.tP), (1, c.tP))
            w = yj * (wr * wb * wd)
            w > 0 && (v += w * _um_col(E, c.iR + r, ia, 1, c.iT + b, c.iP + d))
        end
    end
    return unpack_um(v)
end


# Exotic slices: the solid's position in the set
# ======================================================================================================

const EXO_TOL = 1e-12                   # fractions below it are no exotic material (and above 1 - EXO_TOL: no line)
const SPAN_TOL = 0.002                  # default largest misfit of a composition from the set (mass-fraction norm)

# --- Weight of the line point in the mixture: 1 without exotic material (the products of the line's corners keep
#     their bits), 0 when the slices make up the whole solid
@inline function _line_weight(ye::NTuple{MAX_EXOTIC,Real})
    s = sum(ye)
    return s == 0 ? one(s) : s >= 1 - EXO_TOL ? zero(s) : 1 - s
end

# --- sb24 weight of a mixture at P: the line's database and each one-node set's, by their weights in the stencil
function _exo_deep_weight(ts::TableSet, db::Symbol, st::ExoStencil, P)
    cs = ts.spec.cs
    w  = st.wl * deep_weight(db, P, cs)
    for m in 1:N_STENCIL
        st.w[m] > 0 && (w += st.w[m] * deep_weight(ts.nodes[st.i[m]].spec.cs.um_db, P, cs))
    end
    return clamp(w, 0.0, 1.0)
end

# --- The stencil at line position x and slice fractions ye (solid_position). Slices without edges: the line point by
#     its share 1 − Y (Y = Σy) and each slice by y_k (bitwise the mix of line and vertices). With edges, slice k's part
#     α_k = y_k / Y of the solid is (1 − Y)·L(x) + Y·E_k, read on its own plane between the rungs around Y: the line
#     (Y = 0), the edge pairs (1 − x)·A(t) + x·B(t) at its levels t (x: share of em1 in the normalised line point),
#     the vertex (Y = 1); each rung's composition is
#     (1 − t)·L(x) + t·E_k, so the mix is exact in composition
function _exo_stencil(ts::TableSet, x, ye::NTuple{MAX_EXOTIC,Real})
    F = float_type(x, ye...)
    _noexo(ye) && return _nostencil(F)
    z = zero(F)
    if !any(ntuple(k -> k <= length(ts.edges) && ye[k] > 0 && !isempty(ts.edges[k].t), Val(MAX_EXOTIC)))
        return ExoStencil{F}(true, _line_weight(ye), ntuple(m -> m <= MAX_EXOTIC && m <= length(ts.exotic) ? m : 0, Val(N_STENCIL)),
                             ntuple(m -> m <= MAX_EXOTIC && m <= length(ts.exotic) ? ye[m] : z, Val(N_STENCIL)))
    end
    Y  = sum(ye)
    Yc = Y >= 1 - EXO_TOL ? one(Y) : Y
    H, B = line_endmembers(ts.spec.cs)                          # the line point normalises H + x (B − H): its share of
    xm = x * sum(B) / ((1 - x) * sum(H) + x * sum(B))           # the normalised em1, the edges' (exact in composition)
    parts = ntuple(k -> _exo_part(ts, k, xm, ye, Y, Yc, z), Val(MAX_EXOTIC))
    i = ntuple(m -> parts[(m - 1) >> 2 + 1][2][(m - 1) & 3 + 1], Val(N_STENCIL))
    w = ntuple(m -> parts[(m - 1) >> 2 + 1][3][(m - 1) & 3 + 1], Val(N_STENCIL))
    return ExoStencil{F}(true, Yc >= 1 ? z : sum(p -> p[1], parts), i, w)
end

# --- Slice k's part: (line weight, 4 node indices, their weights); z: zero of the stencil's number type
@inline function _exo_part(ts::TableSet, k, x, ye, Y, Yc, z)
    (k <= length(ts.edges) && ye[k] > 0) || return z, (0, 0, 0, 0), (z, z, z, z)
    α  = ye[k] / Y
    ed = ts.edges[k]
    n  = length(ed.t)
    n == 0 && return α * (1 - Yc), (k, 0, 0, 0), (α * Yc, z, z, z)
    j  = searchsortedlast(ed.t, Yc)                             # rungs j (0: the line) and j + 1 (n + 1: the vertex)
    lo = j == 0 ? 0.0 : ed.t[j]
    hi = j == n ? 1.0 : ed.t[j+1]
    f  = (Yc - lo) / (hi - lo)
    wb, wt = α * (1 - f), α * f
    i1, w1, i2, w2 = j == 0 ? (0, z, 0, z) : (ed.a[j], wb * (1 - x), ed.b[j], wb * x)
    i3, w3, i4, w4 = j == n ? (k, wt, 0, z) : (ed.a[j+1], wt * (1 - x), ed.b[j+1], wt * x)
    return (j == 0 ? wb : z), (i1, i2, i3, i4), (w1, w2, w3, w4)
end

"""
    solid_position(c::Composition, ts::TableSet) -> (db, p, y)

Where the solid `c` sits in the table set: its fractions `y` in the set's loaded exotic slices (`ts.spec.exotic`
order, a `MAX_EXOTIC` tuple, 0 beyond the loaded slices; sum ≤ 1), and the upper-mantle database `db` and basalt
fraction `p` of the rest on the line. Least squares on the line's end-members and the slices' compositions
(non-negative fractions), exact to rounding for a mixture of them; fractions below `EXO_TOL` count as none. Without
slices, or with no exotic material, the line's own position (bitwise the line's lookup). A composition further than
`ts.span_tol` from the mixture found (material the set does not hold, a basalt fraction outside [0, 1]) throws.
"""
function solid_position(c::Composition{T}, ts::TableSet) where {T}
    cs = ts.spec.cs
    F  = promote_type(Float64, T)                               # Float64, or a dual composition's type
    w  = SVector{N_OXIDES,F}(c.w)
    ye = isempty(ts.exotic) ? _zero_exo(F) : _exotic_fractions(w, ts)
    s  = sum(ye)
    if s == 0                                                   # the line alone
        p, r = basalt_fraction(w, line_endmembers(cs))
        r > ts.span_tol && _span_off(ts, r, p, ye)
        return _um_db(p, cs), p, _zero_exo(F)
    end
    d = _line_rest(w, ts, ye)                                   # w − Σ y_j E_j
    if s >= 1 - EXO_TOL                                         # no line material: its weight is 0
        r = sqrt(sum(abs2, d))
        r > ts.span_tol && _span_off(ts, r, 0.0, ye ./ s)
        return (cs.um_db === :auto ? :ume : cs.um_db), zero(F), ye ./ s
    end
    l = max.(d, 0.0)
    H, B = line_endmembers(cs)
    p, _ = basalt_fraction(l ./ sum(l), (H, B))                 # the line part, normalised
    r = sqrt(sum(abs2, d - (1 - s) * (H + p * (B - H))))        # misfit of the whole mixture
    r > ts.span_tol && _span_off(ts, r, p, ye)
    return _um_db(p, cs), p, ye
end

# --- What the loaded slices leave of w: w − Σ y_j E_j
@inline function _line_rest(w, ts::TableSet, ye)
    d = w
    for j in eachindex(ts.exotic)
        d = d - ye[j] * _slice_comp(ts.exotic[j])
    end
    return d
end

# --- A composition the set cannot represent (misfit r from its closest mixture: basalt fraction p, fractions ye)
@noinline function _span_off(ts::TableSet, r, p, ye)
    r, p, ye = primal(r), primal(p), map(primal, ye)
    sl = ts.spec.exotic
    yt = isempty(sl) ? "" : ", " * join(("$n = $(round(ye[j]; digits = 4))" for (j, n) in enumerate(sl)), ", ")
    throw(ArgumentError(
        "composition lies $(round(r; digits = 4)) from the table set (span_tol = $(ts.span_tol)): closest mixture " *
        "x = $(round(p; digits = 4))$yt of the $(ts.spec.cs.scenario) line" *
        (isempty(sl) ? "" : " and slices $(join(sl, ", "))") * ". A table set takes mixtures of its end-members: " *
        "give (x, y) through table_solid, load or add the slice (add_slices), or use LiveSource for arbitrary oxides"))
end

# --- Composition of a slice (its line is one point)
@inline _slice_comp(e::TableSet) = SVector{N_OXIDES,Float64}(e.spec.cs.em0)

# --- Slice fractions of the mass vector w: least squares w − H ≈ b (B − H) + Σ y_j (E_j − H) over the active slices,
#     the negative ones (below EXO_TOL) dropped and the rest re-solved (an active set; at most nslices + 1 passes).
#     H, B normalised as the compositions are (a normalised line point is then exactly on their line: y = 0).
#     Static matrices only (no allocation); loading checks the columns are independent (_check_slices)
function _exotic_fractions(w::SVector{N_OXIDES,F}, ts::TableSet) where {F<:Real}
    H0, B0 = line_endmembers(ts.spec.cs)
    H, B = H0 / sum(H0), B0 / sum(B0)
    K  = length(ts.exotic)
    z0 = zero(SVector{N_OXIDES,Float64})
    C  = (B - H, ntuple(j -> j <= K ? _slice_comp(ts.exotic[j]) - H : z0, Val(MAX_EXOTIC))...)
    d  = w - H
    act = ntuple(j -> j <= K, Val(MAX_EXOTIC))
    ye  = _zero_exo(F)
    for _ in 0:K
        ye = _exo_take(act, _exo_solve(C, d, act))
        _exo_dropping(act, ye) || break
        act = _exo_keep(act, ye)
    end
    return _exo_final(act, ye)
end

# --- Helpers of the active set (functions of their arguments: closures over the loop's reassigned locals would box)
@inline _exo_take(act, z)      = ntuple(j -> act[j] ? z[j+1] : zero(eltype(z)), Val(MAX_EXOTIC))
@inline _exo_dropping(act, ye) = any(ntuple(j -> act[j] & (ye[j] < EXO_TOL), Val(MAX_EXOTIC)))
@inline _exo_keep(act, ye)     = ntuple(j -> act[j] & (ye[j] >= EXO_TOL), Val(MAX_EXOTIC))
@inline _exo_final(act, ye)    = ntuple(j -> act[j] ? max(ye[j], zero(ye[j])) : zero(ye[j]), Val(MAX_EXOTIC))

# --- Normal equations over the line column and the active slice columns (inactive ones: an identity row, zero),
#     Gaussian elimination with partial pivoting; the work arrays never leave this function (stack, no allocation).
#     The matrix holds the (Float64) compositions only; the right-hand side takes the solid's number type
function _exo_solve(C, d, act)
    M  = MAX_EXOTIC + 1
    on = (true, act...)
    G  = zero(MMatrix{MAX_EXOTIC+1,MAX_EXOTIC+1,Float64}); g = zero(MVector{MAX_EXOTIC+1,eltype(d)})
    @inbounds for a in 1:M
        if on[a]
            g[a] = sum(C[a] .* d)
            for b in 1:M
                G[a, b] = on[b] ? sum(C[a] .* C[b]) : 0.0
            end
        else
            G[a, a] = 1.0
        end
    end
    @inbounds for k in 1:M
        piv = k
        for i in k+1:M
            abs(G[i, k]) > abs(G[piv, k]) && (piv = i)
        end
        if piv != k                                              # rows only: the unknowns keep their columns
            for c in 1:M
                G[k, c], G[piv, c] = G[piv, c], G[k, c]
            end
            g[k], g[piv] = g[piv], g[k]
        end
        for i in k+1:M
            f = G[i, k] / G[k, k]
            for c in k:M
                G[i, c] -= f * G[k, c]
            end
            g[i] -= f * g[k]
        end
    end
    @inbounds for k in M:-1:1
        t = g[k]
        for c in k+1:M
            t -= G[k, c] * g[c]
        end
        g[k] = t / G[k, k]
    end
    return SVector(g)
end

# --- A set's slices must be told apart: each slice's own composition is that slice alone (not on the line, not a mix
#     of the line and the other slices)
function _check_slices(ts::TableSet)
    for (k, e) in enumerate(ts.exotic)
        ye = _exotic_fractions(_slice_comp(e), ts)
        all(j -> abs(ye[j] - (j == k)) < 1e-8, 1:MAX_EXOTIC) ||
            error("exotic slice \"$(ts.spec.exotic[k])\" of $(ts.dir): its composition is (nearly) on the line or a mix ",
                  "of the line and the other slices; the fractions cannot be recovered")
    end
    return ts
end

"""
    solid_record(p::Point, ts::TableSet) -> SolidRecord

The point's record interpolated from a table set: linear in P, T (within the sector) and basalt fraction; the
Fe scan's loads w(R) and metal floor from the point's own solid. Buffered records at `Rsol` (see `um_refresh`).
"""
solid_record(p::Point{F}, ts::TableSet) where {F} = solid_record!(Workspace{_rec_type(F)}(ts.spec), p, ts)

# --- Buffered records at another Fe³⁺/ΣFe (table counterpart of the live rerun)
function um_refresh(rec::SolidRecord, ::Point, R, ts::TableSet)
    isempty(rec.um) && return rec
    Ru = clamp(R, 0.0, 1.0)
    return _with_um(rec, table_um(ts, rec.P, rec.T, rec.db, rec.p, Ru, rec.y), Ru)
end
