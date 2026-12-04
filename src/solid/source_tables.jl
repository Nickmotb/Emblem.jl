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
end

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
                "um" => collect(sp.um),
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
                   Float64.(d["R"]), Float64.(d["Rw"]), Float64.(d["la"]), Float64.(d["Ru"]), Tuple(Float64.(d["um"])), cs)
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

function unpack_deep(v)
    W  = SVector{N_NAM,Float64}(ntuple(i -> v[i], Val(N_NAM)))
    Wm = SVector{N_NAM,Float64}(ntuple(i -> v[N_NAM+i], Val(N_NAM)))
    k  = 2N_NAM
    pv, ppv = W[NAM_SLOT.pv], W[NAM_SLOT.ppv]
    return NAMRecord(W, Wm, pv > 0 ? v[k+1] / pv : 0.0, ppv > 0 ? v[k+2] / ppv : 0.0, ppv > 0 ? v[k+3] / ppv : 0.0,
                     v[k+4], v[k+5], v[k+6], v[k+7])
end

pack_um(r::NAMRecord) = SVector{N_UMREC,Float32}(r.W..., r.hyd)
unpack_um(v) = NAMRecord(SVector{N_NAM,Float64}(ntuple(i -> v[i], Val(N_NAM))), zero(SVector{N_NAM,Float64}), 0.0,
                         0.0, 0.0, v[N_NAM+1], 0.0, 0.0, 0.0)


# Set management
# ======================================================================================================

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
end
TableSet(dir, spec, f, metal, qfm, deep, um) = TableSet(dir, spec, f, metal, qfm, deep, um, Array{Float64,4}(undef, 0, 0, 0, 0))

"""
    load_tables(tag; dir = GEN_DIR) -> TableSet

Load a complete table set from `dir/tag`.
"""
function load_tables(tag; dir::AbstractString = GEN_DIR)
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
    return TableSet(path, sp, f, metal, qfm, deep, um, emog)
end

"""
    list_tables(; dir = GEN_DIR) -> TableList

Table sets in `dir`: axes, tables, completeness and size on disk. Shown as a table; `sets[i]` gives one set's
fields (`tag`, `scenario`, `nP`, `nT`, `nX`, `nR`, `nRw`, `na`, `nRu`, `fe`, `water`, `size`).
"""
function list_tables(; dir::AbstractString = GEN_DIR)
    out = TableList(String(dir), NamedTuple[])
    isdir(dir) || return out
    for tag in sort(readdir(dir))
        path = joinpath(dir, tag)
        isfile(joinpath(path, "set.toml")) || continue
        sp, pr = _read_header(path)
        size = sum(filesize(joinpath(path, f)) for f in readdir(path); init = 0)
        st(n, tot) = n == tot ? "complete" : n == 0 ? "absent" : "$(round(100n / tot; digits = 1)) %"
        push!(out.sets, (tag = tag, scenario = sp.cs.scenario, nP = sp.nP, nT = sp.nT, nX = length(sp.X), nR = length(sp.R), nRw = length(sp.Rw),
                         na = length(sp.la), nRu = length(sp.Ru), fe = st(get(pr, :fe, 0), nodes_sb24(sp)),
                         water = pr[:water_format] != WATER_FORMAT ? "old layout" :
                                 st(min(get(pr, :water_deep, 0), nodes_sb24(sp)) + get(pr, :water_um, 0),
                                    nodes_sb24(sp) + nodes_um(sp)), carb = st(get(pr, :carb, 0), nodes_sb24(sp)),
                         size = _human(size)))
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
    head = ("set", "line", "P×T per sector", "X", "R", "Rw", "a", "Ru", "fe", "water", "carb", "size")
    rows = [(r.tag, r.scenario, "$(r.nP)×$(r.nT)", r.nX, r.nR, r.nRw, r.na, r.nRu, r.fe, r.water, r.carb, r.size) for r in l.sets]
    w = [maximum(length ∘ string, (h, (r[k] for r in rows)...)) for (k, h) in enumerate(head)]
    line(c) = join((k == length(c) ? lpad(string(x), w[k]) : rpad(string(x), w[k]) for (k, x) in enumerate(c)), "  ")
    println(io, "Table sets in ", Base.contractuser(l.dir))
    println(io, "  ", line(head))
    for (i, r) in enumerate(rows)
        print(io, "  ", line(r)); i < length(rows) && println(io)
    end
end

"""
    clear_tables(tag = :all; tables = :all, dir = GEN_DIR, io = stdout)

Delete table sets (or only some of their tables, `tables = :fe`, `:water` or `:carb`) from `dir`; `gen/.gitignore`
stays.
What was removed is reported to `io` (`devnull` for none).
"""
function clear_tables(tag = :all; tables = :all, dir::AbstractString = GEN_DIR, io::IO = stdout)
    tags = tag === :all ? [t for t in readdir(dir) if isfile(joinpath(dir, t, "set.toml"))] : [string(tag)]
    names = tables === :all ? TABLE_NAMES : Tuple(tables isa Symbol ? (tables,) : tables)
    all(n -> n in TABLE_NAMES, names) || throw(ArgumentError("tables must be :all or among $TABLE_NAMES"))
    for t in tags
        path = joinpath(dir, t)
        isfile(joinpath(path, "set.toml")) || (@warn "no table set \"$t\" in $dir"; continue)
        if all(in(names), TABLE_NAMES)
            _rm_table(path; recursive = true)
            println(io, "removed set \"$t\"")
            continue
        end
        sp, pr = _read_header(path)
        for n in names, (file, _, _) in getfield(_FILES, n)
            _rm_table(joinpath(path, file); force = true)
        end
        :fe in names && (pr[:fe] = 0)
        :water in names && (pr[:water_deep] = 0; pr[:water_um] = 0; pr[:water_format] = WATER_FORMAT)
        :carb in names && (pr[:carb] = 0)
        _write_header(path, sp, pr)
        println(io, "removed $(join(names, ", ")) from set \"$t\"")
    end
    return nothing
end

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
"""
function generate_tables(; res = :default, endmembers = nothing, name = nothing, hydrous = nothing, dhms = nothing,
                           fe = (;), water = (;), tables = TABLE_NAMES, tag = nothing, dir::AbstractString = GEN_DIR,
                           resume::Bool = true, confirm::Bool = true, chunk::Integer = 50_000, sectors = TABLE_SECTORS,
                           cs::CurveSettings = CurveSettings())
    tables = Tuple(tables isa Symbol ? (tables,) : tables)
    all(n -> n in TABLE_NAMES, tables) || throw(ArgumentError("tables must be among $TABLE_NAMES"))
    chunk > 0 || throw(ArgumentError("chunk must be positive"))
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
        sp = table_spec(res; fe, water, sectors, cs)
        resume && (pr = pr0)
        wf0 = pr0[:water_format]
    end
    stale = wf0 != WATER_FORMAT
    renew = stale && :water in tables
    if renew                                                                # rebuilt from scratch (files replaced)
        pr[:water_deep] = 0; pr[:water_um] = 0
    elseif stale
        pr[:water_format] = wf0                                             # untouched: keep their layout
    end
    # Remaining work and sizes
    ns, nu = nodes_sb24(sp), nodes_um(sp)
    todo_fe = :fe in tables ? ns - pr[:fe] : 0
    todo_wd = :water in tables ? ns - pr[:water_deep] : 0
    todo_wu = :water in tables ? nu - pr[:water_um] : 0
    todo_c  = :carb in tables ? ns - get(pr, :carb, 0) : 0
    sb_nodes = max(todo_fe, todo_wd)
    runs_sb, runs_um = sb_nodes * length(sp.R) + todo_c, todo_wu * length(sp.la) * length(sp.Ru) + todo_c
    sz   = table_sizes(sp)
    need = sum(name in tables ? sum(isfile(joinpath(path, f)) && !(renew && name === :water) ? 0 :
                                    prod(getfield(_dims(sp), k)) * sizeof(T)
                                    for (f, T, k) in getfield(_FILES, name)) : 0 for name in TABLE_NAMES)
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
    println("  disk   : $(_human(need)) new, $(_human(free)) free")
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
    x <= v[1] && return 1, 0.0
    x >= v[end] && return length(v) - 1, 1.0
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
    deep_weight(rec.db, rec.P, sp.cs) < 1 && (out |= !(sp.um[1] <= rec.P <= sp.um[2] && sp.um[3] <= rec.T <= sp.um[4]))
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
table_um(ts::TableSet, P, T, db::Symbol, pb, R) =
    table_um!(Vector{NAMRecord}(undef, length(ts.spec.la)), Matrix{Float64}(undef, N_UMREC, length(ts.spec.la)), ts,
              _um_coords(ts.spec, P, T, db, pb, R))

# --- Same, into buf at the cell c (_um_coords), U the accumulator (field, activity node): each corner's columns
#     read in one pass; every value sums the corners in the order of _um_node
function table_um!(buf::Vector{NAMRecord}, U::Matrix{Float64}, ts::TableSet, c)
    fill!(U, 0.0)
    @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (a, wa) in ((0, 1 - c.tX), (1, c.tX)),
                  (b, wb) in ((0, 1 - c.tT), (1, c.tT)), (d, wd) in ((0, 1 - c.tP), (1, c.tP))
        w = wr * wa * wb * wd
        w > 0 || continue
        q, x, y, z = c.iR + r, c.iX + a, c.iT + b, c.iP + d
        for ia in axes(U, 2), k in axes(U, 1)
            U[k, ia] += w * Float64(ts.um[k, q, ia, x, y, z])
        end
    end
    resize!(buf, size(U, 2))
    for ia in eachindex(buf)
        buf[ia] = unpack_um(SVector{N_UMREC,Float64}(ntuple(k -> U[k, ia], Val(N_UMREC))))
    end
    return buf
end

# --- The buffered record at the top activity node alone (a_H2O = 1)
table_um_top(ts::TableSet, P, T, db::Symbol, pb, R) = _um_node(ts, length(ts.spec.la), _um_coords(ts.spec, P, T, db, pb, R))

# --- Cell and weights in the UM grid: of (P, T, basalt fraction), and of Fe³⁺/ΣFe on the Ru axis
const UMPoint = NamedTuple{(:iP, :tP, :iT, :tT, :iX, :tX),Tuple{Int,Float64,Int,Float64,Int,Float64}}

function _um_point(sp::TableSpec, P, T, db::Symbol, pb)
    iP, tP = _uaxis(P, sp.um[1], sp.um[2], sp.nP); iT, tT = _uaxis(T, sp.um[3], sp.um[4], sp.nT)
    x0, x1 = _um_xrange(sp, db)
    iX, tX = x0 == x1 ? (x0, 0.0) : (i = _vaxis(pb, view(sp.X, x0:x1)); (x0 + i[1] - 1, i[2]))
    return UMPoint((iP, tP, iT, tT, iX, tX))
end
_um_Ru(sp::TableSpec, R) = (i = _vaxis(clamp(R, 0.0, 1.0), sp.Ru); (iR = i[1], tR = i[2]))
_um_coords(sp::TableSpec, P, T, db::Symbol, pb, R) = merge(_um_point(sp, P, T, db, pb), _um_Ru(sp, R))

# --- One activity node interpolated at the cell c
function _um_node(ts::TableSet, ia, c)
    v = zero(SVector{N_UMREC,Float64})
    @inbounds for (r, wr) in ((0, 1 - c.tR), (1, c.tR)), (a, wa) in ((0, 1 - c.tX), (1, c.tX)),
                  (b, wb) in ((0, 1 - c.tT), (1, c.tT)), (d, wd) in ((0, 1 - c.tP), (1, c.tP))
        w = wr * wa * wb * wd
        w > 0 && (v += w * _um_col(ts.um, c.iR + r, ia, c.iX + a, c.iT + b, c.iP + d))
    end
    return unpack_um(v)
end

"""
    solid_record(p::Point, ts::TableSet) -> SolidRecord

The point's record interpolated from a table set: linear in P, T (within the sector) and basalt fraction; the
Fe scan's loads w(R) and metal floor from the point's own solid. Buffered records at `Rsol` (see `um_refresh`).
"""
solid_record(p::Point, ts::TableSet) = solid_record!(Workspace(ts.spec), p, ts)

# --- Buffered records at another Fe³⁺/ΣFe (table counterpart of the live rerun)
function um_refresh(rec::SolidRecord, p::Point, R, ts::TableSet)
    isempty(rec.um) && return rec
    Ru = clamp(R, 0.0, 1.0)
    return SolidRecord(rec.P, rec.T, rec.scan, rec.deepR, rec.deep, rec.db, rec.p, rec.la,
                       table_um(ts, rec.P, rec.T, rec.db, rec.p, Ru), Ru)
end
