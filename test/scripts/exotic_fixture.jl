# Synthetic exotic slices for the tests (Emblem and EmblemC): one X column of a table set under an off-line
# composition, so the mixing is tested without MAGEMin.
using Emblem
using Emblem: _slice_spec, _with_exotic, table_arrays, _write_header, _read_header, nodes_sb24, nodes_um, WATER_FORMAT,
              N_OXIDES

# --- Mass fractions (OX order: SiO2 MgO FeO CaO Al2O3 Na2O Cr2O3), off the harzburgite-basalt line
const FAN_T   = [44.5, 1.5, 2.5, 18.0, 32.9, 0.55, 0.05]
const KREEP_T = [50.8, 8.3, 10.6, 9.8, 14.8, 0.96, 0.2]

# --- Synthetic slice `name` of the set at path: the set's X node iX under composition comp (database db), listed
function fake_slice!(path, name, comp, iX, db)
    sp, pr = _read_header(path)
    spe = _slice_spec(sp, name, Tuple(Composition(Emblem.SVector{N_OXIDES,Float64}(comp)).w), db, NaN)
    pe  = joinpath(path, "exotic", name); mkpath(pe)
    xd  = (fe = (2, 2, 2, 0), water = (3, 4, 3), carb = (1,))       # X dimension of each file (0: none)
    for t in (:fe, :water, :carb)
        for (a, b, d) in zip(table_arrays(path, sp, t), table_arrays(pe, spe, t; write = true), getfield(xd, t))
            d == 0 ? copyto!(b, a) : copyto!(b, selectdim(a, d, iX:iX))
        end
    end
    ns, nu = nodes_sb24(spe), nodes_um(spe)
    _write_header(pe, spe, Dict(:fe => ns, :water_deep => ns, :water_um => nu, :carb => ns, :water_format => WATER_FORMAT))
    _write_header(path, _with_exotic(sp, vcat(sp.exotic, name)), pr)
    return pe
end

# --- Synthetic edge slices of slice `name` at levels t: on side s (em0, em1) the mix (1 − t)·line end + t·slice of the
#     tables (exact for a lookup at that line end), stored as built ones
function fake_edges!(path, name, levels; from = "manual")
    sp, _ = _read_header(path)
    ve = joinpath(path, "exotic", name); vs, _ = _read_header(ve)
    xd = (fe = (2, 2, 2, 0), water = (3, 4, 3), carb = (1,))
    for t in levels, s in (0, 1)
        spe = Emblem._edge_spec(sp, vs, name, s, t)
        pe  = joinpath(Emblem._edge_dir(path, name), Emblem._edge_name(s, t)); mkpath(pe)
        iX  = s == 0 ? 1 : length(sp.X)
        for tb in (:fe, :water, :carb)
            for (a, v, b, d) in zip(table_arrays(path, sp, tb), table_arrays(ve, vs, tb), table_arrays(pe, spe, tb; write = true),
                                    getfield(xd, tb))
                d == 0 || !(eltype(b) <: AbstractFloat) ? copyto!(b, v) :
                    (b .= eltype(b).((1 - t) .* Float64.(selectdim(a, d, iX:iX)) .+ t .* Float64.(v)))
            end
        end
        ns, nu = nodes_sb24(spe), nodes_um(spe)
        _write_header(pe, spe, Dict(:fe => ns, :water_deep => ns, :water_um => nu, :carb => ns, :water_format => WATER_FORMAT))
    end
    Emblem._write_edges(path, name, collect(Float64, levels), fill(from, length(levels)), Dict{String,Any}())
    return nothing
end

# --- synthetic_set (synthetic_set.jl) in dir with a carbonate table without buffer (NaN), two slices, edges on one
function exotic_source(dir)
    synthetic_set(dir); path = joinpath(dir, "bulk"); sp, pr = _read_header(path)
    table_arrays(path, sp, :carb; write = true)[1] .= NaN
    _write_header(path, sp, merge(pr, Dict(:carb => nodes_sb24(sp))))
    fake_slice!(path, "crustx", FAN_T, 2, :ume); fake_slice!(path, "kreepx", KREEP_T, 3, :mbe)
    fake_edges!(path, "crustx", (0.3, 0.7))
    return TableSource("bulk"; dir, exotic = :all)
end

# --- synthetic_points with exotic solids (and some crustx melt) of src; every sixth point on the line
function exotic_points(n, src)
    ys = ((0.0, 0.0), (0.3, 0.0), (0.2, 0.25), (0.0, 1.0), (1.0, 0.0), (0.05, 0.05))
    return map(enumerate(first(synthetic_points(n)))) do (k, p)
        y = ys[mod1(k, 6)]
        Point(P = p.P, T = p.T, phi = p.phi, Oex = p.Oex, C = p.C, H = p.H, solid = table_solid(k / n, y, src),
              melt = table_solid(1.0, (y[1] / 2, 0.0), src))
    end
end
