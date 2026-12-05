# Live mode: one point → MAGEMin records → curves → solver, with the water capacity taken at the solution's Fe³⁺/ΣFe. 
# MAGEMin_C is a weak dependency, loaded on the first live call.
# ======================================================================================================
# ======================================================================================================


# MAGEMin loading
# ======================================================================================================

const MAGEMIN_ID = Base.PkgId(Base.UUID("e5d170eb-415a-4524-987b-12f1bce1ddab"), "MAGEMin_C")

# --- Load MAGEMin_C (and so the extension) if it is installed but not loaded yet
function _load_magemin()
    Base.get_extension(@__MODULE__, :EmblemMAGEMinExt) === nothing || return nothing
    try
        Base.require(MAGEMIN_ID)
    catch err
        err isa ArgumentError || rethrow()
        error("live solid curves need MAGEMin_C: install it with `] add MAGEMin_C` (≥ 2.4)")
    end
    Base.get_extension(@__MODULE__, :EmblemMAGEMinExt) === nothing &&
        error("MAGEMin_C loaded but the EMBLEM extension did not: check the MAGEMin_C version (≥ 2.4)")
    return nothing
end

# --- Implemented by the extension
function _solid_record end
function _um_records end


# Records
# ======================================================================================================

"""
    um_database(c::Composition, cs::CurveSettings) -> (db, p)

Upper-mantle database for the solid `c` (`:ume` or `:mbe`) and its basalt fraction `p` on the line of `cs`.
"""
function um_database(c::Composition, cs::CurveSettings)
    p, res = basalt_fraction(c, line_endmembers(cs))
    res > 0.05 && Base.invokelatest(_warn_off_line, res)   # barrier: logging is not type-stable (Julia ≥ 1.13)
    return _um_db(p, cs), p
end

# --- Upper-mantle database at basalt fraction p of the line of cs
function _um_db(p, cs::CurveSettings)
    db = cs.um_db === :auto ? (p >= cs.pmbe ? :mbe : :ume) : cs.um_db
    db in (:ume, :mbe) || throw(ArgumentError("um_db must be :auto, :ume or :mbe, got :$(cs.um_db)"))
    return db
end

@noinline _warn_off_line(res) =
    @warn "Solid composition lies $(round(res; digits = 3)) off the harzburgite-basalt line; " *
          "the upper-mantle database is picked on its projection" maxlog = 1

"""
    solid_record(p::Point, cs = CurveSettings()) -> SolidRecord

MAGEMin records of the point's solid at (P, T): the sb24 Fe scan with its assemblages and, where the
upper-mantle database applies, the buffered runs at Fe³⁺/ΣFe `cs.Rsol`. Loads MAGEMin_C if needed.
"""
function solid_record(p::Point, cs::CurveSettings = CurveSettings())
    p.phi < 1 || throw(ArgumentError("no solid (phi = 1): nothing to compute"))
    _load_magemin()
    return Base.invokelatest(_solid_record, p, cs)
end

# --- The same record with the buffered runs redone at Fe³⁺/ΣFe R (no-op where they are not used)
function um_refresh(rec::SolidRecord, p::Point, R, cs::CurveSettings)
    isempty(rec.um) && return rec
    Ru = clamp(R, 0.0, 1.0)                                    # ume and mbe hold no metal
    um = Base.invokelatest(_um_records, p, rec.db, rec.p, Ru, cs)
    return SolidRecord(rec.P, rec.T, rec.scan, rec.deepR, rec.deep, rec.db, rec.p, rec.la, um, Ru)
end


# Solve
# ======================================================================================================

"""
    solve_live(p::Point, s = Settings(), cs = CurveSettings(), dev = CPUDevice())

Live MAGEMin curves for the point, then `solve_fO2`. With `cs.R_consistent`, the water curve is rebuilt at the
solid's Fe³⁺/ΣFe at the root and the point re-solved until it settles. Returns the `solve_fO2` output plus
`curves`, `record` and the final `R`.
"""
solve_live(p::Point, s::Settings = Settings(), cs::CurveSettings = CurveSettings(), dev::Device = CPUDevice()) =
    solve_point(p, LiveSource(cs), s, dev)
