# Solid curves: water laws and fits, compositions, MAGEMin records, curve assembly, live and table sources
# ======================================================================================================
# ======================================================================================================

include("bulk_composition.jl")

# --- Water laws (pure-water EoS: eos/pure_ps94.jl), some fitted at precompile
include("NAMfits/levenberg_marquardt.jl")
include("water_msh_ko06.jl")
include("NAMfits/wrap_NAMfits.jl")
include("water_nam_laws.jl")

# --- Records and curves
include("magemin_records.jl")
include("curve_assembly.jl")

# --- Sources: live MAGEMin, tables, the point solve, table-mode workspace
include("source_live.jl")
include("source_tables.jl")
include("point_solve.jl")
include("source_tables_workspace.jl")
