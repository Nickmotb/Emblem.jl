# Excess-oxygen Mass Balance and Local Equilibrium Model (EMBLEM)
module Emblem

# === Dependencies
using StaticArrays
import Adapt, ForwardDiff
import Mmap, TOML

# === Constants
include("constants.jl")
include("utils.jl")

# === Types
include("types.jl")

# === Physics
include("eos/wrap_eos.jl")
include("thermo/wrap_thermo.jl")
include("solid/NAMfits/levenberg_marquardt.jl")     # fits run at precompile: melt carbon (terms), NAM and DHMS (solid)
include("terms/wrap_terms.jl")

# === Solver
include("solver/wrap_solver.jl")

# === Solid curves
include("solid/wrap_solid.jl")

# === Outputs and bulk solves
include("outputs.jl")
include("report.jl")
include("bulk/wrap_bulk.jl")

# === Public API
export solve_point, solve_at_fO2, solve_points, solve_points!, water_capacity, NAMModes, exotic_names, solid_position, delta_IW, delta_IW!, PointState, outputs, report, Point, Composition, Settings, LiveSource,
       TableSource, CurveSettings, CPUDevice, GPUDevice, Fix, select_outputs,
       list_tables, generate_tables, clear_tables, add_slices, remove_slice, add_edges, remove_edges, scout_edges, table_solid, HARZBURGITE, BASALT, EXOTIC_PRESETS,
       Status, NOT_SOLVED, CONVERGED, BRACKET_FAILED, MAXITER_REACHED, CLOSURE_FAILED, DEFERRED, OVER_BUDGET,
       UNDER_BUDGET, C_UNDERSATURATED, INVALID_INPUT

# === Precompile workload (last: everything above defined)
include("precompile.jl")

# === Per-thread state of the joined melt, sized to this session's threads
__init__() = _jm_init!()

end # module Emblem
