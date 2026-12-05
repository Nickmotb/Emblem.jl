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
export solve_point, solve_at_fO2, solve_points, solve_points!, water_capacity, delta_IW, delta_IW!, PointState, outputs, report, Point, Composition, Settings, LiveSource,
       TableSource, CurveSettings, CPUDevice, GPUDevice, Fix, select_outputs,
       list_tables, generate_tables, clear_tables, table_solid, HARZBURGITE, BASALT, list_tables, generate_tables, select_outputs, table_solid, HARZBURGITE, BASALT,
       Status, NOT_SOLVED, CONVERGED, BRACKET_FAILED, MAXITER_REACHED, CLOSURE_FAILED, DEFERRED, OVER_BUDGET,
       UNDER_BUDGET, C_UNDERSATURATED, INVALID_INPUT

# === Precompile workload (last: everything above defined)
include("precompile.jl")

end # module Emblem
