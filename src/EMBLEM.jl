# Excess-oxygen Mass Balance and Local Equilibrium Model (EMBLEM)
module EMBLEM

# === Dependencies
using StaticArrays
import ForwardDiff
import Mmap, TOML

# === Constants
include("constants.jl")
include("utils.jl")

# === Types
include("types.jl")

# === Equations of state
include("eos/zd09.jl")
include("eos/deng20.jl")

# === Thermodynamics
include("thermo/gibbs.jl")
include("thermo/equilibria.jl")
include("thermo/slb.jl")

# === Oxygen-balance terms
include("terms/iron.jl")
include("terms/carbon.jl")
include("terms/hydrogen.jl")

# === Solver
include("solver/inner.jl")
include("solver/outer.jl")

# === Solid curves
include("solid/eos_h2o.jl")
include("solid/msh.jl")
include("NAMfits/NAMfits.jl")
include("solid/water_laws.jl")
include("solid/bulk.jl")
include("solid/records.jl")
include("solid/curves.jl")
include("solid/live.jl")
include("solid/tables.jl")
include("solid/source.jl")

# === Outputs
include("outputs.jl")

# === Public API
export solve_point, outputs, Point, Composition, Settings, LiveSource, TableSource

# === Exports

end # module EMBLEM
