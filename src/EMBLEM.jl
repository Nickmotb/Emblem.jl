# Excess-oxygen Mass Balance and Local Equilibrium Model (EMBLEM)
module EMBLEM

# === Dependencies
using StaticArrays
import ForwardDiff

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

# === Oxygen-balance terms
include("terms/iron.jl")
include("terms/carbon.jl")
include("terms/hydrogen.jl")

# === Solver
include("solver/inner.jl")
include("solver/outer.jl")

# === Exports

end # module EMBLEM
