# Excess-oxygen Mass Balance and Local Equilibrium Model (EMBLEM)
module EMBLEM

# === Dependencies
using StaticArrays

# === Constants
include("constants.jl")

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

# === Solver

# === Exports

end # module EMBLEM
