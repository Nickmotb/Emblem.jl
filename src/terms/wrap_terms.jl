# Oxygen-balance terms: iron, carbon and hydrogen demand laws of solid and melt
# ======================================================================================================
# ======================================================================================================

include("iron.jl")
include("melt_carbon_fit.jl")
include("carbon.jl")
include("hydrogen.jl")
include("melt_water.jl")             # the water law (merging table built at precompile)
include("melt_joined.jl")            # one melt: silicate + carbonate + water
