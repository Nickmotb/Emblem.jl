# Equations of state: pure H2O and CO2 (Pitzer & Sterner 1994; Brodholt & Wood 1993 water), C-O-H fluid (ZD09
# mixing on the pure-species references), melt Fe³⁺/Fe²⁺ volume term (Deng 2020)
# ======================================================================================================
# ======================================================================================================

include("pure_ps94.jl")
include("fluid_zd09.jl")
include("fluid_pure.jl")
include("melt_deng20.jl")
