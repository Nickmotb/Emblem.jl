# Solver: inner C-H-fluid closure at a trial fO2, joint Newton with fO2, outer fO2 root
# ======================================================================================================
# ======================================================================================================

include("inner_closure.jl")
include("joint.jl")
include("outer_fO2.jl")
