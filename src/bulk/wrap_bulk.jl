# Bulk solves: many points per call (CPU threads; GPU batches, launched by the KernelAbstractions extension)
# ======================================================================================================
# ======================================================================================================

include("cpu_threads.jl")
include("gpu_stage.jl")
include("gpu_prepare.jl")
