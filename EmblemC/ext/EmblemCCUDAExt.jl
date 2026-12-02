# CUDA adapter of libemblem's GPU branch (EmblemC/src/gpu.jl): loaded with CUDA, sets the hook.
module EmblemCCUDAExt

using EmblemC, CUDA

struct CUDAAdapter <: EmblemC.GPUAdapter end

EmblemC.gpu_backend(::CUDAAdapter)    = CUDABackend()
EmblemC.gpu_functional(::CUDAAdapter) = CUDA.functional()
EmblemC.gpu_ndevices(::CUDAAdapter)   = length(CUDA.devices())
EmblemC.gpu_float64(::CUDAAdapter)    = true
EmblemC.gpu_memory(::CUDAAdapter, id) = CUDA.device!(() -> (CUDA.free_memory(), CUDA.total_memory()), id - 1)

function __init__()
    EmblemC.GPU_HOOK[] === nothing && (EmblemC.GPU_HOOK[] = CUDAAdapter())
end

end # module
