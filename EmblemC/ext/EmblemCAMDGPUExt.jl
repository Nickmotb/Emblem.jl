# AMDGPU (ROCm) adapter of libemblem's GPU branch (EmblemC/src/gpu.jl): loaded with AMDGPU, sets the hook.
module EmblemCAMDGPUExt

using EmblemC, AMDGPU

struct ROCAdapter <: EmblemC.GPUAdapter end

EmblemC.gpu_backend(::ROCAdapter)    = ROCBackend()
EmblemC.gpu_functional(::ROCAdapter) = AMDGPU.functional()
EmblemC.gpu_ndevices(::ROCAdapter)   = length(AMDGPU.devices())
EmblemC.gpu_float64(::ROCAdapter)    = true

function EmblemC.gpu_memory(::ROCAdapter, id)
    prev = AMDGPU.device()
    AMDGPU.device!(AMDGPU.devices()[id])
    try
        free, total = AMDGPU.HIP.memory_info()
        return (Int(free), Int(total))
    finally
        AMDGPU.device!(prev)
    end
end

function __init__()
    EmblemC.GPU_HOOK[] === nothing && (EmblemC.GPU_HOOK[] = ROCAdapter())
end

end # module
