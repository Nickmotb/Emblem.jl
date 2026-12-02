# Metal adapter of libemblem's GPU branch (EmblemC/src/gpu.jl): loaded with Metal, sets the hook. Metal has no
# Float64: the GPU runs Float32 whatever precision is asked (emblem_device_info reports it).
module EmblemCMetalExt

using EmblemC, Metal

struct MetalAdapter <: EmblemC.GPUAdapter end

EmblemC.gpu_backend(::MetalAdapter)    = MetalBackend()
EmblemC.gpu_functional(::MetalAdapter) = Metal.functional()
EmblemC.gpu_ndevices(::MetalAdapter)   = length(Metal.devices())
EmblemC.gpu_float64(::MetalAdapter)    = false

# --- Unified memory: the working set Metal recommends, less what is already allocated on the device
function EmblemC.gpu_memory(::MetalAdapter, id)
    d = Metal.devices()[id]
    total = Int(d.recommendedMaxWorkingSetSize)
    return (max(total - Int(d.currentAllocatedSize), 0), total)
end

function __init__()
    EmblemC.GPU_HOOK[] === nothing && (EmblemC.GPU_HOOK[] = MetalAdapter())
end

end # module
