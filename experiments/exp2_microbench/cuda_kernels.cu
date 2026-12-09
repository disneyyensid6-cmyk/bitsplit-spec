// Bare-metal CUDA sm_75 V3 kernels for Zero-PCIe BitSplit-Spec (Experiment 2)
// V3 Upgrades over V2:
//   - Fused multi-expert MoE kernels (gpu_moe_gate_up_fused_q8, gpu_moe_down_fused_q8):
//     1 launch for ALL 16 gate+up matrices, 1 launch for ALL 8 down matrices (80 vs 960 launches!)
//   - Variable-token-per-expert fused MoE kernels (gpu_moe_gate_up_var_q8, gpu_moe_down_var_q8)
//     for realistic Zipf expert-union routing (e.g. K=4 -> E_unique=18, sum(k_e)=32 pairs!)
//   - Fused single-pass warp-shuffle FWHT-64 + Q8_0 quantize (gpu_fwht64_quantize_q8)
//   - CUDA Graph capture & replay API (1 host launch for entire 40-layer MoE GPU Draft!)
//   - Explicit WDDM command-buffer kick (gpu_stream_flush via cudaStreamQuery) for >85% GPU+CPU overlap!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#define EXPORT extern "C" __declspec(dllexport)

static inline int check_cuda(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s: %s (%d)\n", ctx, cudaGetErrorString(err), (int)err);
        return (int)err;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Device info, memory, streams, events, WDDM flush, CUDA Graphs
// -----------------------------------------------------------------------------
struct GpuDeviceInfo {
    char name[256];
    int sm_count;
    int major;
    int minor;
    uint64_t total_global_mem;
    int mem_bus_width_bits;
    int mem_clock_khz;
    int core_clock_khz;
};

EXPORT int gpu_get_device_info(GpuDeviceInfo* out_info) {
    if (!out_info) return -1;
    int dev = 0;
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return check_cuda(err, "cudaGetDeviceProperties");

    snprintf(out_info->name, sizeof(out_info->name), "%s", prop.name);
    out_info->sm_count = prop.multiProcessorCount;
    out_info->major = prop.major;
    out_info->minor = prop.minor;
    out_info->total_global_mem = (uint64_t)prop.totalGlobalMem;
    out_info->mem_bus_width_bits = prop.memoryBusWidth;

    int mem_clk = 0;
    int core_clk = 0;
    cudaDeviceGetAttribute(&mem_clk, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&core_clk, cudaDevAttrClockRate, dev);
    out_info->mem_clock_khz = mem_clk;
    out_info->core_clock_khz = core_clk;
    return 0;
}

EXPORT void* gpu_alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaHostAlloc");
        return nullptr;
    }
    return ptr;
}

EXPORT int gpu_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return check_cuda(cudaFreeHost(ptr), "cudaFreeHost");
}

EXPORT int gpu_alloc_mapped(size_t bytes, void** host_out, void** dev_out) {
    void* h_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        return check_cuda(err, "cudaHostAlloc(Mapped)");
    }
    void* d_ptr = nullptr;
    err = cudaHostGetDevicePointer(&d_ptr, h_ptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(h_ptr);
        return check_cuda(err, "cudaHostGetDevicePointer");
    }
    *host_out = h_ptr;
    *dev_out = d_ptr;
    return 0;
}

EXPORT int gpu_free_mapped(void* host_ptr) {
    if (!host_ptr) return 0;
    return check_cuda(cudaFreeHost(host_ptr), "cudaFreeHost(Mapped)");
}

EXPORT void* gpu_malloc(size_t bytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaMalloc");
        return nullptr;
    }
    return ptr;
}

EXPORT int gpu_free(void* ptr) {
    if (!ptr) return 0;
    return check_cuda(cudaFree(ptr), "cudaFree");
}

EXPORT int gpu_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    return check_cuda(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

EXPORT int gpu_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    return check_cuda(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

EXPORT int gpu_memcpy_h2d_async(void* dst_dev, const void* src_pinned, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemcpyAsync(dst_dev, src_pinned, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream_ptr), "cudaMemcpyAsync H2D");
}

EXPORT int gpu_memcpy_d2h_async(void* dst_pinned, const void* src_dev, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemcpyAsync(dst_pinned, src_dev, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream_ptr), "cudaMemcpyAsync D2H");
}

EXPORT void* gpu_stream_create() {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaStreamCreateWithFlags");
        return nullptr;
    }
    return (void*)s;
}

EXPORT int gpu_stream_destroy(void* stream_ptr) {
    if (!stream_ptr) return 0;
    return check_cuda(cudaStreamDestroy((cudaStream_t)stream_ptr), "cudaStreamDestroy");
}

EXPORT int gpu_stream_sync(void* stream_ptr) {
    return check_cuda(cudaStreamSynchronize((cudaStream_t)stream_ptr), "cudaStreamSynchronize");
}

// Non-blocking WDDM command-buffer kick: forces queued launches onto hardware ring immediately!
EXPORT int gpu_stream_flush(void* stream_ptr) {
    cudaError_t err = cudaStreamQuery((cudaStream_t)stream_ptr);
    if (err == cudaSuccess || err == cudaErrorNotReady) {
        return 0;
    }
    return check_cuda(err, "cudaStreamQuery flush");
}

EXPORT int gpu_stream_wait_event(void* stream_ptr, void* ev_ptr) {
    return check_cuda(cudaStreamWaitEvent((cudaStream_t)stream_ptr, (cudaEvent_t)ev_ptr, 0), "cudaStreamWaitEvent");
}

EXPORT int gpu_device_sync() {
    return check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

EXPORT void* gpu_event_create() {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaEventCreateWithFlags");
        return nullptr;
    }
    return (void*)ev;
}

EXPORT int gpu_event_destroy(void* ev_ptr) {
    if (!ev_ptr) return 0;
    return check_cuda(cudaEventDestroy((cudaEvent_t)ev_ptr), "cudaEventDestroy");
}

EXPORT int gpu_event_record(void* ev_ptr, void* stream_ptr) {
    return check_cuda(cudaEventRecord((cudaEvent_t)ev_ptr, (cudaStream_t)stream_ptr), "cudaEventRecord");
}

EXPORT int gpu_event_sync(void* ev_ptr) {
    return check_cuda(cudaEventSynchronize((cudaEvent_t)ev_ptr), "cudaEventSynchronize");
}

// Returns 1 if ready, 0 if not ready, -1 on error
EXPORT int gpu_event_query(void* ev_ptr) {
    cudaError_t err = cudaEventQuery((cudaEvent_t)ev_ptr);
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    check_cuda(err, "cudaEventQuery");
    return -1;
}

// CUDA Graph Capture & Replay
EXPORT int gpu_graph_begin_capture(void* stream_ptr) {
    return check_cuda(
        cudaStreamBeginCapture((cudaStream_t)stream_ptr, cudaStreamCaptureModeThreadLocal),
        "cudaStreamBeginCapture"
    );
}

EXPORT void* gpu_graph_end_capture(void* stream_ptr) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream_ptr, &graph);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaStreamEndCapture");
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaGraphInstantiate");
        return nullptr;
    }
    return (void*)exec;
}

EXPORT int gpu_graph_launch(void* graph_exec, void* stream_ptr) {
    return check_cuda(cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream_ptr), "cudaGraphLaunch");
}

EXPORT int gpu_graph_destroy(void* graph_exec) {
    if (!graph_exec) return 0;
    return check_cuda(cudaGraphExecDestroy((cudaGraphExec_t)graph_exec), "cudaGraphExecDestroy");
}

// -----------------------------------------------------------------------------
// Kernel 0A: Group-64 Q8_0 Activation Quantizer (FP32 -> int8 + s_x + sum_x)
// -----------------------------------------------------------------------------
constexpr int Q8_WARPS_PER_BLOCK = 4;

__global__ void __launch_bounds__(Q8_WARPS_PER_BLOCK * 32)
quantize_x_q8_kernel(
    const float* __restrict__ X_f32,
    int8_t* __restrict__ Xq8,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sumx_out,
    int total_groups
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_idx = blockIdx.x * Q8_WARPS_PER_BLOCK + warp_id;
    if (grp_idx >= total_groups) return;

    const float* x_base = X_f32 + (size_t)grp_idx * 64;
    const float a = x_base[lane];
    const float b = x_base[lane + 32];

    float amax = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float sx = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
    int qb = max(-127, min(127, __float2int_rn(b * inv_s)));

    int8_t* q_base = Xq8 + (size_t)grp_idx * 64;
    q_base[lane]      = (int8_t)qa;
    q_base[lane + 32] = (int8_t)qb;

    int sumx = qa + qb;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sumx += __shfl_down_sync(0xFFFFFFFFu, sumx, offset);
    }

    if (lane == 0) {
        sx_out[grp_idx] = sx;
        sumx_out[grp_idx] = sumx;
    }
}

EXPORT int gpu_quantize_x_q8(
    const float* X_f32,
    int8_t* Xq8,
    float* sx_out,
    int32_t* sumx_out,
    int N,
    int K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int total_groups = (N >> 6) * K;
    const int threads = Q8_WARPS_PER_BLOCK * 32;
    const int blocks = (total_groups + Q8_WARPS_PER_BLOCK - 1) / Q8_WARPS_PER_BLOCK;
    quantize_x_q8_kernel<<<blocks, threads, 0, stream>>>(X_f32, Xq8, sx_out, sumx_out, total_groups);
    return check_cuda(cudaGetLastError(), "gpu_quantize_x_q8 launch");
}

// -----------------------------------------------------------------------------
// Kernel 0B (V3): Fused Single-Pass FWHT-64 + Group-64 Q8_0 Quantizer!
// Zero intermediate FP32 global write/read: does all 6 butterfly stages AND
// Q8_0 quantization purely in warp registers!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(Q8_WARPS_PER_BLOCK * 32)
fwht64_quantize_q8_kernel(
    const float* __restrict__ X_f32,
    int8_t* __restrict__ Xq8,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sumx_out,
    int total_groups
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_idx = blockIdx.x * Q8_WARPS_PER_BLOCK + warp_id;
    if (grp_idx >= total_groups) return;

    const float* x_base = X_f32 + (size_t)grp_idx * 64;
    float a = x_base[lane];
    float b = x_base[lane + 32];

    // Stage 5 (stride 32)
    {
        float t0 = a + b;
        float t1 = a - b;
        a = t0;
        b = t1;
    }
    // Stages 4..0 via warp shuffle XOR
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float a_other = __shfl_xor_sync(0xFFFFFFFFu, a, offset);
        float b_other = __shfl_xor_sync(0xFFFFFFFFu, b, offset);
        bool upper = (lane & offset) != 0;
        a = upper ? (a_other - a) : (a + a_other);
        b = upper ? (b_other - b) : (b + b_other);
    }
    a *= 0.125f;
    b *= 0.125f;

    // Immediately quantize rotated (a, b) to Q8_0 in the same registers!
    float amax = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float sx = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
    int qb = max(-127, min(127, __float2int_rn(b * inv_s)));

    int8_t* q_base = Xq8 + (size_t)grp_idx * 64;
    q_base[lane]      = (int8_t)qa;
    q_base[lane + 32] = (int8_t)qb;

    int sumx = qa + qb;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sumx += __shfl_down_sync(0xFFFFFFFFu, sumx, offset);
    }

    if (lane == 0) {
        sx_out[grp_idx] = sx;
        sumx_out[grp_idx] = sumx;
    }
}

EXPORT int gpu_fwht64_quantize_q8(
    const float* X_f32,
    int8_t* Xq8,
    float* sx_out,
    int32_t* sumx_out,
    int N,
    int K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int total_groups = (N >> 6) * K;
    const int threads = Q8_WARPS_PER_BLOCK * 32;
    const int blocks = (total_groups + Q8_WARPS_PER_BLOCK - 1) / Q8_WARPS_PER_BLOCK;
    fwht64_quantize_q8_kernel<<<blocks, threads, 0, stream>>>(X_f32, Xq8, sx_out, sumx_out, total_groups);
    return check_cuda(cudaGetLastError(), "gpu_fwht64_quantize_q8 launch");
}

// -----------------------------------------------------------------------------
// Kernel 0C (V3 Zero-Copy Graph Co-Exec):
// Dual-Write FWHT-64 + Q8_0 (writes VRAM + GPU-Mapped Host RAM simultaneously!)
// + Lock-Free PCIe Host/GPU Flag Handshake + Direct Mapped PCIe Delta Add!
// Enables 1 SINGLE CUDA Graph launch for ALL 40 MoE layers / 16 Dense layers
// of heterogeneous GPU+CPU co-execution with ZERO per-layer WDDM API overhead!
// -----------------------------------------------------------------------------
template <bool DO_FWHT>
__global__ void __launch_bounds__(Q8_WARPS_PER_BLOCK * 32)
quantize_q8_dual_mapped_kernel(
    const float* __restrict__ X_f32,
    int8_t* __restrict__ d_Xq8,
    float* __restrict__ d_sx_out,
    int32_t* __restrict__ d_sumx_out,
    int8_t* __restrict__ h_Xq8_dev,
    float* __restrict__ h_sx_dev,
    int32_t* __restrict__ h_sumx_dev,
    uint32_t* d_done_cnt,
    uint32_t* h_flag_dev,
    uint32_t seq,
    int total_groups
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_idx = blockIdx.x * Q8_WARPS_PER_BLOCK + warp_id;
    if (grp_idx < total_groups) {
        const float* x_base = X_f32 + (size_t)grp_idx * 64;
        float a = x_base[lane];
        float b = x_base[lane + 32];

        if constexpr (DO_FWHT) {
            float t0 = a + b;
            float t1 = a - b;
            a = t0;
            b = t1;
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                float a_other = __shfl_xor_sync(0xFFFFFFFFu, a, offset);
                float b_other = __shfl_xor_sync(0xFFFFFFFFu, b, offset);
                bool upper = (lane & offset) != 0;
                a = upper ? (a_other - a) : (a + a_other);
                b = upper ? (b_other - b) : (b + b_other);
            }
            a *= 0.125f;
            b *= 0.125f;
        }

        float amax = fmaxf(fabsf(a), fabsf(b));
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        }

        const float sx = amax * (1.0f / 127.0f);
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
        int qb = max(-127, min(127, __float2int_rn(b * inv_s)));

        int8_t* dq = d_Xq8 + (size_t)grp_idx * 64;
        dq[lane]      = (int8_t)qa;
        dq[lane + 32] = (int8_t)qb;

        int8_t* hq = h_Xq8_dev + (size_t)grp_idx * 64;
        hq[lane]      = (int8_t)qa;
        hq[lane + 32] = (int8_t)qb;

        int sumx = qa + qb;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            sumx += __shfl_down_sync(0xFFFFFFFFu, sumx, offset);
        }

        if (lane == 0) {
            d_sx_out[grp_idx] = sx;
            d_sumx_out[grp_idx] = sumx;
            h_sx_dev[grp_idx] = sx;
            h_sumx_dev[grp_idx] = sumx;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (d_done_cnt && h_flag_dev) {
            if (atomicAdd(d_done_cnt, 1u) == (gridDim.x - 1u)) {
                *d_done_cnt = 0u;
                *(volatile uint32_t*)h_flag_dev = seq;
                __threadfence_system();
            }
        }
    }
}

EXPORT int gpu_fwht64_quantize_q8_mapped(
    const float* X_f32,
    int8_t* d_Xq8,
    float* d_sx_out,
    int32_t* d_sumx_out,
    int8_t* h_Xq8_dev,
    float* h_sx_dev,
    int32_t* h_sumx_dev,
    uint32_t* d_done_cnt,
    uint32_t* h_flag_dev,
    uint32_t seq,
    int N,
    int K,
    int do_fwht,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int total_groups = (N >> 6) * K;
    const int threads = Q8_WARPS_PER_BLOCK * 32;
    const int blocks = (total_groups + Q8_WARPS_PER_BLOCK - 1) / Q8_WARPS_PER_BLOCK;
    if (do_fwht) {
        quantize_q8_dual_mapped_kernel<true><<<blocks, threads, 0, stream>>>(
            X_f32, d_Xq8, d_sx_out, d_sumx_out, h_Xq8_dev, h_sx_dev, h_sumx_dev,
            d_done_cnt, h_flag_dev, seq, total_groups
        );
    } else {
        quantize_q8_dual_mapped_kernel<false><<<blocks, threads, 0, stream>>>(
            X_f32, d_Xq8, d_sx_out, d_sumx_out, h_Xq8_dev, h_sx_dev, h_sumx_dev,
            d_done_cnt, h_flag_dev, seq, total_groups
        );
    }
    return check_cuda(cudaGetLastError(), "gpu_fwht64_quantize_q8_mapped launch");
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float4 ld_cv_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float ld_cv_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ void reset_dev_flags_kernel(uint32_t* d_done_cnt, uint32_t* d_go_flag) {
    if (d_done_cnt) *d_done_cnt = 0u;
    if (d_go_flag) *d_go_flag = 0u;
    __threadfence();
}

__global__ void signal_host_flag_kernel(volatile uint32_t* h_flag_dev, uint32_t value) {
    __threadfence_system();
    *h_flag_dev = value;
    __threadfence_system();
}

__global__ void wait_host_flag_kernel(const uint32_t* h_flag_dev, uint32_t target_value) {
    const long long t0 = clock64();
    const long long max_cycles = 2500000000LL;
    while (ld_cv_u32(h_flag_dev) < target_value) {
        #if __CUDA_ARCH__ >= 700
        __nanosleep(64);
        #endif
        if ((clock64() - t0) > max_cycles) break;
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(256)
wait_and_add_delta_mapped_kernel(
    float* __restrict__ d_y_msb,
    const float* __restrict__ h_dy_dev,
    const uint32_t* h_cpu_flag_dev,
    uint32_t* d_go_flag,
    uint32_t target_seq,
    int count
) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        const long long max_cycles = 2500000000LL;
        if (blockIdx.x == 0) {
            while (ld_cv_u32(h_cpu_flag_dev) < target_seq) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(64);
                #endif
                if ((clock64() - t0) > max_cycles) break;
            }
            __threadfence_system();
            *(volatile uint32_t*)d_go_flag = target_seq;
            __threadfence();
        } else {
            while (ld_cg_u32(d_go_flag) < target_seq) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(32);
                #endif
                if ((clock64() - t0) > max_cycles) break;
            }
        }
    }
    __syncthreads();
    const int vec_n = count >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vec_n; idx += stride) {
        float4 yv = reinterpret_cast<float4*>(d_y_msb)[idx];
        float4 dv = ld_cv_f4(reinterpret_cast<const float4*>(h_dy_dev) + idx);
        yv.x += dv.x;
        yv.y += dv.y;
        yv.z += dv.z;
        yv.w += dv.w;
        reinterpret_cast<float4*>(d_y_msb)[idx] = yv;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = vec_n << 2; i < count; ++i) {
            d_y_msb[i] += ld_cv_f32(h_dy_dev + i);
        }
    }
}

EXPORT int gpu_reset_dev_flags(uint32_t* d_done_cnt, uint32_t* d_go_flag, void* stream_ptr) {
    reset_dev_flags_kernel<<<1, 1, 0, (cudaStream_t)stream_ptr>>>(d_done_cnt, d_go_flag);
    return check_cuda(cudaGetLastError(), "gpu_reset_dev_flags launch");
}

static int get_cached_sm_count() {
    static int cached = 0;
    if (cached == 0) {
        int val = 16;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && val > 0) {
            cached = val;
        } else {
            cached = 16;
        }
    }
    return cached;
}

EXPORT int gpu_wait_and_add_delta_mapped(
    float* d_y_msb,
    const float* h_dy_dev,
    const uint32_t* h_cpu_flag_dev,
    uint32_t* d_go_flag,
    uint32_t target_seq,
    int count,
    void* stream_ptr
) {
    const int vec_n = (count >> 2) + 1;
    const int threads = 256;
    int blocks = (vec_n + threads - 1) / threads;
    int max_co_resident = get_cached_sm_count() - 2;
    if (max_co_resident < 1) max_co_resident = 1;
    if (blocks > max_co_resident) blocks = max_co_resident; // Strictly < SM count -> 100% co-resident, zero deadlock!
    if (blocks < 1) blocks = 1;
    wait_and_add_delta_mapped_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        d_y_msb, h_dy_dev, h_cpu_flag_dev, d_go_flag, target_seq, count
    );
    return check_cuda(cudaGetLastError(), "gpu_wait_and_add_delta_mapped launch");
}

__global__ void add_delta_mapped_kernel(
    float* __restrict__ d_y_msb,
    const float* __restrict__ h_dy_dev,
    int count
) {
    const int vec_n = count >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 yv = reinterpret_cast<float4*>(d_y_msb)[idx];
        float4 dv = ld_cv_f4(reinterpret_cast<const float4*>(h_dy_dev) + idx);
        yv.x += dv.x;
        yv.y += dv.y;
        yv.z += dv.z;
        yv.w += dv.w;
        reinterpret_cast<float4*>(d_y_msb)[idx] = yv;
    } else if (idx == vec_n) {
        for (int i = vec_n << 2; i < count; ++i) {
            d_y_msb[i] += ld_cv_f32(h_dy_dev + i);
        }
    }
}

EXPORT int gpu_signal_host_flag(uint32_t* h_flag_dev, uint32_t value, void* stream_ptr) {
    signal_host_flag_kernel<<<1, 1, 0, (cudaStream_t)stream_ptr>>>(h_flag_dev, value);
    return check_cuda(cudaGetLastError(), "gpu_signal_host_flag launch");
}

EXPORT int gpu_wait_host_flag(const uint32_t* h_flag_dev, uint32_t target_value, void* stream_ptr) {
    wait_host_flag_kernel<<<1, 1, 0, (cudaStream_t)stream_ptr>>>(h_flag_dev, target_value);
    return check_cuda(cudaGetLastError(), "gpu_wait_host_flag launch");
}

EXPORT int gpu_add_delta_mapped(float* d_y_msb, const float* h_dy_dev, int count, void* stream_ptr) {
    const int vec_n = (count >> 2) + 1;
    const int threads = 256;
    const int blocks = (vec_n + threads - 1) / threads;
    add_delta_mapped_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(d_y_msb, h_dy_dev, count);
    return check_cuda(cudaGetLastError(), "gpu_add_delta_mapped launch");
}

// -----------------------------------------------------------------------------
// Kernel 1: Single-Matrix 2-bit MSB GEMM Q8_0 (Dense Profile + Verify)
// -----------------------------------------------------------------------------
constexpr int W2_WARPS_PER_BLOCK = 8;

template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w2_msb_q8_warp32_kernel(
    const uint4* __restrict__ W_msb_u4,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx4[K_BATCH][32];
    __shared__ float smem_neg6[K_BATCH][32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = W_msb_u4 + (size_t)row * (size_t)G;
    const __half* s_row = scales + (size_t)row * (size_t)G;

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = Xq8_i32 + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += W2_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx = sx_all[(size_t)k * (size_t)G + g_base + tid];
                const int32_t sumx = sumx_all[(size_t)k * (size_t)G + g_base + tid];
                smem_sx4[k][tid] = 4.0f * sx;
                smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wv = w_row[g];
            const float sw = __half2float(__ldg(&s_row[g]));

            int32_t dot[K_BATCH];
            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
                const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
                const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
                const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
                const int w0 = p << 2;

                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][w0 + 0][lane], d);
                    d = __dp4a(q1, smem_xq[k][w0 + 1][lane], d);
                    d = __dp4a(q2, smem_xq[k][w0 + 2][lane], d);
                    d = __dp4a(q3, smem_xq[k][w0 + 3][lane], d);
                    dot[k] = d;
                }
            }

            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) {
                acc[k] = fmaf(sw, fmaf((float)dot[k], smem_sx4[k][lane], smem_neg6[k][lane]), acc[k]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float val = acc[k];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
            }
            if (lane == 0) Y[(size_t)k * (size_t)M + row] = val;
        }
    }
}

template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w2_msb_q8_sub8_kernel(
    const uint4* __restrict__ W_msb_u4,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][9];
    __shared__ float smem_sx4[K_BATCH][8];
    __shared__ float smem_neg6[K_BATCH][8];

    const int tid = threadIdx.x;
    const int row = blockIdx.x * (W2_WARPS_PER_BLOCK * 4) + (tid >> 3);
    const int g = tid & 7;
    const int G = 8;

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        const int32_t* xk = Xq8_i32 + (size_t)k * 128;
        if (tid < 128) smem_xq[k][tid & 15][tid >> 4] = xk[tid];
        if (tid < 8) {
            const float sx = sx_all[(size_t)k * G + tid];
            const int32_t sumx = sumx_all[(size_t)k * G + tid];
            smem_sx4[k][tid] = 4.0f * sx;
            smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const uint4 wv = W_msb_u4[(size_t)row * G + g];
    const float sw = __half2float(__ldg(&scales[(size_t)row * G + g]));

    int32_t dot[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sh = p << 1;
        const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
        const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
        const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
        const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
        const int w0 = p << 2;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            int32_t d = dot[k];
            d = __dp4a(q0, smem_xq[k][w0 + 0][g], d);
            d = __dp4a(q1, smem_xq[k][w0 + 1][g], d);
            d = __dp4a(q2, smem_xq[k][w0 + 2][g], d);
            d = __dp4a(q3, smem_xq[k][w0 + 3][g], d);
            dot[k] = d;
        }
    }

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        float val = sw * fmaf((float)dot[k], smem_sx4[k][g], smem_neg6[k][g]);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if (g == 0) Y[(size_t)k * (size_t)M + row] = val;
    }
}

__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w2_msb_q8_generic_kernel(
    const uint4* __restrict__ W_msb_u4,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;
    const uint4* w_row = W_msb_u4 + (size_t)row * (size_t)G;
    const __half* s_row = scales + (size_t)row * (size_t)G;

    for (int k = 0; k < K; ++k) {
        const int32_t* xk = Xq8_i32 + (size_t)k * (size_t)X_STRIDE_I32;
        float acc = 0.0f;
        for (int g = lane; g < G; g += 32) {
            const uint4 wv = w_row[g];
            const float sw = __half2float(__ldg(&s_row[g]));
            const float sx = sx_all[(size_t)k * (size_t)G + g];
            const int32_t sumx = sumx_all[(size_t)k * (size_t)G + g];
            const int32_t* xg = xk + ((size_t)g << 4);
            int32_t d = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const int w0 = p << 2;
                d = __dp4a((int32_t)((wv.x >> sh) & 0x03030303u), xg[w0 + 0], d);
                d = __dp4a((int32_t)((wv.y >> sh) & 0x03030303u), xg[w0 + 1], d);
                d = __dp4a((int32_t)((wv.z >> sh) & 0x03030303u), xg[w0 + 2], d);
                d = __dp4a((int32_t)((wv.w >> sh) & 0x03030303u), xg[w0 + 3], d);
            }
            acc = fmaf(sw, fmaf((float)d, 4.0f * sx, -6.0f * sx * (float)sumx), acc);
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) Y[(size_t)k * (size_t)M + row] = acc;
    }
}

EXPORT int gpu_gemm_w2_msb_q8(
    const uint8_t* W_msb_packed,
    const uint16_t* scales_f16,
    const int8_t* Xq8,
    const float* sx_all,
    const int32_t* sumx_all,
    float* Y_msb,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_msb_packed);
    const __half* s_h = reinterpret_cast<const __half*>(scales_f16);
    const int32_t* x_i32 = reinterpret_cast<const int32_t*>(Xq8);

    if (N == 512) {
        const int rows_per_block = W2_WARPS_PER_BLOCK * 4;
        const int blocks = (M + rows_per_block - 1) / rows_per_block;
        switch (K) {
            case 1:  gemm_w2_msb_q8_sub8_kernel<1> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 4:  gemm_w2_msb_q8_sub8_kernel<4> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 6:  gemm_w2_msb_q8_sub8_kernel<6> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 8:  gemm_w2_msb_q8_sub8_kernel<8> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 12: gemm_w2_msb_q8_sub8_kernel<12><<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            default: {
                const int b2 = (M + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
                gemm_w2_msb_q8_generic_kernel<<<b2, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N, K);
            } break;
        }
    } else {
        const int blocks = (M + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
        switch (K) {
            case 1:  gemm_w2_msb_q8_warp32_kernel<1> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 4:  gemm_w2_msb_q8_warp32_kernel<4> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 6:  gemm_w2_msb_q8_warp32_kernel<6> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 8:  gemm_w2_msb_q8_warp32_kernel<8> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            case 12: gemm_w2_msb_q8_warp32_kernel<12><<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N); break;
            default: gemm_w2_msb_q8_generic_kernel<<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, sx_all, sumx_all, Y_msb, M, N, K); break;
        }
    }
    return check_cuda(cudaGetLastError(), "gpu_gemm_w2_msb_q8 launch");
}

// -----------------------------------------------------------------------------
// Kernel 1B (V3): FUSED Multi-Expert MoE 2-bit MSB Kernels (Uniform K)
//   - moe_gate_up_fused_q8_kernel: 1 launch computes ALL 2*E gate+up matrices
//     sharing the exact same layer input X_q8 (blockIdx.z = mat_idx in 0..num_mats)
//   - moe_down_fused_q8_kernel: 1 launch computes ALL E down matrices (N=512 sub8),
//     each reading its own expert slice Xq8 + e*K*512 (blockIdx.z = e in 0..E)
// -----------------------------------------------------------------------------
template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
moe_gate_up_fused_q8_kernel(
    const uint4* const* __restrict__ d_w_ptrs,
    const __half* const* __restrict__ d_s_ptrs,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y_all,
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx4[K_BATCH][32];
    __shared__ float smem_neg6[K_BATCH][32];

    const int mat_idx = blockIdx.z;
    const uint4* W_msb_u4 = d_w_ptrs[mat_idx];
    const __half* scales = d_s_ptrs[mat_idx];
    float* Y = Y_all + (size_t)mat_idx * (size_t)K_BATCH * (size_t)M;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    const int G = N >> 6; // 32 for N=2048 -> single tile!
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = W_msb_u4 + (size_t)row * (size_t)G;
    const __half* s_row = scales + (size_t)row * (size_t)G;

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = Xq8_i32 + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += W2_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx = sx_all[(size_t)k * (size_t)G + g_base + tid];
                const int32_t sumx = sumx_all[(size_t)k * (size_t)G + g_base + tid];
                smem_sx4[k][tid] = 4.0f * sx;
                smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wv = w_row[g];
            const float sw = __half2float(__ldg(&s_row[g]));

            int32_t dot[K_BATCH];
            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
                const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
                const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
                const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
                const int w0 = p << 2;

                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][w0 + 0][lane], d);
                    d = __dp4a(q1, smem_xq[k][w0 + 1][lane], d);
                    d = __dp4a(q2, smem_xq[k][w0 + 2][lane], d);
                    d = __dp4a(q3, smem_xq[k][w0 + 3][lane], d);
                    dot[k] = d;
                }
            }

            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) {
                acc[k] = fmaf(sw, fmaf((float)dot[k], smem_sx4[k][lane], smem_neg6[k][lane]), acc[k]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float val = acc[k];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
            }
            if (lane == 0) Y[(size_t)k * (size_t)M + row] = val;
        }
    }
}

template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
moe_down_fused_q8_sub8_kernel(
    const uint4* const* __restrict__ d_w_ptrs,
    const __half* const* __restrict__ d_s_ptrs,
    const int32_t* __restrict__ Xq8_all_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y_all,
    int M
) {
    __shared__ int32_t smem_xq[K_BATCH][16][9];
    __shared__ float smem_sx4[K_BATCH][8];
    __shared__ float smem_neg6[K_BATCH][8];

    const int e = blockIdx.z;
    const uint4* W_msb_u4 = d_w_ptrs[e];
    const __half* scales = d_s_ptrs[e];
    const int32_t* Xq8_e = Xq8_all_i32 + (size_t)e * (size_t)K_BATCH * 128;
    const float* sx_e = sx_all + (size_t)e * (size_t)K_BATCH * 8;
    const int32_t* sumx_e = sumx_all + (size_t)e * (size_t)K_BATCH * 8;
    float* Y = Y_all + (size_t)e * (size_t)K_BATCH * (size_t)M;

    const int tid = threadIdx.x;
    const int row = blockIdx.x * (W2_WARPS_PER_BLOCK * 4) + (tid >> 3);
    const int g = tid & 7;
    const int G = 8;

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        const int32_t* xk = Xq8_e + (size_t)k * 128;
        if (tid < 128) smem_xq[k][tid & 15][tid >> 4] = xk[tid];
        if (tid < 8) {
            const float sx = sx_e[(size_t)k * G + tid];
            const int32_t sumx = sumx_e[(size_t)k * G + tid];
            smem_sx4[k][tid] = 4.0f * sx;
            smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const uint4 wv = W_msb_u4[(size_t)row * G + g];
    const float sw = __half2float(__ldg(&scales[(size_t)row * G + g]));

    int32_t dot[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sh = p << 1;
        const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
        const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
        const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
        const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
        const int w0 = p << 2;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            int32_t d = dot[k];
            d = __dp4a(q0, smem_xq[k][w0 + 0][g], d);
            d = __dp4a(q1, smem_xq[k][w0 + 1][g], d);
            d = __dp4a(q2, smem_xq[k][w0 + 2][g], d);
            d = __dp4a(q3, smem_xq[k][w0 + 3][g], d);
            dot[k] = d;
        }
    }

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        float val = sw * fmaf((float)dot[k], smem_sx4[k][g], smem_neg6[k][g]);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if (g == 0) Y[(size_t)k * (size_t)M + row] = val;
    }
}

EXPORT int gpu_moe_gate_up_fused_q8(
    int num_mats,
    const uint8_t* const* d_w_ptrs,
    const uint16_t* const* d_s_ptrs,
    const int8_t* Xq8,
    const float* sx_all,
    const int32_t* sumx_all,
    float* Y_all,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const int blocks_m = (M + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
    dim3 grid(blocks_m, 1, num_mats);
    const uint4* const* w_ptrs = reinterpret_cast<const uint4* const*>(d_w_ptrs);
    const __half* const* s_ptrs = reinterpret_cast<const __half* const*>(d_s_ptrs);
    const int32_t* x_i32 = reinterpret_cast<const int32_t*>(Xq8);

    switch (K) {
        case 1:  moe_gate_up_fused_q8_kernel<1> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M, N); break;
        case 4:  moe_gate_up_fused_q8_kernel<4> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M, N); break;
        case 6:  moe_gate_up_fused_q8_kernel<6> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M, N); break;
        case 8:  moe_gate_up_fused_q8_kernel<8> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M, N); break;
        case 12: moe_gate_up_fused_q8_kernel<12><<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M, N); break;
        default: return -3;
    }
    return check_cuda(cudaGetLastError(), "gpu_moe_gate_up_fused_q8 launch");
}

EXPORT int gpu_moe_down_fused_q8(
    int num_experts,
    const uint8_t* const* d_w_ptrs,
    const uint16_t* const* d_s_ptrs,
    const int8_t* Xq8_all,
    const float* sx_all,
    const int32_t* sumx_all,
    float* Y_all,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
    if (N != 512) return -4;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const int rows_per_block = W2_WARPS_PER_BLOCK * 4;
    const int blocks_m = (M + rows_per_block - 1) / rows_per_block;
    dim3 grid(blocks_m, 1, num_experts);
    const uint4* const* w_ptrs = reinterpret_cast<const uint4* const*>(d_w_ptrs);
    const __half* const* s_ptrs = reinterpret_cast<const __half* const*>(d_s_ptrs);
    const int32_t* x_i32 = reinterpret_cast<const int32_t*>(Xq8_all);

    switch (K) {
        case 1:  moe_down_fused_q8_sub8_kernel<1> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M); break;
        case 4:  moe_down_fused_q8_sub8_kernel<4> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M); break;
        case 6:  moe_down_fused_q8_sub8_kernel<6> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M); break;
        case 8:  moe_down_fused_q8_sub8_kernel<8> <<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M); break;
        case 12: moe_down_fused_q8_sub8_kernel<12><<<grid, threads, 0, stream>>>(w_ptrs, s_ptrs, x_i32, sx_all, sumx_all, Y_all, M); break;
        default: return -3;
    }
    return check_cuda(cudaGetLastError(), "gpu_moe_down_fused_q8 launch");
}

// -----------------------------------------------------------------------------
// Kernel 1C (V3): FUSED Variable-Token-Per-Expert MoE Kernels (Realistic Union!)
// For K speculative tokens where each unique expert e in [0..E_unique) processes
// ONLY its routed subset of k_e tokens (1 <= k_e <= MAX_KE = 8)!
// -----------------------------------------------------------------------------
constexpr int VAR_MAX_KE = 8;

__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
moe_gate_up_var_q8_kernel(
    const uint4* const* __restrict__ d_w_ptrs,
    const __half* const* __restrict__ d_s_ptrs,
    const int32_t* __restrict__ d_k_counts,     // [num_mats] (1..VAR_MAX_KE)
    const int32_t* __restrict__ d_tok_indices,  // [num_mats * VAR_MAX_KE] token IDs into Xq8[K, N]
    const int32_t* __restrict__ d_y_elem_offs,  // [num_mats] float offset into Y_all
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y_all,
    int M,
    int N
) {
    __shared__ int32_t smem_xq[VAR_MAX_KE][16][33];
    __shared__ float smem_sx4[VAR_MAX_KE][32];
    __shared__ float smem_neg6[VAR_MAX_KE][32];

    const int mat_idx = blockIdx.z;
    const int k_e = d_k_counts[mat_idx];
    const uint4* W_msb_u4 = d_w_ptrs[mat_idx];
    const __half* scales = d_s_ptrs[mat_idx];
    float* Y = Y_all + (size_t)d_y_elem_offs[mat_idx];
    const int32_t* tok_ids = d_tok_indices + (size_t)mat_idx * VAR_MAX_KE;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    const int G = N >> 6; // 32 for N=2048
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = W_msb_u4 + (size_t)row * (size_t)G;
    const __half* s_row = scales + (size_t)row * (size_t)G;

    float acc[VAR_MAX_KE];
    #pragma unroll
    for (int k = 0; k < VAR_MAX_KE; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        for (int k = 0; k < k_e; ++k) {
            const int tok = tok_ids[k];
            const int32_t* xk = Xq8_i32 + (size_t)tok * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += W2_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx = sx_all[(size_t)tok * (size_t)G + g_base + tid];
                const int32_t sumx = sumx_all[(size_t)tok * (size_t)G + g_base + tid];
                smem_sx4[k][tid] = 4.0f * sx;
                smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wv = w_row[g];
            const float sw = __half2float(__ldg(&s_row[g]));

            int32_t dot[VAR_MAX_KE];
            for (int k = 0; k < k_e; ++k) dot[k] = 0;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
                const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
                const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
                const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
                const int w0 = p << 2;

                for (int k = 0; k < k_e; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][w0 + 0][lane], d);
                    d = __dp4a(q1, smem_xq[k][w0 + 1][lane], d);
                    d = __dp4a(q2, smem_xq[k][w0 + 2][lane], d);
                    d = __dp4a(q3, smem_xq[k][w0 + 3][lane], d);
                    dot[k] = d;
                }
            }

            for (int k = 0; k < k_e; ++k) {
                acc[k] = fmaf(sw, fmaf((float)dot[k], smem_sx4[k][lane], smem_neg6[k][lane]), acc[k]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        for (int k = 0; k < k_e; ++k) {
            float val = acc[k];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
            }
            if (lane == 0) Y[(size_t)k * (size_t)M + row] = val;
        }
    }
}

__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
moe_down_var_q8_sub8_kernel(
    const uint4* const* __restrict__ d_w_ptrs,
    const __half* const* __restrict__ d_s_ptrs,
    const int32_t* __restrict__ d_k_counts,     // [num_experts] (1..VAR_MAX_KE)
    const int32_t* __restrict__ d_x_tok_offs,   // [num_experts] token offset into Xq8_all[total_pairs, 512]
    const int32_t* __restrict__ d_y_elem_offs,  // [num_experts] float offset into Y_all
    const int32_t* __restrict__ Xq8_all_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y_all,
    int M
) {
    __shared__ int32_t smem_xq[VAR_MAX_KE][16][9];
    __shared__ float smem_sx4[VAR_MAX_KE][8];
    __shared__ float smem_neg6[VAR_MAX_KE][8];

    const int e = blockIdx.z;
    const int k_e = d_k_counts[e];
    const int tok_off = d_x_tok_offs[e];
    const uint4* W_msb_u4 = d_w_ptrs[e];
    const __half* scales = d_s_ptrs[e];
    const int32_t* Xq8_e = Xq8_all_i32 + (size_t)tok_off * 128;
    const float* sx_e = sx_all + (size_t)tok_off * 8;
    const int32_t* sumx_e = sumx_all + (size_t)tok_off * 8;
    float* Y = Y_all + (size_t)d_y_elem_offs[e];

    const int tid = threadIdx.x;
    const int row = blockIdx.x * (W2_WARPS_PER_BLOCK * 4) + (tid >> 3);
    const int g = tid & 7;
    const int G = 8;

    for (int k = 0; k < k_e; ++k) {
        const int32_t* xk = Xq8_e + (size_t)k * 128;
        if (tid < 128) smem_xq[k][tid & 15][tid >> 4] = xk[tid];
        if (tid < 8) {
            const float sx = sx_e[(size_t)k * G + tid];
            const int32_t sumx = sumx_e[(size_t)k * G + tid];
            smem_sx4[k][tid] = 4.0f * sx;
            smem_neg6[k][tid] = -6.0f * sx * (float)sumx;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const uint4 wv = W_msb_u4[(size_t)row * G + g];
    const float sw = __half2float(__ldg(&scales[(size_t)row * G + g]));

    int32_t dot[VAR_MAX_KE];
    for (int k = 0; k < k_e; ++k) dot[k] = 0;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sh = p << 1;
        const int32_t q0 = (int32_t)((wv.x >> sh) & 0x03030303u);
        const int32_t q1 = (int32_t)((wv.y >> sh) & 0x03030303u);
        const int32_t q2 = (int32_t)((wv.z >> sh) & 0x03030303u);
        const int32_t q3 = (int32_t)((wv.w >> sh) & 0x03030303u);
        const int w0 = p << 2;

        for (int k = 0; k < k_e; ++k) {
            int32_t d = dot[k];
            d = __dp4a(q0, smem_xq[k][w0 + 0][g], d);
            d = __dp4a(q1, smem_xq[k][w0 + 1][g], d);
            d = __dp4a(q2, smem_xq[k][w0 + 2][g], d);
            d = __dp4a(q3, smem_xq[k][w0 + 3][g], d);
            dot[k] = d;
        }
    }

    for (int k = 0; k < k_e; ++k) {
        float val = sw * fmaf((float)dot[k], smem_sx4[k][g], smem_neg6[k][g]);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if (g == 0) Y[(size_t)k * (size_t)M + row] = val;
    }
}

EXPORT int gpu_moe_gate_up_var_q8(
    int num_mats,
    const uint8_t* const* d_w_ptrs,
    const uint16_t* const* d_s_ptrs,
    const int32_t* d_k_counts,
    const int32_t* d_tok_indices,
    const int32_t* d_y_elem_offs,
    const int8_t* Xq8,
    const float* sx_all,
    const int32_t* sumx_all,
    float* Y_all,
    int M,
    int N,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const int blocks_m = (M + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
    dim3 grid(blocks_m, 1, num_mats);
    moe_gate_up_var_q8_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint4* const*>(d_w_ptrs),
        reinterpret_cast<const __half* const*>(d_s_ptrs),
        d_k_counts,
        d_tok_indices,
        d_y_elem_offs,
        reinterpret_cast<const int32_t*>(Xq8),
        sx_all,
        sumx_all,
        Y_all,
        M,
        N
    );
    return check_cuda(cudaGetLastError(), "gpu_moe_gate_up_var_q8 launch");
}

EXPORT int gpu_moe_down_var_q8(
    int num_experts,
    const uint8_t* const* d_w_ptrs,
    const uint16_t* const* d_s_ptrs,
    const int32_t* d_k_counts,
    const int32_t* d_x_tok_offs,
    const int32_t* d_y_elem_offs,
    const int8_t* Xq8_all,
    const float* sx_all,
    const int32_t* sumx_all,
    float* Y_all,
    int M,
    int N,
    void* stream_ptr
) {
    if (N != 512) return -4;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const int rows_per_block = W2_WARPS_PER_BLOCK * 4;
    const int blocks_m = (M + rows_per_block - 1) / rows_per_block;
    dim3 grid(blocks_m, 1, num_experts);
    moe_down_var_q8_sub8_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint4* const*>(d_w_ptrs),
        reinterpret_cast<const __half* const*>(d_s_ptrs),
        d_k_counts,
        d_x_tok_offs,
        d_y_elem_offs,
        reinterpret_cast<const int32_t*>(Xq8_all),
        sx_all,
        sumx_all,
        Y_all,
        M
    );
    return check_cuda(cudaGetLastError(), "gpu_moe_down_var_q8 launch");
}

// -----------------------------------------------------------------------------
// Kernel 2: Standalone Fast Walsh-Hadamard Transform (Block 64, normalized 1/8)
// -----------------------------------------------------------------------------
constexpr int FWHT_WARPS_PER_BLOCK = 4;

__global__ void __launch_bounds__(FWHT_WARPS_PER_BLOCK * 32)
fwht64_inplace_kernel(float* __restrict__ X, int total_groups) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_idx = blockIdx.x * FWHT_WARPS_PER_BLOCK + warp_id;
    if (grp_idx >= total_groups) return;

    float* base = X + (size_t)grp_idx * 64;
    float a = base[lane];
    float b = base[lane + 32];

    {
        float t0 = a + b;
        float t1 = a - b;
        a = t0;
        b = t1;
    }

    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float a_other = __shfl_xor_sync(0xFFFFFFFFu, a, offset);
        float b_other = __shfl_xor_sync(0xFFFFFFFFu, b, offset);
        bool upper = (lane & offset) != 0;
        a = upper ? (a_other - a) : (a + a_other);
        b = upper ? (b_other - b) : (b + b_other);
    }

    base[lane]      = a * 0.125f;
    base[lane + 32] = b * 0.125f;
}

EXPORT int gpu_fwht_inplace(float* X, int N, int K, void* stream_ptr) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int total_groups = (N >> 6) * K;
    const int threads = FWHT_WARPS_PER_BLOCK * 32;
    const int blocks = (total_groups + FWHT_WARPS_PER_BLOCK - 1) / FWHT_WARPS_PER_BLOCK;
    fwht64_inplace_kernel<<<blocks, threads, 0, stream>>>(X, total_groups);
    return check_cuda(cudaGetLastError(), "gpu_fwht_inplace launch");
}

// -----------------------------------------------------------------------------
// Kernel 3: Async copy tiny dY_K (pinned host -> device) and add Y_msb += dY
// -----------------------------------------------------------------------------
__global__ void add_delta_kernel(
    float* __restrict__ Y_total,
    const float* __restrict__ dY_dev,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        Y_total[idx] += dY_dev[idx];
    }
}

EXPORT int gpu_add_delta_async(
    float* Y_msb_dev,
    const float* dY_host_pinned,
    float* dY_dev_staging,
    int total_elems,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    cudaError_t err = cudaMemcpyAsync(
        dY_dev_staging,
        dY_host_pinned,
        (size_t)total_elems * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    );
    if (err != cudaSuccess) return check_cuda(err, "gpu_add_delta_async H2D");

    const int threads = 256;
    const int blocks = (total_elems + threads - 1) / threads;
    add_delta_kernel<<<blocks, threads, 0, stream>>>(Y_msb_dev, dY_dev_staging, total_elems);
    return check_cuda(cudaGetLastError(), "add_delta_kernel launch");
}

// -----------------------------------------------------------------------------
// Kernel 4: 4-bit Full GEMM Q8_0 (__dp4a) for PCIe 3.0 x16 Streaming Baseline
// -----------------------------------------------------------------------------
template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w4_q8_chunk_warp32_kernel(
    const uint4* __restrict__ W4_chunk_u4,
    const __half* __restrict__ scales_chunk,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int chunk_rows,
    int row_offset,
    int M_total,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx[K_BATCH][32];
    __shared__ float smem_neg75[K_BATCH][32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int local_row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = W4_chunk_u4 + (size_t)local_row * ((size_t)G << 1);
    const __half* s_row = scales_chunk + (size_t)local_row * (size_t)G;

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = Xq8_i32 + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += W2_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx = sx_all[(size_t)k * (size_t)G + g_base + tid];
                const int32_t sumx = sumx_all[(size_t)k * (size_t)G + g_base + tid];
                smem_sx[k][tid] = sx;
                smem_neg75[k][tid] = -7.5f * sx * (float)sumx;
            }
        }
        __syncthreads();

        if (local_row < chunk_rows && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wv0 = w_row[(size_t)g * 2];
            const uint4 wv1 = w_row[(size_t)g * 2 + 1];
            const float sw = __half2float(__ldg(&s_row[g]));

            int32_t dot[K_BATCH];
            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

            {
                const int32_t q0 = (int32_t)(wv0.x & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)(wv0.y & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)(wv0.z & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)(wv0.w & 0x0F0F0F0Fu);
                const int32_t q4 = (int32_t)(wv1.x & 0x0F0F0F0Fu);
                const int32_t q5 = (int32_t)(wv1.y & 0x0F0F0F0Fu);
                const int32_t q6 = (int32_t)(wv1.z & 0x0F0F0F0Fu);
                const int32_t q7 = (int32_t)(wv1.w & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][0][lane], d);
                    d = __dp4a(q1, smem_xq[k][1][lane], d);
                    d = __dp4a(q2, smem_xq[k][2][lane], d);
                    d = __dp4a(q3, smem_xq[k][3][lane], d);
                    d = __dp4a(q4, smem_xq[k][4][lane], d);
                    d = __dp4a(q5, smem_xq[k][5][lane], d);
                    d = __dp4a(q6, smem_xq[k][6][lane], d);
                    d = __dp4a(q7, smem_xq[k][7][lane], d);
                    dot[k] = d;
                }
            }
            {
                const int32_t q0 = (int32_t)((wv0.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)((wv0.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)((wv0.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)((wv0.w >> 4) & 0x0F0F0F0Fu);
                const int32_t q4 = (int32_t)((wv1.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q5 = (int32_t)((wv1.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q6 = (int32_t)((wv1.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q7 = (int32_t)((wv1.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][8][lane], d);
                    d = __dp4a(q1, smem_xq[k][9][lane], d);
                    d = __dp4a(q2, smem_xq[k][10][lane], d);
                    d = __dp4a(q3, smem_xq[k][11][lane], d);
                    d = __dp4a(q4, smem_xq[k][12][lane], d);
                    d = __dp4a(q5, smem_xq[k][13][lane], d);
                    d = __dp4a(q6, smem_xq[k][14][lane], d);
                    d = __dp4a(q7, smem_xq[k][15][lane], d);
                    dot[k] = d;
                }
            }

            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) {
                acc[k] = fmaf(sw, fmaf((float)dot[k], smem_sx[k][lane], smem_neg75[k][lane]), acc[k]);
            }
        }
        __syncthreads();
    }

    if (local_row < chunk_rows) {
        const int out_row = row_offset + local_row;
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float val = acc[k];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
            }
            if (lane == 0) Y[(size_t)k * (size_t)M_total + out_row] = val;
        }
    }
}

template <int K_BATCH>
__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w4_q8_chunk_sub8_kernel(
    const uint4* __restrict__ W4_chunk_u4,
    const __half* __restrict__ scales_chunk,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int chunk_rows,
    int row_offset,
    int M_total
) {
    __shared__ int32_t smem_xq[K_BATCH][16][9];
    __shared__ float smem_sx[K_BATCH][8];
    __shared__ float smem_neg75[K_BATCH][8];

    const int tid = threadIdx.x;
    const int local_row = blockIdx.x * (W2_WARPS_PER_BLOCK * 4) + (tid >> 3);
    const int g = tid & 7;
    const int G = 8;

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        const int32_t* xk = Xq8_i32 + (size_t)k * 128;
        if (tid < 128) smem_xq[k][tid & 15][tid >> 4] = xk[tid];
        if (tid < 8) {
            const float sx = sx_all[(size_t)k * G + tid];
            const int32_t sumx = sumx_all[(size_t)k * G + tid];
            smem_sx[k][tid] = sx;
            smem_neg75[k][tid] = -7.5f * sx * (float)sumx;
        }
    }
    __syncthreads();

    if (local_row >= chunk_rows) return;

    const uint4* w_row = W4_chunk_u4 + (size_t)local_row * 16;
    const uint4 wv0 = w_row[g * 2];
    const uint4 wv1 = w_row[g * 2 + 1];
    const float sw = __half2float(__ldg(&scales_chunk[(size_t)local_row * G + g]));

    int32_t dot[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

    {
        const int32_t q0 = (int32_t)(wv0.x & 0x0F0F0F0Fu);
        const int32_t q1 = (int32_t)(wv0.y & 0x0F0F0F0Fu);
        const int32_t q2 = (int32_t)(wv0.z & 0x0F0F0F0Fu);
        const int32_t q3 = (int32_t)(wv0.w & 0x0F0F0F0Fu);
        const int32_t q4 = (int32_t)(wv1.x & 0x0F0F0F0Fu);
        const int32_t q5 = (int32_t)(wv1.y & 0x0F0F0F0Fu);
        const int32_t q6 = (int32_t)(wv1.z & 0x0F0F0F0Fu);
        const int32_t q7 = (int32_t)(wv1.w & 0x0F0F0F0Fu);
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            int32_t d = dot[k];
            d = __dp4a(q0, smem_xq[k][0][g], d);
            d = __dp4a(q1, smem_xq[k][1][g], d);
            d = __dp4a(q2, smem_xq[k][2][g], d);
            d = __dp4a(q3, smem_xq[k][3][g], d);
            d = __dp4a(q4, smem_xq[k][4][g], d);
            d = __dp4a(q5, smem_xq[k][5][g], d);
            d = __dp4a(q6, smem_xq[k][6][g], d);
            d = __dp4a(q7, smem_xq[k][7][g], d);
            dot[k] = d;
        }
    }
    {
        const int32_t q0 = (int32_t)((wv0.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q1 = (int32_t)((wv0.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q2 = (int32_t)((wv0.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q3 = (int32_t)((wv0.w >> 4) & 0x0F0F0F0Fu);
        const int32_t q4 = (int32_t)((wv1.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q5 = (int32_t)((wv1.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q6 = (int32_t)((wv1.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q7 = (int32_t)((wv1.w >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            int32_t d = dot[k];
            d = __dp4a(q0, smem_xq[k][8][g], d);
            d = __dp4a(q1, smem_xq[k][9][g], d);
            d = __dp4a(q2, smem_xq[k][10][g], d);
            d = __dp4a(q3, smem_xq[k][11][g], d);
            d = __dp4a(q4, smem_xq[k][12][g], d);
            d = __dp4a(q5, smem_xq[k][13][g], d);
            d = __dp4a(q6, smem_xq[k][14][g], d);
            d = __dp4a(q7, smem_xq[k][15][g], d);
            dot[k] = d;
        }
    }

    const int out_row = row_offset + local_row;
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        float val = sw * fmaf((float)dot[k], smem_sx[k][g], smem_neg75[k][g]);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
        if (g == 0) Y[(size_t)k * (size_t)M_total + out_row] = val;
    }
}

__global__ void __launch_bounds__(W2_WARPS_PER_BLOCK * 32)
gemm_w4_q8_chunk_generic_kernel(
    const uint4* __restrict__ W4_chunk_u4,
    const __half* __restrict__ scales_chunk,
    const int32_t* __restrict__ Xq8_i32,
    const float* __restrict__ sx_all,
    const int32_t* __restrict__ sumx_all,
    float* __restrict__ Y,
    int chunk_rows,
    int row_offset,
    int M_total,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_row = blockIdx.x * W2_WARPS_PER_BLOCK + warp_id;
    if (local_row >= chunk_rows) return;

    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;
    const uint4* w_row = W4_chunk_u4 + (size_t)local_row * ((size_t)G << 1);
    const __half* s_row = scales_chunk + (size_t)local_row * (size_t)G;
    const int out_row = row_offset + local_row;

    for (int k = 0; k < K; ++k) {
        const int32_t* xk = Xq8_i32 + (size_t)k * (size_t)X_STRIDE_I32;
        float acc = 0.0f;
        for (int g = lane; g < G; g += 32) {
            const uint4 wv0 = w_row[(size_t)g * 2];
            const uint4 wv1 = w_row[(size_t)g * 2 + 1];
            const float sw = __half2float(__ldg(&s_row[g]));
            const float sx = sx_all[(size_t)k * (size_t)G + g];
            const int32_t sumx = sumx_all[(size_t)k * (size_t)G + g];
            const int32_t* xg = xk + ((size_t)g << 4);
            int32_t d = 0;
            d = __dp4a((int32_t)(wv0.x & 0x0F0F0F0Fu), xg[0], d);
            d = __dp4a((int32_t)(wv0.y & 0x0F0F0F0Fu), xg[1], d);
            d = __dp4a((int32_t)(wv0.z & 0x0F0F0F0Fu), xg[2], d);
            d = __dp4a((int32_t)(wv0.w & 0x0F0F0F0Fu), xg[3], d);
            d = __dp4a((int32_t)(wv1.x & 0x0F0F0F0Fu), xg[4], d);
            d = __dp4a((int32_t)(wv1.y & 0x0F0F0F0Fu), xg[5], d);
            d = __dp4a((int32_t)(wv1.z & 0x0F0F0F0Fu), xg[6], d);
            d = __dp4a((int32_t)(wv1.w & 0x0F0F0F0Fu), xg[7], d);
            d = __dp4a((int32_t)((wv0.x >> 4) & 0x0F0F0F0Fu), xg[8], d);
            d = __dp4a((int32_t)((wv0.y >> 4) & 0x0F0F0F0Fu), xg[9], d);
            d = __dp4a((int32_t)((wv0.z >> 4) & 0x0F0F0F0Fu), xg[10], d);
            d = __dp4a((int32_t)((wv0.w >> 4) & 0x0F0F0F0Fu), xg[11], d);
            d = __dp4a((int32_t)((wv1.x >> 4) & 0x0F0F0F0Fu), xg[12], d);
            d = __dp4a((int32_t)((wv1.y >> 4) & 0x0F0F0F0Fu), xg[13], d);
            d = __dp4a((int32_t)((wv1.z >> 4) & 0x0F0F0F0Fu), xg[14], d);
            d = __dp4a((int32_t)((wv1.w >> 4) & 0x0F0F0F0Fu), xg[15], d);
            acc = fmaf(sw, fmaf((float)d, sx, -7.5f * sx * (float)sumx), acc);
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) Y[(size_t)k * (size_t)M_total + out_row] = acc;
    }
}

static inline int launch_w4_q8_chunk(
    const uint8_t* d_w4,
    const uint16_t* d_scales,
    const int8_t* d_Xq8,
    const float* d_sx,
    const int32_t* d_sumx,
    float* d_Y,
    int chunk_rows,
    int row_offset,
    int M_total,
    int N,
    int K,
    cudaStream_t stream
) {
    const int threads = W2_WARPS_PER_BLOCK * 32;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(d_w4);
    const __half* s_h = reinterpret_cast<const __half*>(d_scales);
    const int32_t* x_i32 = reinterpret_cast<const int32_t*>(d_Xq8);

    if (N == 512) {
        const int rows_per_block = W2_WARPS_PER_BLOCK * 4;
        const int blocks = (chunk_rows + rows_per_block - 1) / rows_per_block;
        switch (K) {
            case 1:  gemm_w4_q8_chunk_sub8_kernel<1> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total); break;
            case 4:  gemm_w4_q8_chunk_sub8_kernel<4> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total); break;
            case 6:  gemm_w4_q8_chunk_sub8_kernel<6> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total); break;
            case 8:  gemm_w4_q8_chunk_sub8_kernel<8> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total); break;
            case 12: gemm_w4_q8_chunk_sub8_kernel<12><<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total); break;
            default: {
                const int b2 = (chunk_rows + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
                gemm_w4_q8_chunk_generic_kernel<<<b2, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N, K);
            } break;
        }
    } else {
        const int blocks = (chunk_rows + W2_WARPS_PER_BLOCK - 1) / W2_WARPS_PER_BLOCK;
        switch (K) {
            case 1:  gemm_w4_q8_chunk_warp32_kernel<1> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N); break;
            case 4:  gemm_w4_q8_chunk_warp32_kernel<4> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N); break;
            case 6:  gemm_w4_q8_chunk_warp32_kernel<6> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N); break;
            case 8:  gemm_w4_q8_chunk_warp32_kernel<8> <<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N); break;
            case 12: gemm_w4_q8_chunk_warp32_kernel<12><<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N); break;
            default: gemm_w4_q8_chunk_generic_kernel<<<blocks, threads, 0, stream>>>(w_u4, s_h, x_i32, d_sx, d_sumx, d_Y, chunk_rows, row_offset, M_total, N, K); break;
        }
    }
    return check_cuda(cudaGetLastError(), "gemm_w4_q8_chunk launch");
}

struct PcieStreamer {
    uint8_t* d_w4[2];
    uint16_t* d_scales[2];
    size_t max_w4_bytes;
    size_t max_scales_bytes;
    cudaStream_t copy_stream;
    cudaStream_t comp_stream;
    cudaEvent_t copy_done[2];
    cudaEvent_t comp_done[2];
};

EXPORT void* gpu_pcie_streamer_create(size_t max_w4_bytes, size_t max_scales_bytes) {
    PcieStreamer* st = new PcieStreamer();
    st->max_w4_bytes = max_w4_bytes;
    st->max_scales_bytes = max_scales_bytes;
    for (int i = 0; i < 2; ++i) {
        st->d_w4[i] = nullptr;
        st->d_scales[i] = nullptr;
        st->copy_done[i] = nullptr;
        st->comp_done[i] = nullptr;
    }
    st->copy_stream = nullptr;
    st->comp_stream = nullptr;

    if (check_cuda(cudaStreamCreateWithFlags(&st->copy_stream, cudaStreamNonBlocking), "streamer copy_stream") ||
        check_cuda(cudaStreamCreateWithFlags(&st->comp_stream, cudaStreamNonBlocking), "streamer comp_stream")) {
        delete st;
        return nullptr;
    }

    for (int i = 0; i < 2; ++i) {
        if (check_cuda(cudaMalloc(&st->d_w4[i], max_w4_bytes), "streamer d_w4") ||
            check_cuda(cudaMalloc(&st->d_scales[i], max_scales_bytes), "streamer d_scales") ||
            check_cuda(cudaEventCreateWithFlags(&st->copy_done[i], cudaEventDisableTiming), "streamer copy_done") ||
            check_cuda(cudaEventCreateWithFlags(&st->comp_done[i], cudaEventDisableTiming), "streamer comp_done")) {
            for (int j = 0; j < 2; ++j) {
                if (st->d_w4[j]) cudaFree(st->d_w4[j]);
                if (st->d_scales[j]) cudaFree(st->d_scales[j]);
                if (st->copy_done[j]) cudaEventDestroy(st->copy_done[j]);
                if (st->comp_done[j]) cudaEventDestroy(st->comp_done[j]);
            }
            cudaStreamDestroy(st->copy_stream);
            cudaStreamDestroy(st->comp_stream);
            delete st;
            return nullptr;
        }
    }
    return (void*)st;
}

EXPORT void gpu_pcie_streamer_destroy(void* streamer_ptr) {
    if (!streamer_ptr) return;
    PcieStreamer* st = reinterpret_cast<PcieStreamer*>(streamer_ptr);
    for (int i = 0; i < 2; ++i) {
        if (st->d_w4[i]) cudaFree(st->d_w4[i]);
        if (st->d_scales[i]) cudaFree(st->d_scales[i]);
        if (st->copy_done[i]) cudaEventDestroy(st->copy_done[i]);
        if (st->comp_done[i]) cudaEventDestroy(st->comp_done[i]);
    }
    if (st->copy_stream) cudaStreamDestroy(st->copy_stream);
    if (st->comp_stream) cudaStreamDestroy(st->comp_stream);
    delete st;
}

EXPORT int gpu_gemm_w4_pcie_stream_q8(
    void* streamer_ptr,
    int num_matrices,
    const uint8_t* const* h_w4_pinned_list,
    const uint16_t* const* h_scales_pinned_list,
    const int8_t* const* d_Xq8_list,
    const float* const* d_sx_list,
    const int32_t* const* d_sumx_list,
    float* const* d_Y_list,
    const int* M_list,
    const int* N_list,
    const int* K_list, // optional per-matrix K; if nullptr uses uniform_K
    int uniform_K,
    int chunk_rows
) {
    PcieStreamer* st = reinterpret_cast<PcieStreamer*>(streamer_ptr);
    if (!st) return -1;

    int slab_idx = 0;
    for (int m_i = 0; m_i < num_matrices; ++m_i) {
        const int M = M_list[m_i];
        const int N = N_list[m_i];
        const int K = K_list ? K_list[m_i] : uniform_K;
        const int G = N >> 6;
        const size_t row_w4_bytes = (size_t)G * 32;
        const size_t row_s_bytes = (size_t)G * sizeof(uint16_t);
        const uint8_t* h_w4_base = h_w4_pinned_list[m_i];
        const uint16_t* h_s_base = h_scales_pinned_list[m_i];
        const int8_t* d_Xq8 = d_Xq8_list[m_i];
        const float* d_sx = d_sx_list[m_i];
        const int32_t* d_sumx = d_sumx_list[m_i];
        float* d_Y = d_Y_list[m_i];

        const int step = (chunk_rows > 0 && chunk_rows < M) ? chunk_rows : M;
        for (int row_off = 0; row_off < M; row_off += step) {
            const int cur_rows = (row_off + step <= M) ? step : (M - row_off);
            const size_t w4_bytes = (size_t)cur_rows * row_w4_bytes;
            const size_t s_bytes = (size_t)cur_rows * row_s_bytes;
            if (w4_bytes > st->max_w4_bytes || s_bytes > st->max_scales_bytes) {
                fprintf(stderr, "[CUDA ERROR] PCIe streamer buffer overflow: need %zu / %zu, have %zu / %zu\n",
                        w4_bytes, s_bytes, st->max_w4_bytes, st->max_scales_bytes);
                return -2;
            }

            const int slot = slab_idx & 1;
            if (slab_idx >= 2) {
                int rc = check_cuda(cudaStreamWaitEvent(st->copy_stream, st->comp_done[slot], 0), "wait comp_done");
                if (rc) return rc;
            }

            int rc = check_cuda(
                cudaMemcpyAsync(st->d_w4[slot], h_w4_base + (size_t)row_off * row_w4_bytes, w4_bytes, cudaMemcpyHostToDevice, st->copy_stream),
                "stream H2D w4"
            );
            if (rc) return rc;

            rc = check_cuda(
                cudaMemcpyAsync(st->d_scales[slot], h_s_base + (size_t)row_off * (size_t)G, s_bytes, cudaMemcpyHostToDevice, st->copy_stream),
                "stream H2D scales"
            );
            if (rc) return rc;

            rc = check_cuda(cudaEventRecord(st->copy_done[slot], st->copy_stream), "record copy_done");
            if (rc) return rc;

            rc = check_cuda(cudaStreamWaitEvent(st->comp_stream, st->copy_done[slot], 0), "wait copy_done");
            if (rc) return rc;

            rc = launch_w4_q8_chunk(st->d_w4[slot], st->d_scales[slot], d_Xq8, d_sx, d_sumx, d_Y, cur_rows, row_off, M, N, K, st->comp_stream);
            if (rc) return rc;

            rc = check_cuda(cudaEventRecord(st->comp_done[slot], st->comp_stream), "record comp_done");
            if (rc) return rc;

            slab_idx++;
        }
    }

    return check_cuda(cudaStreamSynchronize(st->comp_stream), "streamer final sync");
}
