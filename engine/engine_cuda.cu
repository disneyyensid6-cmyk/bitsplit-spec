// Bare-Metal CUDA sm_75 (RTX 2060 Super) Transformer + Zero-PCIe BitSplit-Spec Engine
// Supports BSPLIT v1 (ASYM16_G64 and SYM16_G64), Qwen2.5 (GQA + biases + NeoX RoPE + SwiGLU),
// Fused FWHT-64 + Q8_0 Quantizer, Native Turing __dp4a Q4 & W2_MSB GEMMs (K=1..8),
// and Strat-8 Zero-Copy Mapped CUDA Graph CPU+GPU Co-Execution.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#define EXPORT extern "C" __declspec(dllexport)
#define GROUP_SIZE 64

static inline int check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s: %s (%d)\n", msg, cudaGetErrorString(err), (int)err);
        return (int)err;
    }
    return 0;
}

// =============================================================================
// 1. Device, Memory, Streams, Mapped Buffers, CUDA Graphs
// =============================================================================

EXPORT int gpu_init_info(char* name_buf, int name_len, int* cc_major, int* cc_minor, int* sm_count, uint64_t* total_mem, uint64_t* free_mem) {
    int dev = 0;
    if (check_cuda(cudaSetDevice(dev), "cudaSetDevice")) return -1;
    cudaDeviceProp prop;
    if (check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties")) return -1;
    snprintf(name_buf, name_len, "%s", prop.name);
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    *sm_count = prop.multiProcessorCount;
    size_t f = 0, t = 0;
    if (check_cuda(cudaMemGetInfo(&f, &t), "cudaMemGetInfo")) return -1;
    *free_mem = (uint64_t)f;
    *total_mem = (uint64_t)t;
    return 0;
}

EXPORT int gpu_mem_info(uint64_t* free_mem, uint64_t* total_mem) {
    size_t f = 0, t = 0;
    if (check_cuda(cudaMemGetInfo(&f, &t), "cudaMemGetInfo")) return -1;
    *free_mem = (uint64_t)f;
    *total_mem = (uint64_t)t;
    return 0;
}

EXPORT void* gpu_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0) bytes = 64;
    if (check_cuda(cudaMalloc(&p, bytes), "cudaMalloc")) return nullptr;
    return p;
}

EXPORT void gpu_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

EXPORT int gpu_memset_zero(void* ptr, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemsetAsync(ptr, 0, bytes, (cudaStream_t)stream_ptr), "cudaMemsetAsync");
}

EXPORT void* gpu_alloc_pinned(size_t bytes) {
    void* h = nullptr;
    if (bytes == 0) bytes = 64;
    if (check_cuda(cudaHostAlloc(&h, bytes, cudaHostAllocDefault), "cudaHostAllocDefault")) return nullptr;
    return h;
}

EXPORT void gpu_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

EXPORT void* gpu_event_create() {
    cudaEvent_t ev = nullptr;
    if (check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate")) return nullptr;
    return (void*)ev;
}

EXPORT void gpu_event_destroy(void* ev) {
    if (ev) cudaEventDestroy((cudaEvent_t)ev);
}

EXPORT int gpu_event_record(void* ev, void* stream_ptr) {
    return check_cuda(cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream_ptr), "cudaEventRecord");
}

EXPORT int gpu_stream_wait_event(void* stream_ptr, void* ev) {
    return check_cuda(cudaStreamWaitEvent((cudaStream_t)stream_ptr, (cudaEvent_t)ev, 0), "cudaStreamWaitEvent");
}

EXPORT void* gpu_alloc_mapped(size_t bytes, void** dev_ptr_out) {
    void* h = nullptr;
    if (bytes == 0) bytes = 64;
    if (check_cuda(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAllocMapped")) return nullptr;
    if (check_cuda(cudaHostGetDevicePointer(dev_ptr_out, h, 0), "cudaHostGetDevicePointer")) {
        cudaFreeHost(h);
        return nullptr;
    }
    return h;
}

EXPORT void gpu_free_mapped(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

EXPORT int gpu_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

EXPORT int gpu_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

EXPORT int gpu_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream_ptr), "H2D async");
}

EXPORT int gpu_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream_ptr), "D2H async");
}

EXPORT int gpu_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream_ptr) {
    return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream_ptr), "D2D async");
}

EXPORT void* gpu_stream_create() {
    cudaStream_t s = nullptr;
    if (check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate")) return nullptr;
    return (void*)s;
}

EXPORT void gpu_stream_destroy(void* stream_ptr) {
    if (stream_ptr) cudaStreamDestroy((cudaStream_t)stream_ptr);
}

EXPORT int gpu_stream_sync(void* stream_ptr) {
    return check_cuda(cudaStreamSynchronize((cudaStream_t)stream_ptr), "cudaStreamSynchronize");
}

EXPORT void gpu_stream_flush(void* stream_ptr) {
    (void)cudaStreamQuery((cudaStream_t)stream_ptr);
}

EXPORT int gpu_graph_begin_capture(void* stream_ptr) {
    return check_cuda(cudaStreamBeginCapture((cudaStream_t)stream_ptr, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

EXPORT void* gpu_graph_end_capture(void* stream_ptr) {
    cudaGraph_t graph = nullptr;
    if (check_cuda(cudaStreamEndCapture((cudaStream_t)stream_ptr, &graph), "cudaStreamEndCapture")) return nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (check_cuda(err, "cudaGraphInstantiate")) return nullptr;
    return (void*)exec;
}

EXPORT int gpu_graph_launch(void* graph_exec, void* stream_ptr) {
    return check_cuda(cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream_ptr), "cudaGraphLaunch");
}

EXPORT void gpu_graph_destroy(void* graph_exec) {
    if (graph_exec) cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

// =============================================================================
// 2. Zero-Copy Flag Reset + Wait-and-Add-Delta + Fused Gate+Up SwiGLU (Strat 8)
// =============================================================================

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

__global__ void reset_dev_flags_kernel(uint32_t* d_done_cnt, uint32_t* d_go_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_done_cnt = 0u;
        *d_go_flag = 0u;
        __threadfence();
    }
}

EXPORT int gpu_reset_dev_flags(uint32_t* d_done_cnt, uint32_t* d_go_flag, void* stream_ptr) {
    reset_dev_flags_kernel<<<1, 1, 0, (cudaStream_t)stream_ptr>>>(d_done_cnt, d_go_flag);
    return check_cuda(cudaGetLastError(), "reset_dev_flags");
}

__device__ __forceinline__ void wait_cpu_flag_coop(
    const uint32_t* __restrict__ cpu_flag_dev,
    uint32_t* __restrict__ d_go_flag,
    uint32_t target_seq
) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        const long long max_cycles = 4000000000LL;
        if (blockIdx.x == 0) {
            while (ld_cv_u32(cpu_flag_dev) < target_seq) {
                __nanosleep(64);
                if ((clock64() - t0) > max_cycles) break;
            }
            __threadfence_system();
            *(volatile uint32_t*)d_go_flag = target_seq;
            __threadfence();
        } else {
            while (ld_cg_u32(d_go_flag) < target_seq) {
                __nanosleep(32);
                if ((clock64() - t0) > max_cycles) break;
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256)
wait_and_add_delta_mapped_kernel(
    float* __restrict__ y_out,
    const float* __restrict__ h_dy_dev,
    const float* __restrict__ residual,
    const uint32_t* __restrict__ cpu_flag_dev,
    uint32_t* __restrict__ d_go_flag,
    uint32_t target_seq,
    int total_elems
) {
    wait_cpu_flag_coop(cpu_flag_dev, d_go_flag, target_seq);

    const int vec_n = total_elems >> 2;
    const int stride = gridDim.x * blockDim.x;
    float4* y4 = reinterpret_cast<float4*>(y_out);
    const float4* d4 = reinterpret_cast<const float4*>(h_dy_dev);
    if (residual != nullptr) {
        const float4* r4 = reinterpret_cast<const float4*>(residual);
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vec_n; idx += stride) {
            float4 yv = y4[idx];
            float4 dv = ld_cv_f4(d4 + idx);
            float4 rv = r4[idx];
            yv.x = yv.x + dv.x + rv.x;
            yv.y = yv.y + dv.y + rv.y;
            yv.z = yv.z + dv.z + rv.z;
            yv.w = yv.w + dv.w + rv.w;
            y4[idx] = yv;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            for (int i = vec_n << 2; i < total_elems; ++i) {
                y_out[i] = y_out[i] + ld_cv_f32(h_dy_dev + i) + residual[i];
            }
        }
    } else {
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vec_n; idx += stride) {
            float4 yv = y4[idx];
            float4 dv = ld_cv_f4(d4 + idx);
            yv.x += dv.x;
            yv.y += dv.y;
            yv.z += dv.z;
            yv.w += dv.w;
            y4[idx] = yv;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            for (int i = vec_n << 2; i < total_elems; ++i) {
                y_out[i] += ld_cv_f32(h_dy_dev + i);
            }
        }
    }
}

EXPORT int gpu_wait_and_add_delta_mapped(
    float* y_out,
    const float* h_dy_dev,
    const float* residual,
    const uint32_t* cpu_flag_dev,
    uint32_t* d_go_flag,
    uint32_t target_seq,
    int total_elems,
    void* stream_ptr
) {
    const int vec_n = (total_elems >> 2) + 1;
    const int threads = 256;
    int blocks = (vec_n + threads - 1) / threads;
    int max_co_resident = get_cached_sm_count() - 2;
    if (max_co_resident < 1) max_co_resident = 1;
    if (blocks > max_co_resident) blocks = max_co_resident;
    if (blocks < 1) blocks = 1;
    wait_and_add_delta_mapped_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        y_out, h_dy_dev, residual, cpu_flag_dev, d_go_flag, target_seq, total_elems
    );
    return check_cuda(cudaGetLastError(), "wait_and_add_delta_mapped");
}

// Fused Phase-A Epilogue: wait for CPU Gate+Up LSB delta, add over PCIe (float4 ld.cv), compute SwiGLU directly into d_act!
__global__ void __launch_bounds__(256)
wait_and_add_gate_up_swiglu_mapped_kernel(
    const float* d_gate_msb,
    const float* __restrict__ d_up_msb,
    const float* __restrict__ h_dy_gate_dev,
    const float* __restrict__ h_dy_up_dev,
    float* d_act_out,
    const uint32_t* __restrict__ cpu_flag_dev,
    uint32_t* __restrict__ d_go_flag,
    uint32_t target_seq,
    int total_elems
) {
    wait_cpu_flag_coop(cpu_flag_dev, d_go_flag, target_seq);

    const int vec_n = total_elems >> 2;
    const int stride = gridDim.x * blockDim.x;
    const float4* gm4 = reinterpret_cast<const float4*>(d_gate_msb);
    const float4* um4 = reinterpret_cast<const float4*>(d_up_msb);
    const float4* dg4 = reinterpret_cast<const float4*>(h_dy_gate_dev);
    const float4* du4 = reinterpret_cast<const float4*>(h_dy_up_dev);
    float4* out4 = reinterpret_cast<float4*>(d_act_out);

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vec_n; idx += stride) {
        float4 gv = gm4[idx];
        float4 gd = ld_cv_f4(dg4 + idx);
        float4 uv = um4[idx];
        float4 ud = ld_cv_f4(du4 + idx);

        float g0 = gv.x + gd.x; float g1 = gv.y + gd.y; float g2 = gv.z + gd.z; float g3 = gv.w + gd.w;
        float4 res;
        res.x = (g0 / (1.0f + expf(-g0))) * (uv.x + ud.x);
        res.y = (g1 / (1.0f + expf(-g1))) * (uv.y + ud.y);
        res.z = (g2 / (1.0f + expf(-g2))) * (uv.z + ud.z);
        res.w = (g3 / (1.0f + expf(-g3))) * (uv.w + ud.w);
        out4[idx] = res;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = vec_n << 2; i < total_elems; ++i) {
            float g = d_gate_msb[i] + ld_cv_f32(h_dy_gate_dev + i);
            float u = d_up_msb[i] + ld_cv_f32(h_dy_up_dev + i);
            d_act_out[i] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

EXPORT int gpu_wait_and_add_gate_up_swiglu_mapped(
    const float* d_gate_msb,
    const float* d_up_msb,
    const float* h_dy_gate_dev,
    const float* h_dy_up_dev,
    float* d_act_out,
    const uint32_t* cpu_flag_dev,
    uint32_t* d_go_flag,
    uint32_t target_seq,
    int total_elems,
    void* stream_ptr
) {
    const int vec_n = (total_elems >> 2) + 1;
    const int threads = 256;
    int blocks = (vec_n + threads - 1) / threads;
    int max_co_resident = get_cached_sm_count() - 2;
    if (max_co_resident < 1) max_co_resident = 1;
    if (blocks > max_co_resident) blocks = max_co_resident;
    if (blocks < 1) blocks = 1;
    wait_and_add_gate_up_swiglu_mapped_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        d_gate_msb, d_up_msb, h_dy_gate_dev, h_dy_up_dev, d_act_out,
        cpu_flag_dev, d_go_flag, target_seq, total_elems
    );
    return check_cuda(cudaGetLastError(), "wait_and_add_gate_up_swiglu_mapped");
}

__global__ void __launch_bounds__(256)
add_delta_mapped_kernel(
    float* __restrict__ y_out,
    const float* __restrict__ h_dy_dev,
    const float* __restrict__ residual,
    int total_elems
) {
    const int vec_n = total_elems >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 yv = reinterpret_cast<float4*>(y_out)[idx];
        float4 dv = ld_cv_f4(reinterpret_cast<const float4*>(h_dy_dev) + idx);
        yv.x += dv.x; yv.y += dv.y; yv.z += dv.z; yv.w += dv.w;
        if (residual != nullptr) {
            float4 rv = reinterpret_cast<const float4*>(residual)[idx];
            yv.x += rv.x; yv.y += rv.y; yv.z += rv.z; yv.w += rv.w;
        }
        reinterpret_cast<float4*>(y_out)[idx] = yv;
    } else if (idx == vec_n) {
        for (int i = vec_n << 2; i < total_elems; ++i) {
            float v = y_out[i] + ld_cv_f32(h_dy_dev + i);
            if (residual != nullptr) v += residual[i];
            y_out[i] = v;
        }
    }
}

EXPORT int gpu_add_delta_mapped(float* y_out, const float* h_dy_dev, const float* residual, int total_elems, void* stream_ptr) {
    const int vec_n = (total_elems >> 2) + 1;
    const int threads = 256;
    const int blocks = (vec_n + threads - 1) / threads;
    add_delta_mapped_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(y_out, h_dy_dev, residual, total_elems);
    return check_cuda(cudaGetLastError(), "add_delta_mapped");
}

// =============================================================================
// 3. Transformer Utility Kernels: Embed Q4, RMSNorm, SwiGLU, Residual, Argmax
// =============================================================================

__global__ void embed_lookup_q4_kernel(
    const uint8_t* __restrict__ w4_data,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr if SYM
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_f32,
    int hidden,
    int K
) {
    int k = blockIdx.y;
    int g = blockIdx.x * blockDim.y + threadIdx.y;
    int G = hidden >> 6;
    if (k >= K || g >= G) return;

    int tok = token_ids[k];
    int row_g = tok * G + g;
    float s_g = __half2float(__ushort_as_half(scales_f16[row_g]));
    float z_g = (zeros_f16 != nullptr) ? __half2float(__ushort_as_half(zeros_f16[row_g])) : (-7.5f * s_g);

    const uint8_t* wptr = w4_data + ((size_t)row_g << 5);
    int j = threadIdx.x; // 0..31
    uint8_t b = wptr[j];
    float q0 = (float)(b & 0x0Fu);
    float q1 = (float)(b >> 4);

    float* out_row = out_f32 + (size_t)k * hidden + (g << 6);
    out_row[j]      = s_g * q0 + z_g;
    out_row[j + 32] = s_g * q1 + z_g;
}

EXPORT int gpu_embed_lookup_q4(
    const uint8_t* w4_data, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int32_t* d_token_ids, float* out_f32, int hidden, int K, void* stream_ptr
) {
    int G = hidden >> 6;
    dim3 threads(32, 4);
    dim3 grid((G + 3) / 4, K);
    embed_lookup_q4_kernel<<<grid, threads, 0, (cudaStream_t)stream_ptr>>>(
        w4_data, scales_f16, zeros_f16, d_token_ids, out_f32, hidden, K
    );
    return check_cuda(cudaGetLastError(), "embed_lookup_q4");
}

__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    int k = blockIdx.x;
    const float* xrow = x + (size_t)k * hidden;
    float* orow = out + (size_t)k * hidden;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = xrow[i];
        sum_sq += v * v;
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)hidden + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = xrow[i] * inv_rms * weight[i];
    }
}

EXPORT int gpu_rmsnorm(const float* x, const float* weight, float* out, int hidden, int K, float eps, void* stream_ptr) {
    rmsnorm_kernel<<<K, 256, 0, (cudaStream_t)stream_ptr>>>(x, weight, out, hidden, eps);
    return check_cuda(cudaGetLastError(), "rmsnorm");
}

__global__ void swiglu_kernel(
    const float* gate,
    const float* __restrict__ up,
    float* out,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

EXPORT int gpu_swiglu(const float* gate, const float* up, float* out, int total_elems, void* stream_ptr) {
    int threads = 256;
    int blocks = (total_elems + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(gate, up, out, total_elems);
    return check_cuda(cudaGetLastError(), "swiglu");
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int total_elems) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) dst[i] += src[i];
}

EXPORT int gpu_add_inplace(float* dst, const float* src, int total_elems, void* stream_ptr) {
    int threads = 256;
    int blocks = (total_elems + threads - 1) / threads;
    add_inplace_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(dst, src, total_elems);
    return check_cuda(cudaGetLastError(), "add_inplace");
}

// Argmax over K rows of [K, vocab_size] logits -> d_out_ids[K]
__global__ void argmax_f32_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab_size) {
    int k = blockIdx.x;
    const float* row = logits + (size_t)k * vocab_size;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? s_val[lane] : -3.402823466e+38f;
        int id = (lane < nw) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) out_ids[k] = id;
    }
}

EXPORT int gpu_argmax_f32(const float* logits, int32_t* d_out_ids, int vocab_size, int K, void* stream_ptr) {
    argmax_f32_kernel<<<K, 256, 0, (cudaStream_t)stream_ptr>>>(logits, d_out_ids, vocab_size);
    return check_cuda(cudaGetLastError(), "argmax_f32");
}

// =============================================================================
// 4. Qwen2.5 NeoX RoPE + FP16 KV-Cache Write + Causal GQA Attention
// =============================================================================

// Applies NeoX half-split RoPE to Q[K, n_heads, head_dim] and K_cur[K, n_kv_heads, head_dim],
// and writes K_cur and V_cur into kv_k_cache / kv_v_cache [max_ctx, n_kv_heads, head_dim] (FP16) at pos..pos+K-1
__global__ void rope_and_kv_write_kernel(
    float* __restrict__ q,             // [K, n_heads * head_dim]
    const float* __restrict__ k_in,    // [K, n_kv_heads * head_dim]
    const float* __restrict__ v_in,    // [K, n_kv_heads * head_dim]
    half* __restrict__ kv_k_cache,     // [max_ctx, n_kv_heads * head_dim]
    half* __restrict__ kv_v_cache,     // [max_ctx, n_kv_heads * head_dim]
    int n_heads,
    int n_kv_heads,
    int head_dim,
    const int* __restrict__ d_pos,
    int K,
    float rope_theta
) {
    int k = blockIdx.y;
    int h = blockIdx.x;
    int half_d = head_dim >> 1;
    int j = threadIdx.x;
    if (k >= K || j >= half_d) return;

    int pos = *d_pos;
    float freq = 1.0f / powf(rope_theta, (2.0f * (float)j) / (float)head_dim);
    float angle = (float)(pos + k) * freq;
    float c, s;
    __sincosf(angle, &s, &c);

    if (h < n_heads) {
        float* qh = q + ((size_t)k * n_heads + h) * head_dim;
        float x0 = qh[j];
        float x1 = qh[j + half_d];
        qh[j]          = x0 * c - x1 * s;
        qh[j + half_d] = x1 * c + x0 * s;
    }
    if (h < n_kv_heads) {
        int kv_stride = n_kv_heads * head_dim;
        const float* kh = k_in + (size_t)k * kv_stride + h * head_dim;
        const float* vh = v_in + (size_t)k * kv_stride + h * head_dim;
        half* dst_k = kv_k_cache + (size_t)(pos + k) * kv_stride + h * head_dim;
        half* dst_v = kv_v_cache + (size_t)(pos + k) * kv_stride + h * head_dim;

        float x0 = kh[j];
        float x1 = kh[j + half_d];
        dst_k[j]          = __float2half(x0 * c - x1 * s);
        dst_k[j + half_d] = __float2half(x1 * c + x0 * s);
        dst_v[j]          = __float2half(vh[j]);
        dst_v[j + half_d] = __float2half(vh[j + half_d]);
    }
}

EXPORT int gpu_rope_and_kv_write(
    float* q, const float* k_in, const float* v_in,
    void* kv_k_cache, void* kv_v_cache,
    int n_heads, int n_kv_heads, int head_dim, const int* d_pos, int K, float rope_theta, void* stream_ptr
) {
    int half_d = head_dim >> 1;
    dim3 grid(n_heads, K);
    rope_and_kv_write_kernel<<<grid, half_d, 0, (cudaStream_t)stream_ptr>>>(
        q, k_in, v_in, (half*)kv_k_cache, (half*)kv_v_cache,
        n_heads, n_kv_heads, head_dim, d_pos, K, rope_theta
    );
    return check_cuda(cudaGetLastError(), "rope_and_kv_write");
}

// Causal GQA Attention with online softmax (supports head_dim=64 or 128, any K, any pos up to max_ctx)
// 1 block per (head, tok), 128 threads = 4 warps; each warp sweeps strided kv positions and merges online softmax!
template <int HEAD_DIM>
__global__ void gqa_attention_kernel(
    const float* __restrict__ q,          // [K, n_heads * HEAD_DIM]
    const half* __restrict__ kv_k_cache,  // [max_ctx, n_kv_heads * HEAD_DIM]
    const half* __restrict__ kv_v_cache,  // [max_ctx, n_kv_heads * HEAD_DIM]
    float* __restrict__ out,              // [K, n_heads * HEAD_DIM]
    int n_heads,
    int n_kv_heads,
    const int* __restrict__ d_pos,
    int K
) {
    int h = blockIdx.x;
    int k = blockIdx.y;
    if (h >= n_heads || k >= K) return;

    int pos = *d_pos;
    int group_ratio = n_heads / n_kv_heads;
    int kvh = h / group_ratio;
    int kv_stride = n_kv_heads * HEAD_DIM;
    int seq_len = pos + k + 1;
    float scale = rsqrtf((float)HEAD_DIM);

    __shared__ float s_q[HEAD_DIM];
    int tid = threadIdx.x; // 0..127 (4 warps)
    const float* q_ptr = q + ((size_t)k * n_heads + h) * HEAD_DIM;
    for (int d = tid; d < HEAD_DIM; d += 128) {
        s_q[d] = q_ptr[d] * scale;
    }
    __syncthreads();

    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;  // 0..31
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32; // 2 for hd=64, 4 for hd=128

    float q_reg[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        q_reg[e] = s_q[lane + e * 32];
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float o_w[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) o_w[e] = 0.0f;

    for (int t = wid; t < seq_len; t += 4) {
        const half* kp = kv_k_cache + (size_t)t * kv_stride + kvh * HEAD_DIM;
        const half* vp = kv_v_cache + (size_t)t * kv_stride + kvh * HEAD_DIM;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            dot += q_reg[e] * __half2float(kp[lane + e * 32]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m_w, dot);
        float alpha = expf(m_w - m_new);
        float p_val = expf(dot - m_new);
        l_w = l_w * alpha + p_val;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            o_w[e] = o_w[e] * alpha + p_val * __half2float(vp[lane + e * 32]);
        }
        m_w = m_new;
    }

    // Merge 4 warps in shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][HEAD_DIM];

    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        s_o[wid][lane + e * 32] = o_w[e];
    }
    __syncthreads();

    if (wid == 0) {
        float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;
        float inv_l = 1.0f / (w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3]);

        float* out_ptr = out + ((size_t)k * n_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            int d = lane + e * 32;
            out_ptr[d] = (w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d]) * inv_l;
        }
    }
}

// Turing sm_75 FP16 Tensor Core MMA helper (16x8x8, FP16 inputs -> FP32 accumulate)
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// Native Turing FlashAttention-2 using mma.m16n8k8.f32.f16.f16.f32 (for K >= 16):
// 1 block = (q_head, 64 query tokens), 4 warps = 128 threads (1 warp = 16 query tokens).
// Union SMEM s_K / s_VT -> 27.6 KB total (2 blocks/SM in 64KB carveout), 0% bank conflicts,
// ZERO SMEM roundtrip for softmax P (exact register layout match between Q@K^T output and P@V input)!
template <int HEAD_DIM>
__global__ void __launch_bounds__(128, 2)
gqa_prefill_attn_kernel(
    const float* __restrict__ q,          // [K, n_heads * HEAD_DIM]
    const half* __restrict__ kv_k_cache,  // [max_ctx, n_kv_heads * HEAD_DIM]
    const half* __restrict__ kv_v_cache,  // [max_ctx, n_kv_heads * HEAD_DIM]
    float* __restrict__ out,              // [K, n_heads * HEAD_DIM]
    int n_heads,
    int n_kv_heads,
    const int* __restrict__ d_pos,
    int K
) {
    constexpr int BQ = 64;
    constexpr int BKV = 32;
    constexpr int D_STRIDE = HEAD_DIM + 8;     // 72 for hd=64, 136 for hd=128 -> 0% bank conflicts!
    constexpr int D_U32_STRIDE = D_STRIDE / 2; // 36 or 68
    constexpr int D_TILES = HEAD_DIM / 8;      // 8 for hd=64, 16 for hd=128
    constexpr int VT_STRIDE = 40;              // 40 halfs = 20 u32s -> 0% bank conflicts!
    constexpr int VT_U32_STRIDE = 20;

    __shared__ __align__(16) half s_Q[BQ][D_STRIDE];
    __shared__ __align__(16) union {
        half s_K[BKV][D_STRIDE];
        half s_VT[HEAD_DIM][VT_STRIDE];
    } u_kv;

    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;   // 0..31
    const int group_id = lane >> 2; // 0..7
    const int t4 = lane & 3;        // 0..3

    const int q_block_base = blockIdx.y * BQ;
    const int q_warp_base = q_block_base + wid * 16;
    const int k0 = q_warp_base + group_id;
    const int k1 = k0 + 8;

    const int pos = *d_pos;
    const int group_ratio = n_heads / n_kv_heads;
    const int kvh = h / group_ratio;
    const int kv_stride = n_kv_heads * HEAD_DIM;
    const int seq_len0 = pos + k0 + 1;
    const int seq_len1 = pos + k1 + 1;
    const int k_max = (q_block_base + BQ - 1 < K) ? (q_block_base + BQ - 1) : (K - 1);
    const int max_seq_len = pos + k_max + 1;
    const float scale = rsqrtf((float)HEAD_DIM);

    // 1. Load Q[BQ, HEAD_DIM] * scale -> s_Q (FP16) once per block!
    constexpr int Q_PAIRS = (BQ * HEAD_DIM) / 2;
    for (int idx = tid; idx < Q_PAIRS; idx += 128) {
        const int r = idx / (HEAD_DIM / 2);
        const int c2 = idx - r * (HEAD_DIM / 2);
        const int gk = q_block_base + r;
        half2 hv = __floats2half2_rn(0.0f, 0.0f);
        if (gk < K) {
            const float2 fv = *reinterpret_cast<const float2*>(q + ((size_t)gk * n_heads + h) * HEAD_DIM + c2 * 2);
            hv = __floats2half2_rn(fv.x * scale, fv.y * scale);
        }
        reinterpret_cast<half2*>(&s_Q[r][0])[c2] = hv;
    }
    __syncthreads();

    const uint32_t* s_Q_u32 = reinterpret_cast<const uint32_t*>(&s_Q[0][0]);
    const uint32_t* s_K_u32 = reinterpret_cast<const uint32_t*>(&u_kv.s_K[0][0]);
    const uint32_t* s_VT_u32 = reinterpret_cast<const uint32_t*>(&u_kv.s_VT[0][0]);

    float o[D_TILES][4];
    #pragma unroll
    for (int di = 0; di < D_TILES; ++di) {
        o[di][0] = 0.0f; o[di][1] = 0.0f; o[di][2] = 0.0f; o[di][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    constexpr int U4_PER_KV = HEAD_DIM / 8; // 8 for hd=64, 16 for hd=128
    constexpr int TOTAL_K_U4 = BKV * U4_PER_KV;
    constexpr int KV_PAIRS_PER_ROW = HEAD_DIM / 2;

    for (int kv_base = 0; kv_base < max_seq_len; kv_base += BKV) {
        // 2A. Cooperative 128-bit load K[kv_base..kv_base+32, HEAD_DIM] into u_kv.s_K
        #pragma unroll
        for (int idx = tid; idx < TOTAL_K_U4; idx += 128) {
            const int r = idx / U4_PER_KV;
            const int c = idx - r * U4_PER_KV;
            const int t_pos = kv_base + r;
            uint4 vk = make_uint4(0u, 0u, 0u, 0u);
            if (t_pos < max_seq_len) {
                const size_t off = (size_t)t_pos * kv_stride + (size_t)kvh * HEAD_DIM;
                vk = __ldg(reinterpret_cast<const uint4*>(kv_k_cache + off) + c);
            }
            reinterpret_cast<uint4*>(&u_kv.s_K[r][0])[c] = vk;
        }
        __syncthreads();

        // 2B. Q[16, HEAD_DIM] @ K[32, HEAD_DIM]^T -> s[4][4] via mma.m16n8k8!
        float s[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s[ni][0] = 0.0f; s[ni][1] = 0.0f; s[ni][2] = 0.0f; s[ni][3] = 0.0f;
        }
        const int qr0 = wid * 16 + group_id;
        const int qr1 = qr0 + 8;
        #pragma unroll
        for (int dk = 0; dk < D_TILES; ++dk) {
            const int ku = dk * 4 + t4;
            const uint32_t qa0 = s_Q_u32[qr0 * D_U32_STRIDE + ku];
            const uint32_t qa1 = s_Q_u32[qr1 * D_U32_STRIDE + ku];
            const uint32_t kb0 = s_K_u32[( 0 + group_id) * D_U32_STRIDE + ku];
            const uint32_t kb1 = s_K_u32[( 8 + group_id) * D_U32_STRIDE + ku];
            const uint32_t kb2 = s_K_u32[(16 + group_id) * D_U32_STRIDE + ku];
            const uint32_t kb3 = s_K_u32[(24 + group_id) * D_U32_STRIDE + ku];
            mma_m16n8k8_f32_f16(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, kb0, s[0][0], s[0][1], s[0][2], s[0][3]);
            mma_m16n8k8_f32_f16(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, kb1, s[1][0], s[1][1], s[1][2], s[1][3]);
            mma_m16n8k8_f32_f16(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, kb2, s[2][0], s[2][1], s[2][2], s[2][3]);
            mma_m16n8k8_f32_f16(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, kb3, s[3][0], s[3][1], s[3][2], s[3][3]);
        }
        __syncthreads();

        // 2C. Cooperative load + transpose V[kv_base..kv_base+32, HEAD_DIM] -> u_kv.s_VT[HEAD_DIM][BKV]
        for (int idx = tid; idx < BKV * KV_PAIRS_PER_ROW; idx += 128) {
            const int r = idx / KV_PAIRS_PER_ROW;
            const int c2 = idx - r * KV_PAIRS_PER_ROW;
            const int t_pos = kv_base + r;
            half2 hv = __floats2half2_rn(0.0f, 0.0f);
            if (t_pos < max_seq_len) {
                const size_t off = (size_t)t_pos * kv_stride + (size_t)kvh * HEAD_DIM;
                hv = __ldg(reinterpret_cast<const half2*>(kv_v_cache + off) + c2);
            }
            u_kv.s_VT[c2 * 2 + 0][r] = __low2half(hv);
            u_kv.s_VT[c2 * 2 + 1][r] = __high2half(hv);
        }

        // 2D. Causal Mask + Online Softmax in Registers (overlaps with V global loads!)
        float m_blk0 = -1e30f;
        float m_blk1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = kv_base + ni * 8 + t4 * 2;
            const int c1 = c0 + 1;
            if (c0 >= seq_len0) s[ni][0] = -1e30f;
            if (c1 >= seq_len0) s[ni][1] = -1e30f;
            if (c0 >= seq_len1) s[ni][2] = -1e30f;
            if (c1 >= seq_len1) s[ni][3] = -1e30f;
            m_blk0 = fmaxf(m_blk0, fmaxf(s[ni][0], s[ni][1]));
            m_blk1 = fmaxf(m_blk1, fmaxf(s[ni][2], s[ni][3]));
        }
        // Only 2 shuffles across the 4 threads sharing each row!
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xFFFFFFFFu, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xFFFFFFFFu, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xFFFFFFFFu, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xFFFFFFFFu, m_blk1, 2));

        const float m_new0 = fmaxf(m0, m_blk0);
        const float m_new1 = fmaxf(m1, m_blk1);
        const float alpha0 = (m0 > -1e29f) ? __expf(m0 - m_new0) : 0.0f;
        const float alpha1 = (m1 > -1e29f) ? __expf(m1 - m_new1) : 0.0f;

        uint32_t p_a0[4], p_a1[4];
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = kv_base + ni * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float p00 = (c0 < seq_len0) ? __expf(s[ni][0] - m_new0) : 0.0f;
            const float p01 = (c1 < seq_len0) ? __expf(s[ni][1] - m_new0) : 0.0f;
            const float p10 = (c0 < seq_len1) ? __expf(s[ni][2] - m_new1) : 0.0f;
            const float p11 = (c1 < seq_len1) ? __expf(s[ni][3] - m_new1) : 0.0f;
            p_sum0 += p00 + p01;
            p_sum1 += p10 + p11;
            half2 h0 = __floats2half2_rn(p00, p01);
            half2 h1 = __floats2half2_rn(p10, p11);
            p_a0[ni] = *reinterpret_cast<uint32_t*>(&h0);
            p_a1[ni] = *reinterpret_cast<uint32_t*>(&h1);
        }
        p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);

        l0 = l0 * alpha0 + p_sum0;
        l1 = l1 * alpha1 + p_sum1;
        m0 = m_new0;
        m1 = m_new1;

        #pragma unroll
        for (int di = 0; di < D_TILES; ++di) {
            o[di][0] *= alpha0; o[di][1] *= alpha0;
            o[di][2] *= alpha1; o[di][3] *= alpha1;
        }
        __syncthreads();

        // 2E. P[16, 32] @ V[32, HEAD_DIM] -> o[D_TILES][4] via mma.m16n8k8!
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t a0 = p_a0[kt];
            const uint32_t a1 = p_a1[kt];
            const int ku = kt * 4 + t4;
            #pragma unroll
            for (int di = 0; di < D_TILES; ++di) {
                const uint32_t vb = s_VT_u32[(di * 8 + group_id) * VT_U32_STRIDE + ku];
                mma_m16n8k8_f32_f16(o[di][0], o[di][1], o[di][2], o[di][3], a0, a1, vb, o[di][0], o[di][1], o[di][2], o[di][3]);
            }
        }
        __syncthreads();
    }

    // 3. Final normalize and store O[16, HEAD_DIM]
    if (k0 < K) {
        const float inv0 = 1.0f / l0;
        float* op0 = out + ((size_t)k0 * n_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int di = 0; di < D_TILES; ++di) {
            op0[di * 8 + t4 * 2 + 0] = o[di][0] * inv0;
            op0[di * 8 + t4 * 2 + 1] = o[di][1] * inv0;
        }
    }
    if (k1 < K) {
        const float inv1 = 1.0f / l1;
        float* op1 = out + ((size_t)k1 * n_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int di = 0; di < D_TILES; ++di) {
            op1[di * 8 + t4 * 2 + 0] = o[di][2] * inv1;
            op1[di * 8 + t4 * 2 + 1] = o[di][3] * inv1;
        }
    }
}

static void init_gqa_mma_carveout() {
    static bool done = false;
    if (!done) {
        done = true;
        cudaFuncSetAttribute(gqa_prefill_attn_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(gqa_prefill_attn_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

EXPORT int gpu_gqa_attention(
    const float* q, const void* kv_k_cache, const void* kv_v_cache, float* out,
    int n_heads, int n_kv_heads, int head_dim, const int* d_pos, int K, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    if (K >= 16) {
        init_gqa_mma_carveout();
        dim3 grid(n_heads, (K + 63) / 64);
        if (head_dim == 64) {
            gqa_prefill_attn_kernel<64><<<grid, 128, 0, s>>>(q, (const half*)kv_k_cache, (const half*)kv_v_cache, out, n_heads, n_kv_heads, d_pos, K);
        } else if (head_dim == 128) {
            gqa_prefill_attn_kernel<128><<<grid, 128, 0, s>>>(q, (const half*)kv_k_cache, (const half*)kv_v_cache, out, n_heads, n_kv_heads, d_pos, K);
        } else {
            fprintf(stderr, "Unsupported head_dim=%d\n", head_dim);
            return -1;
        }
        return check_cuda(cudaGetLastError(), "gqa_prefill_attn");
    }
    dim3 grid(n_heads, K);
    if (head_dim == 64) {
        gqa_attention_kernel<64><<<grid, 128, 0, s>>>(q, (const half*)kv_k_cache, (const half*)kv_v_cache, out, n_heads, n_kv_heads, d_pos, K);
    } else if (head_dim == 128) {
        gqa_attention_kernel<128><<<grid, 128, 0, s>>>(q, (const half*)kv_k_cache, (const half*)kv_v_cache, out, n_heads, n_kv_heads, d_pos, K);
    } else {
        fprintf(stderr, "Unsupported head_dim=%d\n", head_dim);
        return -1;
    }
    return check_cuda(cudaGetLastError(), "gqa_attention");
}

// =============================================================================
// 5. Group-64 Q8_0 Quantizer (Plain + Fused FWHT-64 + Zero-Copy Mapped Signal)
// =============================================================================

// Plain group-64 Q8_0 quantizer (for Attention & LM-head): 1 warp per group of 64 floats
__global__ void quantize_x_q8_kernel(
    const float* __restrict__ x_f32,
    int8_t* __restrict__ xq8,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sumx_out,
    int total_groups
) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    int lane = threadIdx.x & 31;
    const float* xg = x_f32 + (size_t)g * 64;

    float v0 = xg[lane];
    float v1 = xg[lane + 32];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    float sx = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv_sx = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;

    int q0 = __float2int_rn(v0 * inv_sx);
    int q1 = __float2int_rn(v1 * inv_sx);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));

    int8_t* og = xq8 + (size_t)g * 64;
    og[lane] = (int8_t)q0;
    og[lane + 32] = (int8_t)q1;

    int sum = q0 + q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) {
        sx_out[g] = sx;
        sumx_out[g] = sum;
    }
}

EXPORT int gpu_quantize_x_q8(const float* x_f32, int8_t* xq8, float* sx_out, int32_t* sumx_out, int N, int K, void* stream_ptr) {
    int total_groups = K * (N >> 6);
    int warps_per_block = 4;
    int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    quantize_x_q8_kernel<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream_ptr>>>(x_f32, xq8, sx_out, sumx_out, total_groups);
    return check_cuda(cudaGetLastError(), "quantize_x_q8");
}

// Pure-register 64-point normalized FWHT helper (1 warp = 32 lanes, each holds (v0 = x[lane], v1 = x[lane+32]))
__device__ __forceinline__ void warp_fwht64(float& v0, float& v1) {
    // Stage 1..5: stride 1, 2, 4, 8, 16 within v0 and v1 independently
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        int sign = (threadIdx.x & s) ? -1 : 1;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        v0 = (sign > 0) ? (v0 + p0) : (p0 - v0);
        v1 = (sign > 0) ? (v1 + p1) : (p1 - v1);
    }
    // Stage 6: stride 32 (between v0 and v1) + normalize by 1/8 = 0.125f
    float a = (v0 + v1) * 0.125f;
    float b = (v0 - v1) * 0.125f;
    v0 = a;
    v1 = b;
}

// Fused FWHT-64 + Group-64 Q8_0 Quantizer (optionally dual-writes to zero-copy mapped host buffer & signals host flag!)
__global__ void fwht64_quantize_q8_mapped_kernel(
    const float* __restrict__ x_f32,
    int8_t* __restrict__ d_xq8,
    float* __restrict__ d_sx,
    int32_t* __restrict__ d_sumx,
    int8_t* __restrict__ h_xq8_dev,      // nullptr for GPU-only Draft!
    float* __restrict__ h_sx_dev,
    int32_t* __restrict__ h_sumx_dev,
    uint32_t* __restrict__ d_done_cnt,   // nullptr if no signal
    volatile uint32_t* __restrict__ h_gpu_flag_dev,
    uint32_t seq_val,
    int total_groups
) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;

    if (g < total_groups) {
        const float* xg = x_f32 + (size_t)g * 64;
        float v0 = xg[lane];
        float v1 = xg[lane + 32];
        warp_fwht64(v0, v1);

        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

        float sx = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv_sx = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;

        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sx)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sx)));

        int8_t* dg = d_xq8 + (size_t)g * 64;
        dg[lane] = (int8_t)q0;
        dg[lane + 32] = (int8_t)q1;

        int sum = q0 + q1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        if (lane == 0) {
            d_sx[g] = sx;
            d_sumx[g] = sum;
        }

        if (h_xq8_dev != nullptr) {
            // Pack 4 int8s per uint32 via warp shuffle? Simpler & fast: coalesced byte writes to WC mapped buffer (small 4-64KB!)
            int8_t* hg = h_xq8_dev + (size_t)g * 64;
            hg[lane] = (int8_t)q0;
            hg[lane + 32] = (int8_t)q1;
            if (lane == 0) {
                h_sx_dev[g] = sx;
                h_sumx_dev[g] = sum;
            }
        }
    }

    if (d_done_cnt != nullptr && h_gpu_flag_dev != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            uint32_t finished = atomicAdd(d_done_cnt, 1u) + 1u;
            if (finished == (uint32_t)gridDim.x) {
                *d_done_cnt = 0u;
                *h_gpu_flag_dev = seq_val;
                __threadfence_system();
            }
        }
    }
}

EXPORT int gpu_fwht64_quantize_q8(
    const float* x_f32, int8_t* d_xq8, float* d_sx, int32_t* d_sumx,
    int N, int K, void* stream_ptr
) {
    int total_groups = K * (N >> 6);
    int warps_per_block = 4;
    int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    fwht64_quantize_q8_mapped_kernel<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream_ptr>>>(
        x_f32, d_xq8, d_sx, d_sumx, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, total_groups
    );
    return check_cuda(cudaGetLastError(), "fwht64_quantize_q8");
}

EXPORT int gpu_fwht64_quantize_q8_mapped(
    const float* x_f32,
    int8_t* d_xq8, float* d_sx, int32_t* d_sumx,
    int8_t* h_xq8_dev, float* h_sx_dev, int32_t* h_sumx_dev,
    uint32_t* d_done_cnt, uint32_t* h_gpu_flag_dev, uint32_t seq_val,
    int N, int K, void* stream_ptr
) {
    int total_groups = K * (N >> 6);
    int warps_per_block = 4;
    int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    fwht64_quantize_q8_mapped_kernel<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream_ptr>>>(
        x_f32, d_xq8, d_sx, d_sumx, h_xq8_dev, h_sx_dev, h_sumx_dev,
        d_done_cnt, h_gpu_flag_dev, seq_val, total_groups
    );
    return check_cuda(cudaGetLastError(), "fwht64_quantize_q8_mapped");
}

// =============================================================================
// 6. Native Turing __dp4a Q4_G64 GEMM (Attention Q/K/V/O + LM Head, K=1..8)
//    TURBO V2: 8 warps/block + Bank-Conflict-Free Transposed SMEM X_q8 caching
//    + Low-Register 4-Step Unpacking -> saturates GDDR6 (300+ GB/s on sm_75)!
// =============================================================================

constexpr int GEMM_WARPS_PER_BLOCK = 8;

template <int K_BATCH>
__global__ void __launch_bounds__(GEMM_WARPS_PER_BLOCK * 32)
gemm_q4_q8_kernel(
    const uint8_t* __restrict__ w4_data,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr => SYM16 (-7.5*s)
    const int8_t* __restrict__ xq8,         // [K, N]
    const float* __restrict__ sx,           // [K, G]
    const int32_t* __restrict__ sumx,       // [K, G]
    const float* __restrict__ bias,         // optional [M]
    const float* __restrict__ residual,     // optional [K, M]
    float* __restrict__ y_out,              // [K, M]
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx[K_BATCH][32];
    __shared__ float smem_sx_sumx[K_BATCH][32];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * GEMM_WARPS_PER_BLOCK + wid;
    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = reinterpret_cast<const uint4*>(w4_data + (size_t)row * G * 32);
    const uint16_t* s_row = scales_f16 + (size_t)row * G;
    const uint16_t* z_row = (zeros_f16 != nullptr) ? (zeros_f16 + (size_t)row * G) : nullptr;
    const int32_t* x_i32_base = reinterpret_cast<const int32_t*>(xq8);

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = x_i32_base + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += GEMM_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx_k = sx[(size_t)k * (size_t)G + g_base + tid];
                const float sm_k = (float)sumx[(size_t)k * (size_t)G + g_base + tid];
                smem_sx[k][tid] = sx_k;
                smem_sx_sumx[k][tid] = sx_k * sm_k;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 lo_v = __ldg(w_row + 2 * g);
            const uint4 hi_v = __ldg(w_row + 2 * g + 1);
            const float s_g = __half2float(__ushort_as_half(__ldg(s_row + g)));
            const float z_g = (z_row != nullptr) ? __half2float(__ushort_as_half(__ldg(z_row + g))) : (-7.5f * s_g);

            int32_t dot[K_BATCH];
            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

            // Step 0: lo_v low nibbles -> words 0..3
            {
                const int32_t q0 = (int32_t)(lo_v.x & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)(lo_v.y & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)(lo_v.z & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)(lo_v.w & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][0][lane], d);
                    d = __dp4a(q1, smem_xq[k][1][lane], d);
                    d = __dp4a(q2, smem_xq[k][2][lane], d);
                    d = __dp4a(q3, smem_xq[k][3][lane], d);
                    dot[k] = d;
                }
            }
            // Step 1: hi_v low nibbles -> words 4..7
            {
                const int32_t q0 = (int32_t)(hi_v.x & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)(hi_v.y & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)(hi_v.z & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)(hi_v.w & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][4][lane], d);
                    d = __dp4a(q1, smem_xq[k][5][lane], d);
                    d = __dp4a(q2, smem_xq[k][6][lane], d);
                    d = __dp4a(q3, smem_xq[k][7][lane], d);
                    dot[k] = d;
                }
            }
            // Step 2: lo_v high nibbles -> words 8..11
            {
                const int32_t q0 = (int32_t)((lo_v.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)((lo_v.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)((lo_v.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)((lo_v.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][8][lane], d);
                    d = __dp4a(q1, smem_xq[k][9][lane], d);
                    d = __dp4a(q2, smem_xq[k][10][lane], d);
                    d = __dp4a(q3, smem_xq[k][11][lane], d);
                    dot[k] = d;
                }
            }
            // Step 3: hi_v high nibbles -> words 12..15
            {
                const int32_t q0 = (int32_t)((hi_v.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1 = (int32_t)((hi_v.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q2 = (int32_t)((hi_v.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q3 = (int32_t)((hi_v.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int k = 0; k < K_BATCH; ++k) {
                    int32_t d = dot[k];
                    d = __dp4a(q0, smem_xq[k][12][lane], d);
                    d = __dp4a(q1, smem_xq[k][13][lane], d);
                    d = __dp4a(q2, smem_xq[k][14][lane], d);
                    d = __dp4a(q3, smem_xq[k][15][lane], d);
                    dot[k] = d;
                }
            }

            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) {
                acc[k] = fmaf(s_g * smem_sx[k][lane], (float)dot[k], fmaf(z_g, smem_sx_sumx[k][lane], acc[k]));
            }
        }
        __syncthreads();
    }

    if (row < M) {
        const float b_val = (bias != nullptr) ? __ldg(bias + row) : 0.0f;
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                float res = v + b_val;
                if (residual != nullptr) res += residual[(size_t)k * M + row];
                y_out[(size_t)k * M + row] = res;
            }
        }
    }
}

EXPORT int gpu_gemm_q4_q8(
    const uint8_t* w4_data, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int8_t* xq8, const float* sx, const int32_t* sumx,
    const float* bias, const float* residual, float* y_out,
    int M, int N, int K, void* stream_ptr
) {
    const int blocks = (M + GEMM_WARPS_PER_BLOCK - 1) / GEMM_WARPS_PER_BLOCK;
    const int threads = GEMM_WARPS_PER_BLOCK * 32;
    cudaStream_t s = (cudaStream_t)stream_ptr;
    switch (K) {
        case 1: gemm_q4_q8_kernel<1><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 2: gemm_q4_q8_kernel<2><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 3: gemm_q4_q8_kernel<3><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 4: gemm_q4_q8_kernel<4><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 5: gemm_q4_q8_kernel<5><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 6: gemm_q4_q8_kernel<6><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 7: gemm_q4_q8_kernel<7><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        case 8: gemm_q4_q8_kernel<8><<<blocks, threads, 0, s>>>(w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N); break;
        default: fprintf(stderr, "Unsupported Q4 K=%d\n", K); return -1;
    }
    return check_cuda(cudaGetLastError(), "gemm_q4_q8");
}

// =============================================================================
// 7. Native Turing __dp4a W2_MSB_G64 GEMM (BitSplit MLP Gate/Up/Down, K=1..8)
//    TURBO V2: 8 warps/block + Bank-Conflict-Free Transposed SMEM X_q8 caching
//    + Low-Register p=0..3 Unpacking (matches exp2_bench 250+ GB/s sm_75 kernel!)
// =============================================================================

template <int K_BATCH>
__global__ void __launch_bounds__(GEMM_WARPS_PER_BLOCK * 32)
gemm_w2_msb_q8_kernel(
    const uint8_t* __restrict__ w2_msb,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr => SYM16
    const int8_t* __restrict__ xq8,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumx,
    const float* __restrict__ residual,     // optional [K, M]
    float* __restrict__ y_out,              // [K, M]
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx4[K_BATCH][32];
    __shared__ float smem_sx_sumx[K_BATCH][32];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * GEMM_WARPS_PER_BLOCK + wid;
    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;

    const uint4* w_row = reinterpret_cast<const uint4*>(w2_msb + (size_t)row * G * 16);
    const uint16_t* s_row = scales_f16 + (size_t)row * G;
    const uint16_t* z_row = (zeros_f16 != nullptr) ? (zeros_f16 + (size_t)row * G) : nullptr;
    const int32_t* x_i32_base = reinterpret_cast<const int32_t*>(xq8);

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = x_i32_base + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += GEMM_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx_k = sx[(size_t)k * (size_t)G + g_base + tid];
                const float sm_k = (float)sumx[(size_t)k * (size_t)G + g_base + tid];
                smem_sx4[k][tid] = 4.0f * sx_k;
                smem_sx_sumx[k][tid] = sx_k * sm_k;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wv = __ldg(w_row + g);
            const float s_g = __half2float(__ushort_as_half(__ldg(s_row + g)));
            const float offset_coeff = (z_row != nullptr)
                ? (1.5f * s_g + __half2float(__ushort_as_half(__ldg(z_row + g))))
                : (-6.0f * s_g);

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
                acc[k] = fmaf(s_g * smem_sx4[k][lane], (float)dot[k], fmaf(offset_coeff, smem_sx_sumx[k][lane], acc[k]));
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                if (residual != nullptr) v += residual[(size_t)k * M + row];
                y_out[(size_t)k * M + row] = v;
            }
        }
    }
}

EXPORT int gpu_gemm_w2_msb_q8(
    const uint8_t* w2_msb, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int8_t* xq8, const float* sx, const int32_t* sumx,
    const float* residual, float* y_out,
    int M, int N, int K, void* stream_ptr
) {
    const int blocks = (M + GEMM_WARPS_PER_BLOCK - 1) / GEMM_WARPS_PER_BLOCK;
    const int threads = GEMM_WARPS_PER_BLOCK * 32;
    cudaStream_t s = (cudaStream_t)stream_ptr;
    switch (K) {
        case 1: gemm_w2_msb_q8_kernel<1><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 2: gemm_w2_msb_q8_kernel<2><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 3: gemm_w2_msb_q8_kernel<3><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 4: gemm_w2_msb_q8_kernel<4><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 5: gemm_w2_msb_q8_kernel<5><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 6: gemm_w2_msb_q8_kernel<6><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 7: gemm_w2_msb_q8_kernel<7><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 8: gemm_w2_msb_q8_kernel<8><<<blocks, threads, 0, s>>>(w2_msb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        default: fprintf(stderr, "Unsupported W2_MSB K=%d\n", K); return -1;
    }
    return check_cuda(cudaGetLastError(), "gemm_w2_msb_q8");
}

// =============================================================================
// 8. Fused Full 4-bit Reconstructed Split-Plane GEMM (W_MSB + W_LSB both in VRAM!)
//    Used by Adaptive Sandwich BitSplit (--gpu-lsb-layers N) for edge layers that fit
//    in free VRAM headroom: ZERO extra byte repacking, 100% bit-exact W_4 = 4*W_MSB + W_LSB!
// =============================================================================

template <int K_BATCH>
__global__ void __launch_bounds__(GEMM_WARPS_PER_BLOCK * 32)
gemm_w2_full_q8_kernel(
    const uint8_t* __restrict__ w2_msb,
    const uint8_t* __restrict__ w2_lsb,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr => SYM16
    const int8_t* __restrict__ xq8,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumx,
    const float* __restrict__ residual,     // optional [K, M]
    float* __restrict__ y_out,              // [K, M]
    int M,
    int N
) {
    __shared__ int32_t smem_xq[K_BATCH][16][33];
    __shared__ float smem_sx[K_BATCH][32];
    __shared__ float smem_sx_sumx[K_BATCH][32];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * GEMM_WARPS_PER_BLOCK + wid;
    const int G = N >> 6;
    const int X_STRIDE_I32 = G << 4;

    const uint4* wm_row = reinterpret_cast<const uint4*>(w2_msb + (size_t)row * G * 16);
    const uint4* wl_row = reinterpret_cast<const uint4*>(w2_lsb + (size_t)row * G * 16);
    const uint16_t* s_row = scales_f16 + (size_t)row * G;
    const uint16_t* z_row = (zeros_f16 != nullptr) ? (zeros_f16 + (size_t)row * G) : nullptr;
    const int32_t* x_i32_base = reinterpret_cast<const int32_t*>(xq8);

    float acc[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) acc[k] = 0.0f;

    for (int g_base = 0; g_base < G; g_base += 32) {
        const int g_cnt = (g_base + 32 <= G) ? 32 : (G - g_base);
        const int total_words = g_cnt << 4;

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            const int32_t* xk = x_i32_base + (size_t)k * (size_t)X_STRIDE_I32 + ((size_t)g_base << 4);
            for (int idx = tid; idx < total_words; idx += GEMM_WARPS_PER_BLOCK * 32) {
                smem_xq[k][idx & 15][idx >> 4] = xk[idx];
            }
            if (tid < g_cnt) {
                const float sx_k = sx[(size_t)k * (size_t)G + g_base + tid];
                const float sm_k = (float)sumx[(size_t)k * (size_t)G + g_base + tid];
                smem_sx[k][tid] = sx_k;
                smem_sx_sumx[k][tid] = sx_k * sm_k;
            }
        }
        __syncthreads();

        if (row < M && lane < g_cnt) {
            const int g = g_base + lane;
            const uint4 wm = __ldg(wm_row + g);
            const uint4 wl = __ldg(wl_row + g);
            const float s_g = __half2float(__ushort_as_half(__ldg(s_row + g)));
            const float z_g = (z_row != nullptr)
                ? __half2float(__ushort_as_half(__ldg(z_row + g)))
                : (-7.5f * s_g);

            int32_t dot[K_BATCH];
            #pragma unroll
            for (int k = 0; k < K_BATCH; ++k) dot[k] = 0;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const int32_t q0 = (int32_t)((((wm.x >> sh) & 0x03030303u) << 2) | ((wl.x >> sh) & 0x03030303u));
                const int32_t q1 = (int32_t)((((wm.y >> sh) & 0x03030303u) << 2) | ((wl.y >> sh) & 0x03030303u));
                const int32_t q2 = (int32_t)((((wm.z >> sh) & 0x03030303u) << 2) | ((wl.z >> sh) & 0x03030303u));
                const int32_t q3 = (int32_t)((((wm.w >> sh) & 0x03030303u) << 2) | ((wl.w >> sh) & 0x03030303u));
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
                acc[k] = fmaf(s_g * smem_sx[k][lane], (float)dot[k], fmaf(z_g, smem_sx_sumx[k][lane], acc[k]));
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                if (residual != nullptr) v += residual[(size_t)k * M + row];
                y_out[(size_t)k * M + row] = v;
            }
        }
    }
}

EXPORT int gpu_gemm_w2_full_q8(
    const uint8_t* w2_msb, const uint8_t* w2_lsb, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int8_t* xq8, const float* sx, const int32_t* sumx,
    const float* residual, float* y_out,
    int M, int N, int K, void* stream_ptr
) {
    const int blocks = (M + GEMM_WARPS_PER_BLOCK - 1) / GEMM_WARPS_PER_BLOCK;
    const int threads = GEMM_WARPS_PER_BLOCK * 32;
    cudaStream_t s = (cudaStream_t)stream_ptr;
    switch (K) {
        case 1: gemm_w2_full_q8_kernel<1><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 2: gemm_w2_full_q8_kernel<2><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 3: gemm_w2_full_q8_kernel<3><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 4: gemm_w2_full_q8_kernel<4><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 5: gemm_w2_full_q8_kernel<5><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 6: gemm_w2_full_q8_kernel<6><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 7: gemm_w2_full_q8_kernel<7><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        case 8: gemm_w2_full_q8_kernel<8><<<blocks, threads, 0, s>>>(w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N); break;
        default: fprintf(stderr, "Unsupported W2_FULL K=%d\n", K); return -1;
    }
    return check_cuda(cudaGetLastError(), "gemm_w2_full_q8");
}

// =============================================================================
// 9. Native Turing sm_75 INT8 Tensor Core Prefill GEMM (mma.sync.m8n8k16 u8*s8->s32)
//    100% BIT-EXACT integer dot product matching __dp4a!
//    Block: 8 warps (256 threads) = 64 rows x 32 tokens, G_TILE=4 groups (256 cols) per sync.
//    Works for ANY K (e.g. K=9..128) with zero weight SMEM & zero epilogue warp reduction!
// =============================================================================

__device__ __forceinline__ void mma_m8n8k16_u8_s8_s32(
    int32_t& d0, int32_t& d1,
    uint32_t a, uint32_t b,
    int32_t c0, int32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
}

constexpr int TC_G_TILE = 2;

// TURBO V3: BM=64, BN=64, TC_G_TILE=2 (8 warps = 4x2, each warp 16x32 via 2-half register reuse,
// 128-bit int4/uint4 coalesced SMEM loads for X & W, 64KB SMEM carveout -> 3-4 blocks/SM!)
__global__ void __launch_bounds__(256, 2)
gemm_q4_q8_tc_kernel(
    const uint8_t* __restrict__ w4_data,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr => SYM16 (-7.5*s)
    const int8_t* __restrict__ xq8,         // [K, N]
    const float* __restrict__ sx,           // [K, G]
    const int32_t* __restrict__ sumx,       // [K, G]
    const float* __restrict__ bias,         // optional [M]
    const float* __restrict__ residual,     // optional [K, M]
    float* __restrict__ y_out,              // [K, M]
    int M,
    int N,
    int K
) {
    __shared__ int32_t smem_x[TC_G_TILE][64][17];
    __shared__ float smem_sx[TC_G_TILE][64];
    __shared__ float smem_sx_sumx[TC_G_TILE][64];
    __shared__ uint32_t smem_w4[64][17];
    __shared__ float smem_s[64][2];
    __shared__ float smem_z[64][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..7
    const int lane = tid & 31;      // 0..31
    const int group_id = lane >> 2; // 0..7
    const int k4 = lane & 3;        // 0..3

    const int warp_m = wid >> 1;    // 0..3 (each owns 16 rows = 2x8)
    const int warp_n = wid & 1;     // 0..1 (each owns 32 toks = 4x8)

    const int row_tile = blockIdx.x * 64;
    const int tok_tile = blockIdx.y * 64;
    const int rm0 = warp_m * 16 + group_id;
    const int rm1 = rm0 + 8;
    const int row0 = row_tile + rm0;
    const int row1 = row_tile + rm1;
    const int G = N >> 6;
    const int x_row_i4 = G << 2; // G * 4 int4s per token

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w4_data);
    const int4* x_i4 = reinterpret_cast<const int4*>(xq8);

    // 16 rows x 32 toks per warp -> 16 FP32 accumulators per lane (2 rows x 8 cols)
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const int tn_base = warp_n * 32;
    const int b_t0 = tn_base + group_id;
    const int b_t1 = b_t0 + 8;
    const int b_t2 = b_t0 + 16;
    const int b_t3 = b_t0 + 24;

    const int c_t0 = tn_base + k4 * 2;
    const int c_t1 = c_t0 + 1;
    const int c_t2 = c_t0 + 8;
    const int c_t3 = c_t2 + 1;
    const int c_t4 = c_t0 + 16;
    const int c_t5 = c_t4 + 1;
    const int c_t6 = c_t0 + 24;
    const int c_t7 = c_t6 + 1;

    for (int g_base = 0; g_base < G; g_base += TC_G_TILE) {
        const int g_cnt = (g_base + TC_G_TILE <= G) ? TC_G_TILE : (G - g_base);

        // 1. 128-bit int4 coalesced load X_q8 [g_cnt][64][4 int4s] (<= 512 int4s -> 2 loads/thread!)
        const int total_x4 = g_cnt * 64 * 4;
        for (int idx = tid; idx < total_x4; idx += 256) {
            const int w4 = idx & 3;
            const int t = (idx >> 2) & 63;
            const int gg = idx >> 8;
            const int tok = tok_tile + t;
            int4 v = (tok < K)
                ? __ldg(x_i4 + (size_t)tok * x_row_i4 + (size_t)(g_base + gg) * 4 + w4)
                : make_int4(0, 0, 0, 0);
            smem_x[gg][t][w4 * 4 + 0] = v.x;
            smem_x[gg][t][w4 * 4 + 1] = v.y;
            smem_x[gg][t][w4 * 4 + 2] = v.z;
            smem_x[gg][t][w4 * 4 + 3] = v.w;
        }
        if (tid < g_cnt * 64) {
            const int t = tid & 63;
            const int gg = tid >> 6;
            const int tok = tok_tile + t;
            if (tok < K) {
                const float sx_v = __ldg(sx + (size_t)tok * G + (g_base + gg));
                const float sm_v = (float)__ldg(sumx + (size_t)tok * G + (g_base + gg));
                smem_sx[gg][t] = sx_v;
                smem_sx_sumx[gg][t] = sx_v * sm_v;
            } else {
                smem_sx[gg][t] = 0.0f;
                smem_sx_sumx[gg][t] = 0.0f;
            }
        }

        // 2. 128-bit uint4 coalesced load Q4 weights [64 rows x 4 uint4 (64B/row)] in 1 SINGLE WAVE!
        {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            const int gg = c4 >> 1;
            const int grow = row_tile + r;
            uint4 v = (grow < M && gg < g_cnt)
                ? __ldg(w_u4 + (size_t)grow * (size_t)(G * 2) + (size_t)g_base * 2 + c4)
                : make_uint4(0u, 0u, 0u, 0u);
            smem_w4[r][c4 * 4 + 0] = v.x;
            smem_w4[r][c4 * 4 + 1] = v.y;
            smem_w4[r][c4 * 4 + 2] = v.z;
            smem_w4[r][c4 * 4 + 3] = v.w;
        }
        if (tid < 128) {
            const int r = tid >> 1;
            const int gg = tid & 1;
            const int grow = row_tile + r;
            if (grow < M && gg < g_cnt) {
                const size_t sg_idx = (size_t)grow * G + (g_base + gg);
                const float sv = __half2float(__ushort_as_half(__ldg(scales_f16 + sg_idx)));
                const float zv = (zeros_f16 != nullptr) ? __half2float(__ushort_as_half(__ldg(zeros_f16 + sg_idx))) : (-7.5f * sv);
                smem_s[r][gg] = sv;
                smem_z[r][gg] = zv;
            } else {
                smem_s[r][gg] = 0.0f;
                smem_z[r][gg] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < TC_G_TILE; ++gg) {
            if (gg >= g_cnt) break;

            const uint32_t lo0 = smem_w4[rm0][gg * 8 + k4];
            const uint32_t hi0 = smem_w4[rm0][gg * 8 + 4 + k4];
            const uint32_t lo1 = smem_w4[rm1][gg * 8 + k4];
            const uint32_t hi1 = smem_w4[rm1][gg * 8 + 4 + k4];
            const float s0 = smem_s[rm0][gg], z0 = smem_z[rm0][gg];
            const float s1 = smem_s[rm1][gg], z1 = smem_z[rm1][gg];

            // Pre-unpack 4 steps -> feed BOTH halves (4 token tiles = 8 mmas per step!)
            int32_t d00_0 = 0, d00_1 = 0, d01_0 = 0, d01_1 = 0;
            int32_t d02_0 = 0, d02_1 = 0, d03_0 = 0, d03_1 = 0;
            int32_t d10_0 = 0, d10_1 = 0, d11_0 = 0, d11_1 = 0;
            int32_t d12_0 = 0, d12_1 = 0, d13_0 = 0, d13_1 = 0;

            #define DO_Q4_STEP(A0, A1, WOFF) do { \
                const uint32_t b0 = (uint32_t)smem_x[gg][b_t0][(WOFF) + k4]; \
                const uint32_t b1 = (uint32_t)smem_x[gg][b_t1][(WOFF) + k4]; \
                const uint32_t b2 = (uint32_t)smem_x[gg][b_t2][(WOFF) + k4]; \
                const uint32_t b3 = (uint32_t)smem_x[gg][b_t3][(WOFF) + k4]; \
                mma_m8n8k16_u8_s8_s32(d00_0, d00_1, (A0), b0, d00_0, d00_1); \
                mma_m8n8k16_u8_s8_s32(d01_0, d01_1, (A0), b1, d01_0, d01_1); \
                mma_m8n8k16_u8_s8_s32(d02_0, d02_1, (A0), b2, d02_0, d02_1); \
                mma_m8n8k16_u8_s8_s32(d03_0, d03_1, (A0), b3, d03_0, d03_1); \
                mma_m8n8k16_u8_s8_s32(d10_0, d10_1, (A1), b0, d10_0, d10_1); \
                mma_m8n8k16_u8_s8_s32(d11_0, d11_1, (A1), b1, d11_0, d11_1); \
                mma_m8n8k16_u8_s8_s32(d12_0, d12_1, (A1), b2, d12_0, d12_1); \
                mma_m8n8k16_u8_s8_s32(d13_0, d13_1, (A1), b3, d13_0, d13_1); \
            } while (0)

            DO_Q4_STEP(lo0 & 0x0F0F0F0Fu, lo1 & 0x0F0F0F0Fu, 0);
            DO_Q4_STEP(hi0 & 0x0F0F0F0Fu, hi1 & 0x0F0F0F0Fu, 4);
            DO_Q4_STEP((lo0 >> 4) & 0x0F0F0F0Fu, (lo1 >> 4) & 0x0F0F0F0Fu, 8);
            DO_Q4_STEP((hi0 >> 4) & 0x0F0F0F0Fu, (hi1 >> 4) & 0x0F0F0F0Fu, 12);
            #undef DO_Q4_STEP

            {
                const float sx0 = smem_sx[gg][c_t0], sm0 = smem_sx_sumx[gg][c_t0];
                const float sx1 = smem_sx[gg][c_t1], sm1 = smem_sx_sumx[gg][c_t1];
                const float sx2 = smem_sx[gg][c_t2], sm2 = smem_sx_sumx[gg][c_t2];
                const float sx3 = smem_sx[gg][c_t3], sm3 = smem_sx_sumx[gg][c_t3];
                a0_0 = fmaf(s0 * sx0, (float)d00_0, fmaf(z0, sm0, a0_0));
                a0_1 = fmaf(s0 * sx1, (float)d00_1, fmaf(z0, sm1, a0_1));
                a0_2 = fmaf(s0 * sx2, (float)d01_0, fmaf(z0, sm2, a0_2));
                a0_3 = fmaf(s0 * sx3, (float)d01_1, fmaf(z0, sm3, a0_3));
                a1_0 = fmaf(s1 * sx0, (float)d10_0, fmaf(z1, sm0, a1_0));
                a1_1 = fmaf(s1 * sx1, (float)d10_1, fmaf(z1, sm1, a1_1));
                a1_2 = fmaf(s1 * sx2, (float)d11_0, fmaf(z1, sm2, a1_2));
                a1_3 = fmaf(s1 * sx3, (float)d11_1, fmaf(z1, sm3, a1_3));
            }
            {
                const float sx4 = smem_sx[gg][c_t4], sm4 = smem_sx_sumx[gg][c_t4];
                const float sx5 = smem_sx[gg][c_t5], sm5 = smem_sx_sumx[gg][c_t5];
                const float sx6 = smem_sx[gg][c_t6], sm6 = smem_sx_sumx[gg][c_t6];
                const float sx7 = smem_sx[gg][c_t7], sm7 = smem_sx_sumx[gg][c_t7];
                a0_4 = fmaf(s0 * sx4, (float)d02_0, fmaf(z0, sm4, a0_4));
                a0_5 = fmaf(s0 * sx5, (float)d02_1, fmaf(z0, sm5, a0_5));
                a0_6 = fmaf(s0 * sx6, (float)d03_0, fmaf(z0, sm6, a0_6));
                a0_7 = fmaf(s0 * sx7, (float)d03_1, fmaf(z0, sm7, a0_7));
                a1_4 = fmaf(s1 * sx4, (float)d12_0, fmaf(z1, sm4, a1_4));
                a1_5 = fmaf(s1 * sx5, (float)d12_1, fmaf(z1, sm5, a1_5));
                a1_6 = fmaf(s1 * sx6, (float)d13_0, fmaf(z1, sm6, a1_6));
                a1_7 = fmaf(s1 * sx7, (float)d13_1, fmaf(z1, sm7, a1_7));
            }
        }
        __syncthreads();
    }

    const int gt[8] = {
        tok_tile + c_t0, tok_tile + c_t1, tok_tile + c_t2, tok_tile + c_t3,
        tok_tile + c_t4, tok_tile + c_t5, tok_tile + c_t6, tok_tile + c_t7
    };
    if (row0 < M) {
        const float b0 = (bias != nullptr) ? __ldg(bias + row0) : 0.0f;
        const float v0[8] = { a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (gt[j] < K) { size_t o = (size_t)gt[j] * M + row0; float v = v0[j] + b0; if (residual) v += residual[o]; y_out[o] = v; }
        }
    }
    if (row1 < M) {
        const float b1 = (bias != nullptr) ? __ldg(bias + row1) : 0.0f;
        const float v1[8] = { a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7 };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (gt[j] < K) { size_t o = (size_t)gt[j] * M + row1; float v = v1[j] + b1; if (residual) v += residual[o]; y_out[o] = v; }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_w2_full_q8_tc_kernel(
    const uint8_t* __restrict__ w2_msb,
    const uint8_t* __restrict__ w2_lsb,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16, // nullptr => SYM16 (-7.5*s)
    const int8_t* __restrict__ xq8,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumx,
    const float* __restrict__ residual,     // optional [K, M]
    float* __restrict__ y_out,              // [K, M]
    int M,
    int N,
    int K
) {
    __shared__ int32_t smem_x[TC_G_TILE][64][17];
    __shared__ float smem_sx[TC_G_TILE][64];
    __shared__ float smem_sx_sumx[TC_G_TILE][64];
    __shared__ uint32_t smem_wm[64][9];
    __shared__ uint32_t smem_wl[64][9];
    __shared__ float smem_s[64][2];
    __shared__ float smem_z[64][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int k4 = lane & 3;

    const int warp_m = wid >> 1;    // 0..3 (16 rows/warp -> 64 rows/block)
    const int warp_n = wid & 1;     // 0..1 (32 toks/warp -> 64 toks/block)

    const int row_tile = blockIdx.x * 64;
    const int tok_tile = blockIdx.y * 64;
    const int rm0 = warp_m * 16 + group_id;
    const int rm1 = rm0 + 8;
    const int row0 = row_tile + rm0;
    const int row1 = row_tile + rm1;
    const int G = N >> 6;
    const int x_row_i4 = G << 2;

    const uint4* wm_u4 = reinterpret_cast<const uint4*>(w2_msb);
    const uint4* wl_u4 = reinterpret_cast<const uint4*>(w2_lsb);
    const int4* x_i4 = reinterpret_cast<const int4*>(xq8);

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const int tn_base = warp_n * 32;
    const int b_t0 = tn_base + group_id;
    const int b_t1 = b_t0 + 8;
    const int b_t2 = b_t0 + 16;
    const int b_t3 = b_t0 + 24;

    const int c_t0 = tn_base + k4 * 2;
    const int c_t1 = c_t0 + 1;
    const int c_t2 = c_t0 + 8;
    const int c_t3 = c_t2 + 1;
    const int c_t4 = c_t0 + 16;
    const int c_t5 = c_t4 + 1;
    const int c_t6 = c_t0 + 24;
    const int c_t7 = c_t6 + 1;

    for (int g_base = 0; g_base < G; g_base += TC_G_TILE) {
        const int g_cnt = (g_base + TC_G_TILE <= G) ? TC_G_TILE : (G - g_base);

        // 1. 128-bit int4 coalesced load X_q8 [g_cnt][64][4 int4s] -> 2 loads/thread!
        const int total_x4 = g_cnt * 64 * 4;
        for (int idx = tid; idx < total_x4; idx += 256) {
            const int w4 = idx & 3;
            const int t = (idx >> 2) & 63;
            const int gg = idx >> 8;
            const int tok = tok_tile + t;
            int4 v = (tok < K)
                ? __ldg(x_i4 + (size_t)tok * x_row_i4 + (size_t)(g_base + gg) * 4 + w4)
                : make_int4(0, 0, 0, 0);
            smem_x[gg][t][w4 * 4 + 0] = v.x;
            smem_x[gg][t][w4 * 4 + 1] = v.y;
            smem_x[gg][t][w4 * 4 + 2] = v.z;
            smem_x[gg][t][w4 * 4 + 3] = v.w;
        }
        if (tid < g_cnt * 64) {
            const int t = tid & 63;
            const int gg = tid >> 6;
            const int tok = tok_tile + t;
            if (tok < K) {
                const float sx_v = __ldg(sx + (size_t)tok * G + (g_base + gg));
                const float sm_v = (float)__ldg(sumx + (size_t)tok * G + (g_base + gg));
                smem_sx[gg][t] = sx_v;
                smem_sx_sumx[gg][t] = sx_v * sm_v;
            } else {
                smem_sx[gg][t] = 0.0f;
                smem_sx_sumx[gg][t] = 0.0f;
            }
        }

        // 2. 128-bit uint4 coalesced load BOTH W_MSB (tid 0..127) and W_LSB (tid 128..255) in 1 SINGLE WAVE!
        {
            const int u = tid & 127;
            const int r = u >> 1;
            const int gg = u & 1;
            const int grow = row_tile + r;
            const bool valid = (grow < M && gg < g_cnt);
            if (tid < 128) {
                uint4 v = valid ? __ldg(wm_u4 + (size_t)grow * (size_t)G + (g_base + gg)) : make_uint4(0u, 0u, 0u, 0u);
                smem_wm[r][gg * 4 + 0] = v.x;
                smem_wm[r][gg * 4 + 1] = v.y;
                smem_wm[r][gg * 4 + 2] = v.z;
                smem_wm[r][gg * 4 + 3] = v.w;
                if (valid) {
                    const size_t sg_idx = (size_t)grow * G + (g_base + gg);
                    const float sv = __half2float(__ushort_as_half(__ldg(scales_f16 + sg_idx)));
                    const float zv = (zeros_f16 != nullptr) ? __half2float(__ushort_as_half(__ldg(zeros_f16 + sg_idx))) : (-7.5f * sv);
                    smem_s[r][gg] = sv;
                    smem_z[r][gg] = zv;
                } else {
                    smem_s[r][gg] = 0.0f;
                    smem_z[r][gg] = 0.0f;
                }
            } else {
                uint4 v = valid ? __ldg(wl_u4 + (size_t)grow * (size_t)G + (g_base + gg)) : make_uint4(0u, 0u, 0u, 0u);
                smem_wl[r][gg * 4 + 0] = v.x;
                smem_wl[r][gg * 4 + 1] = v.y;
                smem_wl[r][gg * 4 + 2] = v.z;
                smem_wl[r][gg * 4 + 3] = v.w;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < TC_G_TILE; ++gg) {
            if (gg >= g_cnt) break;

            const uint32_t wm0 = smem_wm[rm0][gg * 4 + k4];
            const uint32_t wl0 = smem_wl[rm0][gg * 4 + k4];
            const uint32_t wm1 = smem_wm[rm1][gg * 4 + k4];
            const uint32_t wl1 = smem_wl[rm1][gg * 4 + k4];
            const float s0 = smem_s[rm0][gg], z0 = smem_z[rm0][gg];
            const float s1 = smem_s[rm1][gg], z1 = smem_z[rm1][gg];

            int32_t d00_0 = 0, d00_1 = 0, d01_0 = 0, d01_1 = 0;
            int32_t d02_0 = 0, d02_1 = 0, d03_0 = 0, d03_1 = 0;
            int32_t d10_0 = 0, d10_1 = 0, d11_0 = 0, d11_1 = 0;
            int32_t d12_0 = 0, d12_1 = 0, d13_0 = 0, d13_1 = 0;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int sh = p << 1;
                const uint32_t a0 = (((wm0 >> sh) & 0x03030303u) << 2) | ((wl0 >> sh) & 0x03030303u);
                const uint32_t a1 = (((wm1 >> sh) & 0x03030303u) << 2) | ((wl1 >> sh) & 0x03030303u);
                const uint32_t b0 = (uint32_t)smem_x[gg][b_t0][p * 4 + k4];
                const uint32_t b1 = (uint32_t)smem_x[gg][b_t1][p * 4 + k4];
                const uint32_t b2 = (uint32_t)smem_x[gg][b_t2][p * 4 + k4];
                const uint32_t b3 = (uint32_t)smem_x[gg][b_t3][p * 4 + k4];
                mma_m8n8k16_u8_s8_s32(d00_0, d00_1, a0, b0, d00_0, d00_1);
                mma_m8n8k16_u8_s8_s32(d01_0, d01_1, a0, b1, d01_0, d01_1);
                mma_m8n8k16_u8_s8_s32(d02_0, d02_1, a0, b2, d02_0, d02_1);
                mma_m8n8k16_u8_s8_s32(d03_0, d03_1, a0, b3, d03_0, d03_1);
                mma_m8n8k16_u8_s8_s32(d10_0, d10_1, a1, b0, d10_0, d10_1);
                mma_m8n8k16_u8_s8_s32(d11_0, d11_1, a1, b1, d11_0, d11_1);
                mma_m8n8k16_u8_s8_s32(d12_0, d12_1, a1, b2, d12_0, d12_1);
                mma_m8n8k16_u8_s8_s32(d13_0, d13_1, a1, b3, d13_0, d13_1);
            }

            {
                const float sx0 = smem_sx[gg][c_t0], sm0 = smem_sx_sumx[gg][c_t0];
                const float sx1 = smem_sx[gg][c_t1], sm1 = smem_sx_sumx[gg][c_t1];
                const float sx2 = smem_sx[gg][c_t2], sm2 = smem_sx_sumx[gg][c_t2];
                const float sx3 = smem_sx[gg][c_t3], sm3 = smem_sx_sumx[gg][c_t3];
                a0_0 = fmaf(s0 * sx0, (float)d00_0, fmaf(z0, sm0, a0_0));
                a0_1 = fmaf(s0 * sx1, (float)d00_1, fmaf(z0, sm1, a0_1));
                a0_2 = fmaf(s0 * sx2, (float)d01_0, fmaf(z0, sm2, a0_2));
                a0_3 = fmaf(s0 * sx3, (float)d01_1, fmaf(z0, sm3, a0_3));
                a1_0 = fmaf(s1 * sx0, (float)d10_0, fmaf(z1, sm0, a1_0));
                a1_1 = fmaf(s1 * sx1, (float)d10_1, fmaf(z1, sm1, a1_1));
                a1_2 = fmaf(s1 * sx2, (float)d11_0, fmaf(z1, sm2, a1_2));
                a1_3 = fmaf(s1 * sx3, (float)d11_1, fmaf(z1, sm3, a1_3));
            }
            {
                const float sx4 = smem_sx[gg][c_t4], sm4 = smem_sx_sumx[gg][c_t4];
                const float sx5 = smem_sx[gg][c_t5], sm5 = smem_sx_sumx[gg][c_t5];
                const float sx6 = smem_sx[gg][c_t6], sm6 = smem_sx_sumx[gg][c_t6];
                const float sx7 = smem_sx[gg][c_t7], sm7 = smem_sx_sumx[gg][c_t7];
                a0_4 = fmaf(s0 * sx4, (float)d02_0, fmaf(z0, sm4, a0_4));
                a0_5 = fmaf(s0 * sx5, (float)d02_1, fmaf(z0, sm5, a0_5));
                a0_6 = fmaf(s0 * sx6, (float)d03_0, fmaf(z0, sm6, a0_6));
                a0_7 = fmaf(s0 * sx7, (float)d03_1, fmaf(z0, sm7, a0_7));
                a1_4 = fmaf(s1 * sx4, (float)d12_0, fmaf(z1, sm4, a1_4));
                a1_5 = fmaf(s1 * sx5, (float)d12_1, fmaf(z1, sm5, a1_5));
                a1_6 = fmaf(s1 * sx6, (float)d13_0, fmaf(z1, sm6, a1_6));
                a1_7 = fmaf(s1 * sx7, (float)d13_1, fmaf(z1, sm7, a1_7));
            }
        }
        __syncthreads();
    }

    const int gt[8] = {
        tok_tile + c_t0, tok_tile + c_t1, tok_tile + c_t2, tok_tile + c_t3,
        tok_tile + c_t4, tok_tile + c_t5, tok_tile + c_t6, tok_tile + c_t7
    };
    if (row0 < M) {
        const float v0[8] = { a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (gt[j] < K) { size_t o = (size_t)gt[j] * M + row0; float v = v0[j]; if (residual) v += residual[o]; y_out[o] = v; }
        }
    }
    if (row1 < M) {
        const float v1[8] = { a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7 };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (gt[j] < K) { size_t o = (size_t)gt[j] * M + row1; float v = v1[j]; if (residual) v += residual[o]; y_out[o] = v; }
        }
    }
}

static void init_tc_smem_carveout() {
    static bool done = false;
    if (!done) {
        done = true;
        cudaFuncSetAttribute(gemm_q4_q8_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(gemm_w2_full_q8_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

EXPORT int gpu_gemm_q4_q8_tc(
    const uint8_t* w4_data, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int8_t* xq8, const float* sx, const int32_t* sumx,
    const float* bias, const float* residual, float* y_out,
    int M, int N, int K, void* stream_ptr
) {
    init_tc_smem_carveout();
    dim3 grid((M + 63) / 64, (K + 63) / 64);
    gemm_q4_q8_tc_kernel<<<grid, 256, 0, (cudaStream_t)stream_ptr>>>(
        w4_data, scales_f16, zeros_f16, xq8, sx, sumx, bias, residual, y_out, M, N, K
    );
    return check_cuda(cudaGetLastError(), "gemm_q4_q8_tc");
}

EXPORT int gpu_gemm_w2_full_q8_tc(
    const uint8_t* w2_msb, const uint8_t* w2_lsb, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const int8_t* xq8, const float* sx, const int32_t* sumx,
    const float* residual, float* y_out,
    int M, int N, int K, void* stream_ptr
) {
    init_tc_smem_carveout();
    dim3 grid((M + 63) / 64, (K + 63) / 64);
    gemm_w2_full_q8_tc_kernel<<<grid, 256, 0, (cudaStream_t)stream_ptr>>>(
        w2_msb, w2_lsb, scales_f16, zeros_f16, xq8, sx, sumx, residual, y_out, M, N, K
    );
    return check_cuda(cudaGetLastError(), "gemm_w2_full_q8_tc");
}

// =============================================================================
// 10. Vectorized STG.128 Dequant -> FP16 + Lazy cuBLAS FP16->FP32 Tensor Core Prefill (for K > 128)
//     Short prompts (K <= 128) use zero-cuBLAS Turbo V3 INT8 mma.m8n8k16 (0 MiB cuBLAS VRAM!)
//     Long prompts (K > 128) use vectorized STG.128 dequant + cuBLAS HMMA (30+ TFLOP/s!)
// =============================================================================

static cublasHandle_t g_cublas = nullptr;

static inline int check_cublas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[cuBLAS ERROR] %s: status=%d\n", msg, (int)st);
        return (int)st;
    }
    return 0;
}

EXPORT int gpu_cublas_init() {
    if (g_cublas == nullptr) {
        if (check_cublas(cublasCreate(&g_cublas), "cublasCreate")) return -1;
        if (check_cublas(cublasSetMathMode(g_cublas, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode")) return -1;
    }
    return 0;
}

EXPORT int gpu_cublas_destroy() {
    if (g_cublas != nullptr) {
        cublasDestroy(g_cublas);
        g_cublas = nullptr;
    }
    return 0;
}

__global__ void f32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int total_elems) {
    const int vec_n = total_elems >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 v = reinterpret_cast<const float4*>(src)[idx];
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        half2* d2 = reinterpret_cast<half2*>(dst) + (size_t)idx * 2;
        d2[0] = h0;
        d2[1] = h1;
    } else if (idx == vec_n) {
        for (int i = vec_n << 2; i < total_elems; ++i) {
            dst[i] = __float2half(src[i]);
        }
    }
}

EXPORT int gpu_f32_to_fp16(const float* src, void* dst_fp16, int total_elems, void* stream_ptr) {
    const int vec_n = (total_elems >> 2) + 1;
    const int threads = 256;
    const int blocks = (vec_n + threads - 1) / threads;
    f32_to_fp16_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(src, (half*)dst_fp16, total_elems);
    return check_cuda(cudaGetLastError(), "f32_to_fp16");
}

__global__ void fwht64_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int total_groups) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const float* xg = src + (size_t)g * 64;
    float v0 = xg[lane];
    float v1 = xg[lane + 32];
    warp_fwht64(v0, v1);
    half* og = dst + (size_t)g * 64;
    og[lane] = __float2half(v0);
    og[lane + 32] = __float2half(v1);
}

EXPORT int gpu_fwht64_to_fp16(const float* src, void* dst_fp16, int N, int K, void* stream_ptr) {
    const int total_groups = K * (N >> 6);
    const int warps_per_block = 4;
    const int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    fwht64_to_fp16_kernel<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream_ptr>>>(src, (half*)dst_fp16, total_groups);
    return check_cuda(cudaGetLastError(), "fwht64_to_fp16");
}

__global__ void swiglu_fwht64_to_fp16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    half* __restrict__ dst,
    int total_groups
) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t)g * 64;
    const float g0 = gate[base + lane];
    const float g1 = gate[base + lane + 32];
    float v0 = (g0 / (1.0f + __expf(-g0))) * up[base + lane];
    float v1 = (g1 / (1.0f + __expf(-g1))) * up[base + lane + 32];
    warp_fwht64(v0, v1);
    half* og = dst + base;
    og[lane] = __float2half(v0);
    og[lane + 32] = __float2half(v1);
}

EXPORT int gpu_swiglu_fwht64_to_fp16(const float* gate, const float* up, void* dst_fp16, int N, int K, void* stream_ptr) {
    const int total_groups = K * (N >> 6);
    const int warps_per_block = 4;
    const int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    swiglu_fwht64_to_fp16_kernel<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream_ptr>>>(gate, up, (half*)dst_fp16, total_groups);
    return check_cuda(cudaGetLastError(), "swiglu_fwht64_to_fp16");
}

// 128-bit STG.128 Vectorized Q4 -> FP16 Dequantizer: 8 threads = 1 group of 64 weights (128B full cache line!)
__global__ void dequant_q4_to_fp16_kernel(
    const uint8_t* __restrict__ w4_data,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16,
    half* __restrict__ w_fp16,
    int row_start,
    int m_tile,
    int G
) {
    const int grp = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int total_groups = m_tile * G;
    if (grp >= total_groups) return;
    const int t8 = threadIdx.x & 7; // 0..7 -> 8 consecutive uint4s = 128B cache line!
    const int is_hi = t8 >> 2;      // 0: low nibbles [0..31], 1: high nibbles [32..63]
    const int q = t8 & 3;           // 0..3: 8 bytes (uint2)
    const size_t src_grp = (size_t)row_start * G + (size_t)grp;
    const float s = __half2float(__ushort_as_half(__ldg(scales_f16 + src_grp)));
    const float z = (zeros_f16 != nullptr) ? __half2float(__ushort_as_half(__ldg(zeros_f16 + src_grp))) : (-7.5f * s);
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(w4_data) + src_grp * 4 + q);
    const uint32_t vx = is_hi ? (v.x >> 4) : v.x;
    const uint32_t vy = is_hi ? (v.y >> 4) : v.y;
    half2 h0 = __floats2half2_rn(fmaf(s, (float)(vx & 0xFu), z),         fmaf(s, (float)((vx >> 8) & 0xFu), z));
    half2 h1 = __floats2half2_rn(fmaf(s, (float)((vx >> 16) & 0xFu), z), fmaf(s, (float)((vx >> 24) & 0xFu), z));
    half2 h2 = __floats2half2_rn(fmaf(s, (float)(vy & 0xFu), z),         fmaf(s, (float)((vy >> 8) & 0xFu), z));
    half2 h3 = __floats2half2_rn(fmaf(s, (float)((vy >> 16) & 0xFu), z), fmaf(s, (float)((vy >> 24) & 0xFu), z));
    uint4 out_u4;
    out_u4.x = *reinterpret_cast<uint32_t*>(&h0);
    out_u4.y = *reinterpret_cast<uint32_t*>(&h1);
    out_u4.z = *reinterpret_cast<uint32_t*>(&h2);
    out_u4.w = *reinterpret_cast<uint32_t*>(&h3);
    reinterpret_cast<uint4*>(w_fp16)[(size_t)grp * 8 + t8] = out_u4;
}

// 128-bit STG.128 Vectorized W2_FULL -> FP16 Dequantizer: 8 threads = 1 group of 64 weights (128B full cache line!)
__global__ void dequant_w2_full_to_fp16_kernel(
    const uint8_t* __restrict__ w2_msb,
    const uint8_t* __restrict__ w2_lsb,
    const uint16_t* __restrict__ scales_f16,
    const uint16_t* __restrict__ zeros_f16,
    half* __restrict__ w_fp16,
    int row_start,
    int m_tile,
    int G
) {
    const int grp = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int total_groups = m_tile * G;
    if (grp >= total_groups) return;
    const int t8 = threadIdx.x & 7; // 0..7 -> 8 consecutive uint4s = 128B cache line!
    const int p = t8 >> 1;          // 0..3 (which 16-elem 2-bit plane)
    const int half_sl = t8 & 1;     // 0: bytes 0..7, 1: bytes 8..15
    const int sh = p << 1;
    const size_t src_grp = (size_t)row_start * G + (size_t)grp;
    const float s = __half2float(__ushort_as_half(__ldg(scales_f16 + src_grp)));
    const float z = (zeros_f16 != nullptr) ? __half2float(__ushort_as_half(__ldg(zeros_f16 + src_grp))) : (-7.5f * s);
    const uint2 bm = __ldg(reinterpret_cast<const uint2*>(w2_msb) + src_grp * 2 + half_sl);
    const uint2 bl = __ldg(reinterpret_cast<const uint2*>(w2_lsb) + src_grp * 2 + half_sl);
    const uint32_t qx = (((bm.x >> sh) & 0x03030303u) << 2) | ((bl.x >> sh) & 0x03030303u);
    const uint32_t qy = (((bm.y >> sh) & 0x03030303u) << 2) | ((bl.y >> sh) & 0x03030303u);
    half2 h0 = __floats2half2_rn(fmaf(s, (float)(qx & 0xFFu), z),         fmaf(s, (float)((qx >> 8) & 0xFFu), z));
    half2 h1 = __floats2half2_rn(fmaf(s, (float)((qx >> 16) & 0xFFu), z), fmaf(s, (float)((qx >> 24) & 0xFFu), z));
    half2 h2 = __floats2half2_rn(fmaf(s, (float)(qy & 0xFFu), z),         fmaf(s, (float)((qy >> 8) & 0xFFu), z));
    half2 h3 = __floats2half2_rn(fmaf(s, (float)((qy >> 16) & 0xFFu), z), fmaf(s, (float)((qy >> 24) & 0xFFu), z));
    uint4 out_u4;
    out_u4.x = *reinterpret_cast<uint32_t*>(&h0);
    out_u4.y = *reinterpret_cast<uint32_t*>(&h1);
    out_u4.z = *reinterpret_cast<uint32_t*>(&h2);
    out_u4.w = *reinterpret_cast<uint32_t*>(&h3);
    reinterpret_cast<uint4*>(w_fp16)[(size_t)grp * 8 + t8] = out_u4;
}

__global__ void add_bias_residual_f32_kernel(
    float* y_out,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int M,
    int K
) {
    const size_t total = (size_t)K * M;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = y_out[idx];
    if (bias != nullptr) v += __ldg(bias + (idx % (size_t)M));
    if (residual != nullptr) v += residual[idx];
    y_out[idx] = v;
}

EXPORT int gpu_gemm_q4_fp16_cublas(
    const uint8_t* w4_data, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const void* x_fp16, const float* bias, const float* residual, float* y_out,
    void* w_fp16_scratch, size_t w_fp16_max_elems,
    int M, int N, int K, void* stream_ptr
) {
    if (g_cublas == nullptr && gpu_cublas_init() != 0) return -1;
    cudaStream_t s = (cudaStream_t)stream_ptr;
    if (check_cublas(cublasSetStream(g_cublas, s), "cublasSetStream")) return -1;

    const int G = N >> 6;
    int m_chunk = (int)(w_fp16_max_elems / (size_t)N);
    if (m_chunk > M) m_chunk = M;
    if (m_chunk < M && m_chunk >= 64) m_chunk &= ~63;
    if (m_chunk < 1) m_chunk = 1;

    const bool accum_inplace = (residual != nullptr && residual == y_out);
    const float alpha = 1.0f;
    const float beta = accum_inplace ? 1.0f : 0.0f;

    for (int row = 0; row < M; row += m_chunk) {
        const int m_tile = (row + m_chunk <= M) ? m_chunk : (M - row);
        const int total_groups = m_tile * G;
        const int blocks = (total_groups + 31) / 32; // 32 groups per 256-thread block!
        dequant_q4_to_fp16_kernel<<<blocks, 256, 0, s>>>(
            w4_data, scales_f16, zeros_f16, (half*)w_fp16_scratch, row, m_tile, G
        );
        if (check_cuda(cudaGetLastError(), "dequant_q4_to_fp16")) return -1;

        cublasStatus_t st = cublasGemmEx(
            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            m_tile, K, N,
            &alpha,
            w_fp16_scratch, CUDA_R_16F, N,
            x_fp16, CUDA_R_16F, N,
            &beta,
            y_out + row, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (check_cublas(st, "cublasGemmEx(q4)")) return -1;
    }

    const float* extra_res = accum_inplace ? nullptr : residual;
    if (bias != nullptr || extra_res != nullptr) {
        const size_t total = (size_t)K * M;
        const int blocks = (int)((total + 255) / 256);
        add_bias_residual_f32_kernel<<<blocks, 256, 0, s>>>(y_out, bias, extra_res, M, K);
        if (check_cuda(cudaGetLastError(), "add_bias_residual_f32")) return -1;
    }
    return 0;
}

EXPORT int gpu_gemm_w2_full_fp16_cublas(
    const uint8_t* w2_msb, const uint8_t* w2_lsb, const uint16_t* scales_f16, const uint16_t* zeros_f16,
    const void* x_fp16, const float* residual, float* y_out,
    void* w_fp16_scratch, size_t w_fp16_max_elems,
    int M, int N, int K, void* stream_ptr
) {
    if (g_cublas == nullptr && gpu_cublas_init() != 0) return -1;
    cudaStream_t s = (cudaStream_t)stream_ptr;
    if (check_cublas(cublasSetStream(g_cublas, s), "cublasSetStream")) return -1;

    const int G = N >> 6;
    int m_chunk = (int)(w_fp16_max_elems / (size_t)N);
    if (m_chunk > M) m_chunk = M;
    if (m_chunk < M && m_chunk >= 64) m_chunk &= ~63;
    if (m_chunk < 1) m_chunk = 1;

    const bool accum_inplace = (residual != nullptr && residual == y_out);
    const float alpha = 1.0f;
    const float beta = accum_inplace ? 1.0f : 0.0f;

    for (int row = 0; row < M; row += m_chunk) {
        const int m_tile = (row + m_chunk <= M) ? m_chunk : (M - row);
        const int total_groups = m_tile * G;
        const int blocks = (total_groups + 31) / 32; // 32 groups per 256-thread block!
        dequant_w2_full_to_fp16_kernel<<<blocks, 256, 0, s>>>(
            w2_msb, w2_lsb, scales_f16, zeros_f16, (half*)w_fp16_scratch, row, m_tile, G
        );
        if (check_cuda(cudaGetLastError(), "dequant_w2_full_to_fp16")) return -1;

        cublasStatus_t st = cublasGemmEx(
            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            m_tile, K, N,
            &alpha,
            w_fp16_scratch, CUDA_R_16F, N,
            x_fp16, CUDA_R_16F, N,
            &beta,
            y_out + row, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (check_cublas(st, "cublasGemmEx(w2_full)")) return -1;
    }

    if (residual != nullptr && !accum_inplace) {
        const size_t total = (size_t)K * M;
        const int blocks = (int)((total + 255) / 256);
        add_bias_residual_f32_kernel<<<blocks, 256, 0, s>>>(y_out, nullptr, residual, M, K);
        if (check_cuda(cudaGetLastError(), "add_bias_residual_f32")) return -1;
    }
    return 0;
}
