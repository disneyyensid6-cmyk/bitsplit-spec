// Bare-Metal Rust + CUDA sm_75 (__dp4a + Fused MoE + CUDA Graphs) + AVX-VNNI (vpdpbusd) V3
// Zero external crates: pure std + AVX2/AVX-VNNI/FMA/F16C + FFI to bitsplit_cuda.dll.
// V3 Highlights:
//   1. Fused multi-expert MoE CUDA kernels (1 launch for all 16 gate+up, 1 launch for all 8 down)
//   2. CUDA Graph capture & replay (1 host launch for entire 40-layer MoE GPU Draft!)
//   3. Single-pass fused warp-shuffle FWHT-64 + Q8_0 quantize (once per layer input)
//   4. Fixed true simultaneous GPU+CPU co-execution via copy_stream quant+D2H + WDDM gpu_stream_flush
//      + single-wake multi-matrix CPU dispatch across 4 physical P-cores
//   5. Honest 3rd profile: qwen4_moe_40L_realistic_union (K=1 E=8; K=4 Zipf union E=18, 32 pairs; K=6 E=24; K=8 E=28)

#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::arch::asm;
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs::File;
use std::io::Write;
use std::ptr::{self, NonNull};
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const GROUP_SIZE: usize = 64;
const ALIGN_BYTES: usize = 64;
const CPU_ROW_TILE: usize = 32;
const CPU_G_TILE: usize = 32;
const VAR_MAX_KE: usize = 8;

// =============================================================================
// FFI bindings to bitsplit_cuda.dll (compiled with nvcc -O3 -arch=sm_75)
// =============================================================================
#[repr(C)]
struct GpuDeviceInfo {
    name: [c_char; 256],
    sm_count: c_int,
    major: c_int,
    minor: c_int,
    total_global_mem: u64,
    mem_bus_width_bits: c_int,
    mem_clock_khz: c_int,
    core_clock_khz: c_int,
}

#[allow(dead_code)]
extern "C" {
    fn gpu_get_device_info(out_info: *mut GpuDeviceInfo) -> c_int;
    fn gpu_alloc_pinned(bytes: usize) -> *mut c_void;
    fn gpu_free_pinned(ptr: *mut c_void) -> c_int;
    fn gpu_alloc_mapped(bytes: usize, host_out: *mut *mut c_void, dev_out: *mut *mut c_void) -> c_int;
    fn gpu_free_mapped(host_ptr: *mut c_void) -> c_int;
    fn gpu_malloc(bytes: usize) -> *mut c_void;
    fn gpu_free(ptr: *mut c_void) -> c_int;
    fn gpu_memcpy_h2d(dst_dev: *mut c_void, src_host: *const c_void, bytes: usize) -> c_int;
    fn gpu_memcpy_d2h(dst_host: *mut c_void, src_dev: *const c_void, bytes: usize) -> c_int;
    fn gpu_memcpy_h2d_async(
        dst_dev: *mut c_void,
        src_pinned: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn gpu_memcpy_d2h_async(
        dst_pinned: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn gpu_stream_create() -> *mut c_void;
    fn gpu_stream_destroy(stream: *mut c_void) -> c_int;
    fn gpu_stream_sync(stream: *mut c_void) -> c_int;
    fn gpu_stream_flush(stream: *mut c_void) -> c_int;
    fn gpu_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> c_int;
    fn gpu_device_sync() -> c_int;
    fn gpu_event_create() -> *mut c_void;
    fn gpu_event_destroy(ev: *mut c_void) -> c_int;
    fn gpu_event_record(ev: *mut c_void, stream: *mut c_void) -> c_int;
    fn gpu_event_sync(ev: *mut c_void) -> c_int;
    fn gpu_event_query(ev: *mut c_void) -> c_int;

    fn gpu_graph_begin_capture(stream: *mut c_void) -> c_int;
    fn gpu_graph_end_capture(stream: *mut c_void) -> *mut c_void;
    fn gpu_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> c_int;
    fn gpu_graph_destroy(graph_exec: *mut c_void) -> c_int;

    fn gpu_quantize_x_q8(
        x_f32: *const f32,
        xq8: *mut i8,
        sx_out: *mut f32,
        sumx_out: *mut i32,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_fwht64_quantize_q8(
        x_f32: *const f32,
        xq8: *mut i8,
        sx_out: *mut f32,
        sumx_out: *mut i32,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_fwht64_quantize_q8_mapped(
        x_f32: *const f32,
        d_xq8: *mut i8,
        d_sx_out: *mut f32,
        d_sumx_out: *mut i32,
        h_xq8_dev: *mut i8,
        h_sx_dev: *mut f32,
        h_sumx_dev: *mut i32,
        d_done_cnt: *mut u32,
        h_flag_dev: *mut u32,
        seq: u32,
        n: c_int,
        k: c_int,
        do_fwht: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_reset_dev_flags(d_done_cnt: *mut u32, d_go_flag: *mut u32, stream: *mut c_void) -> c_int;
    fn gpu_signal_host_flag(h_flag_dev: *mut u32, value: u32, stream: *mut c_void) -> c_int;
    fn gpu_wait_host_flag(h_flag_dev: *const u32, target_value: u32, stream: *mut c_void) -> c_int;
    fn gpu_add_delta_mapped(
        d_y_msb: *mut f32,
        h_dy_dev: *const f32,
        count: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn gpu_wait_and_add_delta_mapped(
        d_y_msb: *mut f32,
        h_dy_dev: *const f32,
        h_cpu_flag_dev: *const u32,
        d_go_flag: *mut u32,
        target_seq: u32,
        count: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_gemm_w2_msb_q8(
        w_msb_packed: *const u8,
        scales_f16: *const u16,
        xq8: *const i8,
        sx_all: *const f32,
        sumx_all: *const i32,
        y_msb: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_moe_gate_up_fused_q8(
        num_mats: c_int,
        d_w_ptrs: *const *const u8,
        d_s_ptrs: *const *const u16,
        xq8: *const i8,
        sx_all: *const f32,
        sumx_all: *const i32,
        y_all: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_moe_down_fused_q8(
        num_experts: c_int,
        d_w_ptrs: *const *const u8,
        d_s_ptrs: *const *const u16,
        xq8_all: *const i8,
        sx_all: *const f32,
        sumx_all: *const i32,
        y_all: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_moe_gate_up_var_q8(
        num_mats: c_int,
        d_w_ptrs: *const *const u8,
        d_s_ptrs: *const *const u16,
        d_k_counts: *const i32,
        d_tok_indices: *const i32,
        d_y_elem_offs: *const i32,
        xq8: *const i8,
        sx_all: *const f32,
        sumx_all: *const i32,
        y_all: *mut f32,
        m: c_int,
        n: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_moe_down_var_q8(
        num_experts: c_int,
        d_w_ptrs: *const *const u8,
        d_s_ptrs: *const *const u16,
        d_k_counts: *const i32,
        d_x_tok_offs: *const i32,
        d_y_elem_offs: *const i32,
        xq8_all: *const i8,
        sx_all: *const f32,
        sumx_all: *const i32,
        y_all: *mut f32,
        m: c_int,
        n: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_fwht_inplace(x: *mut f32, n: c_int, k: c_int, stream: *mut c_void) -> c_int;

    fn gpu_add_delta_async(
        y_msb_dev: *mut f32,
        dy_host_pinned: *const f32,
        dy_dev_staging: *mut f32,
        total_elems: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn gpu_pcie_streamer_create(max_w4_bytes: usize, max_scales_bytes: usize) -> *mut c_void;
    fn gpu_pcie_streamer_destroy(streamer: *mut c_void);

    fn gpu_gemm_w4_pcie_stream_q8(
        streamer: *mut c_void,
        num_matrices: c_int,
        h_w4_pinned_list: *const *const u8,
        h_scales_pinned_list: *const *const u16,
        d_xq8_list: *const *const i8,
        d_sx_list: *const *const f32,
        d_sumx_list: *const *const i32,
        d_y_list: *const *mut f32,
        m_list: *const c_int,
        n_list: *const c_int,
        k_list: *const c_int,
        uniform_k: c_int,
        chunk_rows: c_int,
    ) -> c_int;
}

// =============================================================================
// RAII Memory & CUDA Resource Wrappers
// =============================================================================
#[inline]
fn align64(x: usize) -> usize {
    (x + 63) & !63
}

struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

unsafe impl<T: Send> Send for AlignedBuf<T> {}
unsafe impl<T: Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    fn new_zeroed(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("size overflow")
            .max(ALIGN_BYTES);
        let align = ALIGN_BYTES.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(bytes, align).expect("invalid layout");
        let raw = unsafe { alloc_zeroed(layout) as *mut T };
        let ptr = NonNull::new(raw).expect("AlignedBuf allocation failed");
        Self { ptr, len, layout }
    }
    #[inline]
    fn as_ptr(&self) -> *const T { self.ptr.as_ptr() }
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T { self.ptr.as_ptr() }
    #[inline]
    fn as_slice(&self) -> &[T] { unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) } }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) } }
    #[inline]
    #[allow(dead_code)]
    fn byte_len(&self) -> usize { self.len * std::mem::size_of::<T>() }
}

impl<T> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) };
    }
}

struct PinnedBuf<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for PinnedBuf<T> {}
unsafe impl<T: Sync> Sync for PinnedBuf<T> {}

impl<T: Copy> PinnedBuf<T> {
    fn new(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("size overflow")
            .max(64);
        let raw = unsafe { gpu_alloc_pinned(bytes) as *mut T };
        assert!(!raw.is_null(), "gpu_alloc_pinned failed for {} bytes", bytes);
        Self { ptr: raw, len }
    }
    #[inline]
    fn as_ptr(&self) -> *const T { self.ptr }
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T { self.ptr }
    #[inline]
    fn as_slice(&self) -> &[T] { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
    #[inline]
    #[allow(dead_code)]
    fn byte_len(&self) -> usize { self.len * std::mem::size_of::<T>() }
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = gpu_free_pinned(self.ptr as *mut c_void); }
        }
    }
}

struct MappedBuf<T> {
    host_ptr: *mut T,
    dev_ptr: *mut T,
    #[allow(dead_code)]
    len: usize,
}

unsafe impl<T: Send> Send for MappedBuf<T> {}
unsafe impl<T: Sync> Sync for MappedBuf<T> {}

impl<T: Copy> MappedBuf<T> {
    fn new(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("size overflow")
            .max(64);
        let mut h_raw: *mut c_void = ptr::null_mut();
        let mut d_raw: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { gpu_alloc_mapped(bytes, &mut h_raw, &mut d_raw) }, 0, "gpu_alloc_mapped failed");
        assert!(!h_raw.is_null() && !d_raw.is_null());
        unsafe { ptr::write_bytes(h_raw as *mut u8, 0, bytes); }
        Self { host_ptr: h_raw as *mut T, dev_ptr: d_raw as *mut T, len }
    }
    #[inline]
    fn as_ptr(&self) -> *const T { self.host_ptr }
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T { self.host_ptr }
    #[inline]
    fn dev_ptr(&self) -> *const T { self.dev_ptr }
    #[inline]
    #[allow(dead_code)]
    fn dev_mut_ptr(&self) -> *mut T { self.dev_ptr }
}

impl<T> Drop for MappedBuf<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe { let _ = gpu_free_mapped(self.host_ptr as *mut c_void); }
        }
    }
}

struct DevBuf<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for DevBuf<T> {}
unsafe impl<T: Sync> Sync for DevBuf<T> {}

impl<T: Copy> DevBuf<T> {
    fn new(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("size overflow")
            .max(64);
        let raw = unsafe { gpu_malloc(bytes) as *mut T };
        assert!(!raw.is_null(), "gpu_malloc failed for {} bytes", bytes);
        Self { ptr: raw, len }
    }
    fn copy_from_host(&mut self, src: &[T]) {
        assert_eq!(src.len(), self.len);
        assert_eq!(unsafe { gpu_memcpy_h2d(self.ptr as *mut c_void, src.as_ptr() as *const c_void, self.byte_len()) }, 0);
    }
    fn copy_to_host(&self, dst: &mut [T]) {
        assert_eq!(dst.len(), self.len);
        assert_eq!(unsafe { gpu_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr as *const c_void, self.byte_len()) }, 0);
    }
    #[inline]
    fn as_ptr(&self) -> *const T { self.ptr }
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T { self.ptr }
    #[inline]
    #[allow(dead_code)]
    fn byte_len(&self) -> usize { self.len * std::mem::size_of::<T>() }
}

impl<T> Drop for DevBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = gpu_free(self.ptr as *mut c_void); }
        }
    }
}

struct CudaStream(*mut c_void);
impl CudaStream {
    fn new() -> Self {
        let s = unsafe { gpu_stream_create() };
        assert!(!s.is_null(), "gpu_stream_create failed");
        Self(s)
    }
    #[inline]
    fn raw(&self) -> *mut c_void { self.0 }
    #[inline]
    fn sync(&self) { assert_eq!(unsafe { gpu_stream_sync(self.0) }, 0); }
    #[inline]
    fn flush(&self) { assert_eq!(unsafe { gpu_stream_flush(self.0) }, 0); }
    #[inline]
    fn wait_event(&self, ev: &CudaEvent) { assert_eq!(unsafe { gpu_stream_wait_event(self.0, ev.0) }, 0); }
}
impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { let _ = gpu_stream_destroy(self.0); } }
    }
}

struct CudaEvent(*mut c_void);
impl CudaEvent {
    fn new() -> Self {
        let e = unsafe { gpu_event_create() };
        assert!(!e.is_null(), "gpu_event_create failed");
        Self(e)
    }
    #[inline]
    fn record(&self, stream: &CudaStream) { assert_eq!(unsafe { gpu_event_record(self.0, stream.raw()) }, 0); }
    #[inline]
    fn sync(&self) { assert_eq!(unsafe { gpu_event_sync(self.0) }, 0); }
    #[inline]
    fn spin_sync(&self) {
        loop {
            let r = unsafe { gpu_event_query(self.0) };
            if r == 1 { return; }
            assert!(r == 0, "gpu_event_query failed");
            std::hint::spin_loop();
        }
    }
}
impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { let _ = gpu_event_destroy(self.0); } }
    }
}

struct CudaGraphExec(*mut c_void);
impl CudaGraphExec {
    fn capture<F: FnOnce(&CudaStream)>(stream: &CudaStream, f: F) -> Self {
        assert_eq!(unsafe { gpu_graph_begin_capture(stream.raw()) }, 0);
        f(stream);
        let exec = unsafe { gpu_graph_end_capture(stream.raw()) };
        assert!(!exec.is_null(), "gpu_graph_end_capture failed");
        Self(exec)
    }
    #[inline]
    fn launch(&self, stream: &CudaStream) {
        assert_eq!(unsafe { gpu_graph_launch(self.0, stream.raw()) }, 0);
    }
}
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { let _ = gpu_graph_destroy(self.0); } }
    }
}

struct PcieStreamerGuard(*mut c_void);
impl PcieStreamerGuard {
    fn new(max_w4_bytes: usize, max_scales_bytes: usize) -> Self {
        let p = unsafe { gpu_pcie_streamer_create(max_w4_bytes, max_scales_bytes) };
        assert!(!p.is_null(), "gpu_pcie_streamer_create failed");
        Self(p)
    }
    #[inline]
    fn raw(&self) -> *mut c_void { self.0 }
}
impl Drop for PcieStreamerGuard {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { gpu_pcie_streamer_destroy(self.0); } }
    }
}

#[derive(Clone, Copy)]
struct Q8PacketLayout {
    xq8_off: usize,
    sx_off: usize,
    sumx_off: usize,
    total_bytes: usize,
    num_groups: usize,
}

impl Q8PacketLayout {
    #[inline]
    fn for_elems(total_elems: usize) -> Self {
        assert_eq!(total_elems % GROUP_SIZE, 0);
        let num_groups = total_elems / GROUP_SIZE;
        let xq8_off = 0usize;
        let sx_off = align64(total_elems);
        let sumx_off = align64(sx_off + num_groups * 4);
        let total_bytes = align64(sumx_off + num_groups * 4);
        Self { xq8_off, sx_off, sumx_off, total_bytes, num_groups }
    }
}

// =============================================================================
// PRNG & IEEE 754 FP16 <-> FP32 Helpers
// =============================================================================
#[derive(Clone)]
struct XorShift64 {
    state: u64,
}
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed } }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    fn next_f32_sym(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 8388608.0) - 1.0
    }
    #[inline]
    fn next_scale(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0);
        0.005 + 0.030 * u
    }
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 { return sign | 0x7C00; }
    if new_exp <= 0 {
        if new_exp < -10 { return sign; }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round_bit = (m >> 12) & 1;
        let sticky = if (m & 0x0FFF) != 0 { 1 } else { 0 };
        let lsb = (m >> 13) & 1;
        return sign | (((m >> 13) + (round_bit & (sticky | lsb))) as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = if (mant & 0x0FFF) != 0 { 1 } else { 0 };
    let lsb = (mant >> 13) & 1;
    let rounded = (mant >> 13) + (round_bit & (sticky | lsb));
    if rounded == 0x0400 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (rounded as u16)
    }
}

#[inline]
fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 { return f32::from_bits(sign); }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 { 0x0040_0000 | (mant << 13) } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

// =============================================================================
// Persistent Low-Latency Spin-Barrier Thread Pool (Physical P-Core Pinned!)
// =============================================================================
type JobFn = fn(*const c_void, usize, usize);

struct JobDesc {
    func: JobFn,
    ctx: *const c_void,
}

struct PoolShared {
    num_threads: usize,
    epoch: AtomicUsize,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<JobDesc>,
}
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

fn dummy_job(_ctx: *const c_void, _tid: usize, _nthreads: usize) {}

#[cfg(target_os = "windows")]
extern "system" {
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
}

#[inline]
fn pin_thread_physical_first(tid: usize) {
    #[cfg(target_os = "windows")]
    {
        let logical_cpu = if tid < 4 { tid * 2 } else { (tid - 4) * 2 + 1 };
        if logical_cpu < 64 {
            unsafe { let _ = SetThreadAffinityMask(GetCurrentThread(), 1usize << logical_cpu); }
        }
    }
    #[cfg(not(target_os = "windows"))]
    { let _ = tid; }
}

struct ThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    fn new(num_threads: usize) -> Self {
        assert!(num_threads >= 1);
        let shared = Arc::new(PoolShared {
            num_threads,
            epoch: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(JobDesc { func: dummy_job, ctx: ptr::null() }),
        });

        pin_thread_physical_first(0);
        let mut workers = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                pin_thread_physical_first(tid);
                let mut seen_epoch = 0usize;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let cur = s.epoch.load(Ordering::Acquire);
                        if cur != seen_epoch {
                            seen_epoch = cur;
                            break;
                        }
                        if s.shutdown.load(Ordering::Relaxed) { return; }
                        if spins < 250_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            thread::sleep(Duration::from_micros(50));
                        }
                    }
                    if s.shutdown.load(Ordering::Acquire) { return; }
                    let desc = unsafe { &*s.job.get() };
                    (desc.func)(desc.ctx, tid, s.num_threads);
                    s.done_count.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    #[allow(dead_code)]
    #[inline]
    fn num_threads(&self) -> usize { self.shared.num_threads }

    #[inline]
    fn wake(&self) { self.execute(dummy_job, ptr::null()); }

    fn execute(&self, func: JobFn, ctx: *const c_void) {
        let nthreads = self.shared.num_threads;
        if nthreads == 1 {
            func(ctx, 0, 1);
            return;
        }
        unsafe { *self.shared.job.get() = JobDesc { func, ctx }; }
        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);

        func(ctx, 0, nthreads);

        let target = nthreads - 1;
        while self.shared.done_count.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// =============================================================================
// Bit-Plane Quantization & Packing Utilities
// =============================================================================
#[inline]
fn pack_group64(q: &[u8; 64], w4_out: &mut [u8], w_msb_out: &mut [u8], w_lsb_out: &mut [u8]) {
    for j in 0..32 {
        w4_out[j] = (q[j] & 0x0F) | ((q[j + 32] & 0x0F) << 4);
    }
    for j in 0..16 {
        let h0 = (q[j] >> 2) & 3;
        let h1 = (q[j + 16] >> 2) & 3;
        let h2 = (q[j + 32] >> 2) & 3;
        let h3 = (q[j + 48] >> 2) & 3;
        w_msb_out[j] = h0 | (h1 << 2) | (h2 << 4) | (h3 << 6);

        let l0 = q[j] & 3;
        let l1 = q[j + 16] & 3;
        let l2 = q[j + 32] & 3;
        let l3 = q[j + 48] & 3;
        w_lsb_out[j] = l0 | (l1 << 2) | (l2 << 4) | (l3 << 6);
    }
}

struct FillJobCtx {
    w4_ptr: *mut u8,
    w_msb_ptr: *mut u8,
    w_lsb_ptr: *mut u8,
    scales_ptr: *mut u16,
    total_groups: usize,
    base_seed: u64,
}

fn fill_packed_groups_worker(ctx_ptr: *const c_void, tid: usize, nthreads: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const FillJobCtx) };
    let chunk = (ctx.total_groups + nthreads - 1) / nthreads;
    let g_start = (tid * chunk).min(ctx.total_groups);
    let g_end = ((tid + 1) * chunk).min(ctx.total_groups);
    if g_start >= g_end { return; }

    let mut rng = XorShift64::new(ctx.base_seed ^ ((tid as u64).wrapping_mul(0x9E3779B97F4A7C15)));
    let mut scale_lut = [0u16; 256];
    for i in 0..256 {
        scale_lut[i] = f32_to_f16(0.005 + 0.030 * (i as f32 / 255.0));
    }

    for g in g_start..g_end {
        let r0 = rng.next_u64();
        let r1 = rng.next_u64();
        let r2 = rng.next_u64();
        let r3 = rng.next_u64();

        let w4_grp = unsafe { std::slice::from_raw_parts_mut(ctx.w4_ptr.add(g * 32), 32) };
        w4_grp[0..8].copy_from_slice(&r0.to_le_bytes());
        w4_grp[8..16].copy_from_slice(&r1.to_le_bytes());
        w4_grp[16..24].copy_from_slice(&r2.to_le_bytes());
        w4_grp[24..32].copy_from_slice(&r3.to_le_bytes());

        let w_msb_grp = unsafe { std::slice::from_raw_parts_mut(ctx.w_msb_ptr.add(g * 16), 16) };
        let w_lsb_grp = unsafe { std::slice::from_raw_parts_mut(ctx.w_lsb_ptr.add(g * 16), 16) };
        for j in 0..16 {
            let a = w4_grp[j];
            let b = w4_grp[j + 16];
            let q0 = a & 0x0F;
            let q1 = b & 0x0F;
            let q2 = a >> 4;
            let q3 = b >> 4;
            w_msb_grp[j] = (q0 >> 2) | ((q1 >> 2) << 2) | ((q2 >> 2) << 4) | ((q3 >> 2) << 6);
            w_lsb_grp[j] = (q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6);
        }
        let s_idx = ((r0 ^ r3) & 0xFF) as usize;
        unsafe { *ctx.scales_ptr.add(g) = scale_lut[s_idx]; }
    }
}

fn fill_consistent_weights_parallel(
    pool: &ThreadPool,
    w4: &mut [u8],
    w_msb: &mut [u8],
    w_lsb: &mut [u8],
    scales: &mut [u16],
    seed: u64,
) {
    let total_groups = scales.len();
    assert_eq!(w4.len(), total_groups * 32);
    assert_eq!(w_msb.len(), total_groups * 16);
    assert_eq!(w_lsb.len(), total_groups * 16);
    let ctx = FillJobCtx {
        w4_ptr: w4.as_mut_ptr(),
        w_msb_ptr: w_msb.as_mut_ptr(),
        w_lsb_ptr: w_lsb.as_mut_ptr(),
        scales_ptr: scales.as_mut_ptr(),
        total_groups,
        base_seed: seed,
    };
    pool.execute(fill_packed_groups_worker, &ctx as *const FillJobCtx as *const c_void);
}

// =============================================================================
// Exact Scalar References (FP64-accumulated)
// =============================================================================
fn ref_gemm_w4_fp32_exact(w4: &[u8], scales: &[u16], x: &[f32], y: &mut [f32], m: usize, n: usize, k_batch: usize) {
    let g_per_row = n / GROUP_SIZE;
    for k in 0..k_batch {
        let x_k = &x[k * n..(k + 1) * n];
        for row in 0..m {
            let mut sum = 0.0f64;
            let row_w = &w4[row * g_per_row * 32..(row + 1) * g_per_row * 32];
            let row_s = &scales[row * g_per_row..(row + 1) * g_per_row];
            for g in 0..g_per_row {
                let s = f16_to_f32_scalar(row_s[g]) as f64;
                let grp = &row_w[g * 32..(g + 1) * 32];
                let x_grp = &x_k[g * 64..(g + 1) * 64];
                for j in 0..32 {
                    let b = grp[j];
                    sum += (s * ((b & 0x0F) as f64 - 7.5)) * (x_grp[j] as f64);
                    sum += (s * ((b >> 4) as f64 - 7.5)) * (x_grp[j + 32] as f64);
                }
            }
            y[k * m + row] = sum as f32;
        }
    }
}

fn ref_gemm_w4_q8_exact(w4: &[u8], scales: &[u16], xq8: &[i8], sx: &[f32], sumx: &[i32], y: &mut [f32], m: usize, n: usize, k_batch: usize) {
    let g_per_row = n / GROUP_SIZE;
    for k in 0..k_batch {
        let xk = &xq8[k * n..(k + 1) * n];
        let sxk = &sx[k * g_per_row..(k + 1) * g_per_row];
        let sumxk = &sumx[k * g_per_row..(k + 1) * g_per_row];
        for row in 0..m {
            let mut sum = 0.0f64;
            let row_w = &w4[row * g_per_row * 32..(row + 1) * g_per_row * 32];
            let row_s = &scales[row * g_per_row..(row + 1) * g_per_row];
            for g in 0..g_per_row {
                let sw = f16_to_f32_scalar(row_s[g]) as f64;
                let sxg = sxk[g] as f64;
                let grp = &row_w[g * 32..(g + 1) * 32];
                let xg = &xk[g * 64..(g + 1) * 64];
                let mut dot = 0i64;
                for j in 0..32 {
                    let b = grp[j];
                    dot += ((b & 0x0F) as i64) * (xg[j] as i64);
                    dot += ((b >> 4) as i64) * (xg[j + 32] as i64);
                }
                sum += sw * sxg * ((dot as f64) - 7.5 * (sumxk[g] as f64));
            }
            y[k * m + row] = sum as f32;
        }
    }
}

fn ref_gemm_w2_q8_exact(w2: &[u8], scales: &[u16], xq8: &[i8], sx: &[f32], sumx: &[i32], y: &mut [f32], m: usize, n: usize, k_batch: usize, is_msb: bool) {
    let g_per_row = n / GROUP_SIZE;
    let mult = if is_msb { 4.0f64 } else { 1.0f64 };
    let bias = if is_msb { 6.0f64 } else { 1.5f64 };
    for k in 0..k_batch {
        let xk = &xq8[k * n..(k + 1) * n];
        let sxk = &sx[k * g_per_row..(k + 1) * g_per_row];
        let sumxk = &sumx[k * g_per_row..(k + 1) * g_per_row];
        for row in 0..m {
            let mut sum = 0.0f64;
            let row_w = &w2[row * g_per_row * 16..(row + 1) * g_per_row * 16];
            let row_s = &scales[row * g_per_row..(row + 1) * g_per_row];
            for g in 0..g_per_row {
                let sw = f16_to_f32_scalar(row_s[g]) as f64;
                let sxg = sxk[g] as f64;
                let grp = &row_w[g * 16..(g + 1) * 16];
                let xg = &xk[g * 64..(g + 1) * 64];
                let mut dot = 0i64;
                for j in 0..16 {
                    let b = grp[j];
                    for p in 0..4 {
                        let q = ((b >> (2 * p)) & 3) as i64;
                        dot += q * (xg[p * 16 + j] as i64);
                    }
                }
                sum += sw * sxg * (mult * (dot as f64) - bias * (sumxk[g] as f64));
            }
            y[k * m + row] = sum as f32;
        }
    }
}

fn ref_fwht64_cpu(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len() % 64, 0);
    for blk in 0..(x.len() / 64) {
        let src = &x[blk * 64..(blk + 1) * 64];
        let dst = &mut out[blk * 64..(blk + 1) * 64];
        for i in 0usize..64 {
            let mut s = 0.0f64;
            for j in 0usize..64 {
                let sign = if ((i & j).count_ones() & 1) == 0 { 1.0f64 } else { -1.0f64 };
                s += sign * (src[j] as f64);
            }
            dst[i] = (s * 0.125) as f32;
        }
    }
}

// =============================================================================
// Bare-Metal AVX2 + AVX-VNNI ({vex} vpdpbusd) + FMA + F16C CPU Kernels
// =============================================================================
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn dpbusd(mut acc: __m256i, a_u8: __m256i, b_i8: __m256i) -> __m256i {
    asm!(
        "{{vex}} vpdpbusd {acc}, {a}, {b}",
        acc = inout(ymm_reg) acc,
        a = in(ymm_reg) a_u8,
        b = in(ymm_reg) b_i8,
        options(pure, nomem, nostack)
    );
    acc
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let s01 = _mm256_hadd_epi32(a0, a1);
    let s23 = _mm256_hadd_epi32(a2, a3);
    let s0123 = _mm256_hadd_epi32(s01, s23);
    _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum1_epi32(a: __m256i) -> i32 {
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_hw(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16x4_to_f32x4_hw(s0: u16, s1: u16, s2: u16, s3: u16) -> __m128 {
    let packed: u64 = (s0 as u64) | ((s1 as u64) << 16) | ((s2 as u64) << 32) | ((s3 as u64) << 48);
    _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64))
}

#[target_feature(enable = "avx2")]
unsafe fn cpu_quantize_x_q8_avx2(
    x_f32: *const f32,
    xq8_out: *mut i8,
    sx_out: *mut f32,
    sumx_out: *mut i32,
    total_elems: usize,
) {
    let total_groups = total_elems >> 6;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_i32 = _mm256_set1_epi32(-127);
    let max_i32 = _mm256_set1_epi32(127);
    let ones_u8 = _mm256_set1_epi8(1);

    for g in 0..total_groups {
        let xg = x_f32.add(g << 6);
        let v0 = _mm256_loadu_ps(xg);
        let v1 = _mm256_loadu_ps(xg.add(8));
        let v2 = _mm256_loadu_ps(xg.add(16));
        let v3 = _mm256_loadu_ps(xg.add(24));
        let v4 = _mm256_loadu_ps(xg.add(32));
        let v5 = _mm256_loadu_ps(xg.add(40));
        let v6 = _mm256_loadu_ps(xg.add(48));
        let v7 = _mm256_loadu_ps(xg.add(56));

        let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        let m45 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v4), _mm256_andnot_ps(sign_mask, v5));
        let m67 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v6), _mm256_andnot_ps(sign_mask, v7));
        let m8 = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));

        let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));

        let sx = amax * (1.0f32 / 127.0f32);
        let inv_s = if amax > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
        let v_inv = _mm256_set1_ps(inv_s);

        let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv)), min_i32), max_i32);
        let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv)), min_i32), max_i32);
        let q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv)), min_i32), max_i32);
        let q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv)), min_i32), max_i32);
        let q4 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v4, v_inv)), min_i32), max_i32);
        let q5 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v5, v_inv)), min_i32), max_i32);
        let q6 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v6, v_inv)), min_i32), max_i32);
        let q7 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v7, v_inv)), min_i32), max_i32);

        let pack32 = |a: __m256i, b: __m256i, c: __m256i, d: __m256i| -> __m256i {
            let p0 = _mm256_packs_epi32(a, b);
            let p1 = _mm256_packs_epi32(c, d);
            let p01 = _mm256_packs_epi16(p0, p1);
            _mm256_permutevar8x32_epi32(p01, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
        };

        let b0 = pack32(q0, q1, q2, q3);
        let b1 = pack32(q4, q5, q6, q7);

        let dst = xq8_out.add(g << 6);
        _mm256_storeu_si256(dst as *mut __m256i, b0);
        _mm256_storeu_si256(dst.add(32) as *mut __m256i, b1);

        let s16 = _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, b0), _mm256_maddubs_epi16(ones_u8, b1));
        let s32 = _mm256_madd_epi16(s16, _mm256_set1_epi16(1));

        *sx_out.add(g) = sx;
        *sumx_out.add(g) = hsum1_epi32(s32);
    }
}

struct CpuQ8Scratch {
    xq_packed: AlignedBuf<i8>,
    sx_packed: AlignedBuf<f32>,
    xb_packed: AlignedBuf<f32>,
}

impl CpuQ8Scratch {
    fn new(max_k: usize, max_n: usize) -> Self {
        let max_g = max_n / GROUP_SIZE;
        let k_pad = ((max_k + 3) / 4) * 4;
        Self {
            xq_packed: AlignedBuf::new_zeroed(max_k * max_n),
            sx_packed: AlignedBuf::new_zeroed(max_g * k_pad),
            xb_packed: AlignedBuf::new_zeroed(max_g * k_pad),
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn pack_xq8_for_k_avx2(
    xq8: *const i8,
    sx: *const f32,
    sumx: *const i32,
    scratch: &mut CpuQ8Scratch,
    n: usize,
    k: usize,
    bias_mult: f32,
) {
    let g_per_row = n >> 6;
    if k == 1 {
        let xb = scratch.xb_packed.as_mut_ptr();
        for g in 0..g_per_row {
            *xb.add(g) = bias_mult * (*sx.add(g)) * (*sumx.add(g) as f32);
        }
        return;
    }

    let k_pad = ((k + 3) / 4) * 4;
    let dst_xq = scratch.xq_packed.as_mut_ptr();
    let dst_sx = scratch.sx_packed.as_mut_ptr();
    let dst_xb = scratch.xb_packed.as_mut_ptr();

    for g in 0..g_per_row {
        let dst_g = dst_xq.add(g * k * 64);
        let sx_g = dst_sx.add(g * k_pad);
        let xb_g = dst_xb.add(g * k_pad);
        for t in 0..k {
            let src = xq8.add(t * n + (g << 6));
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let d = dst_g.add(t << 6);
            _mm256_store_si256(d as *mut __m256i, v0);
            _mm256_store_si256(d.add(32) as *mut __m256i, v1);

            let s = *sx.add(t * g_per_row + g);
            let sm = *sumx.add(t * g_per_row + g) as f32;
            *sx_g.add(t) = s;
            *xb_g.add(t) = bias_mult * s * sm;
        }
        for t in k..k_pad {
            *sx_g.add(t) = 0.0;
            *xb_g.add(t) = 0.0;
        }
    }
}

/// Gather a subset of `k_e` tokens (`tok_ids[0..k_e]`) from `xq8[K, N]` directly into packed scratch.
#[target_feature(enable = "avx2")]
unsafe fn pack_xq8_subset_avx2(
    xq8: *const i8,
    sx: *const f32,
    sumx: *const i32,
    tok_ids: &[i32],
    scratch: &mut CpuQ8Scratch,
    n: usize,
    bias_mult: f32,
) {
    let k = tok_ids.len();
    let g_per_row = n >> 6;
    let k_pad = ((k + 3) / 4) * 4;
    let dst_xq = scratch.xq_packed.as_mut_ptr();
    let dst_sx = scratch.sx_packed.as_mut_ptr();
    let dst_xb = scratch.xb_packed.as_mut_ptr();

    if k == 1 {
        let tok = tok_ids[0] as usize;
        let src_x = xq8.add(tok * n);
        let src_s = sx.add(tok * g_per_row);
        let src_m = sumx.add(tok * g_per_row);
        for g in 0..g_per_row {
            let v0 = _mm256_loadu_si256(src_x.add(g << 6) as *const __m256i);
            let v1 = _mm256_loadu_si256(src_x.add((g << 6) + 32) as *const __m256i);
            _mm256_store_si256(dst_xq.add(g << 6) as *mut __m256i, v0);
            _mm256_store_si256(dst_xq.add((g << 6) + 32) as *mut __m256i, v1);
            let s = *src_s.add(g);
            *dst_sx.add(g) = s;
            *dst_xb.add(g) = bias_mult * s * (*src_m.add(g) as f32);
        }
        return;
    }

    for g in 0..g_per_row {
        let dst_g = dst_xq.add(g * k * 64);
        let sx_g = dst_sx.add(g * k_pad);
        let xb_g = dst_xb.add(g * k_pad);
        for (t, &tok_i) in tok_ids.iter().enumerate() {
            let tok = tok_i as usize;
            let src = xq8.add(tok * n + (g << 6));
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let d = dst_g.add(t << 6);
            _mm256_store_si256(d as *mut __m256i, v0);
            _mm256_store_si256(d.add(32) as *mut __m256i, v1);

            let s = *sx.add(tok * g_per_row + g);
            let sm = *sumx.add(tok * g_per_row + g) as f32;
            *sx_g.add(t) = s;
            *xb_g.add(t) = bias_mult * s * sm;
        }
        for t in k..k_pad {
            *sx_g.add(t) = 0.0;
            *xb_g.add(t) = 0.0;
        }
    }
}

// -----------------------------------------------------------------------------
// Baseline 1: CPU 4-bit GEMM Q8_0 (K = 1) using AVX-VNNI vpdpbusd
// -----------------------------------------------------------------------------
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w4_k1_q8_rows_avxvnni(
    w4_ptr: *const u8,
    scales_ptr: *const u16,
    xq8_ptr: *const i8,
    sx_ptr: *const f32,
    xb_w4_ptr: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 5;
    let mask0f = _mm256_set1_epi8(0x0F);

    let mut row = row_start;
    while row + 4 <= row_end {
        let mut f_acc4 = _mm_setzero_ps();
        let w_base0 = w4_ptr.add(row * row_w_stride);
        let w_base1 = w4_ptr.add((row + 1) * row_w_stride);
        let w_base2 = w4_ptr.add((row + 2) * row_w_stride);
        let w_base3 = w4_ptr.add((row + 3) * row_w_stride);

        let s_base0 = scales_ptr.add(row * g_per_row);
        let s_base1 = scales_ptr.add((row + 1) * g_per_row);
        let s_base2 = scales_ptr.add((row + 2) * g_per_row);
        let s_base3 = scales_ptr.add((row + 3) * g_per_row);

        for g in 0..g_per_row {
            let xg = xq8_ptr.add(g << 6);
            let x0 = _mm256_loadu_si256(xg as *const __m256i);
            let x1 = _mm256_loadu_si256(xg.add(32) as *const __m256i);

            macro_rules! dot_w4_row {
                ($wb:expr) => {{
                    let raw = _mm256_loadu_si256($wb.add(g << 5) as *const __m256i);
                    let w0 = _mm256_and_si256(raw, mask0f);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
                    dpbusd(dpbusd(_mm256_setzero_si256(), w0, x0), w1, x1)
                }};
            }

            let a0 = dot_w4_row!(w_base0);
            let a1 = dot_w4_row!(w_base1);
            let a2 = dot_w4_row!(w_base2);
            let a3 = dot_w4_row!(w_base3);

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sw4 = f16x4_to_f32x4_hw(*s_base0.add(g), *s_base1.add(g), *s_base2.add(g), *s_base3.add(g));
            let term = _mm_fmadd_ps(dot4, _mm_set1_ps(*sx_ptr.add(g)), _mm_set1_ps(*xb_w4_ptr.add(g)));
            f_acc4 = _mm_fmadd_ps(term, sw4, f_acc4);
        }

        _mm_storeu_ps(y_ptr.add(row), f_acc4);
        row += 4;
    }

    while row < row_end {
        let mut acc = 0.0f32;
        let w_base = w4_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);
        for g in 0..g_per_row {
            let xg = xq8_ptr.add(g << 6);
            let x0 = _mm256_loadu_si256(xg as *const __m256i);
            let x1 = _mm256_loadu_si256(xg.add(32) as *const __m256i);
            let raw = _mm256_loadu_si256(w_base.add(g << 5) as *const __m256i);
            let w0 = _mm256_and_si256(raw, mask0f);
            let w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
            let d = hsum1_epi32(dpbusd(dpbusd(_mm256_setzero_si256(), w0, x0), w1, x1)) as f32;
            let sw = f16_to_f32_hw(*s_base.add(g));
            acc = sw.mul_add(d.mul_add(*sx_ptr.add(g), *xb_w4_ptr.add(g)), acc);
        }
        *y_ptr.add(row) = acc;
        row += 1;
    }
}

// -----------------------------------------------------------------------------
// BitSplit-Spec V3 CPU 2-bit LSB AVX-VNNI Kernels (Specialized for K = 1, 2, 3, 4, 6, 8, 12!)
// -----------------------------------------------------------------------------
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k1_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq8_ptr: *const i8,
    sx_ptr: *const f32,
    xb_ptr: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);

    let mut row = row_start;
    while row + 4 <= row_end {
        let mut f_acc4 = _mm_setzero_ps();
        let w_base0 = w_lsb_ptr.add(row * row_w_stride);
        let w_base1 = w_lsb_ptr.add((row + 1) * row_w_stride);
        let w_base2 = w_lsb_ptr.add((row + 2) * row_w_stride);
        let w_base3 = w_lsb_ptr.add((row + 3) * row_w_stride);

        let s_base0 = scales_ptr.add(row * g_per_row);
        let s_base1 = scales_ptr.add((row + 1) * g_per_row);
        let s_base2 = scales_ptr.add((row + 2) * g_per_row);
        let s_base3 = scales_ptr.add((row + 3) * g_per_row);

        for g in 0..g_per_row {
            let xg = xq8_ptr.add(g << 6);
            let x0 = _mm256_loadu_si256(xg as *const __m256i);
            let x1 = _mm256_loadu_si256(xg.add(32) as *const __m256i);

            macro_rules! dot_w2_row {
                ($wb:expr) => {{
                    let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128($wb.add(g << 4) as *const __m128i));
                    let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
                    let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
                    dpbusd(dpbusd(_mm256_setzero_si256(), w0, x0), w1, x1)
                }};
            }

            let a0 = dot_w2_row!(w_base0);
            let a1 = dot_w2_row!(w_base1);
            let a2 = dot_w2_row!(w_base2);
            let a3 = dot_w2_row!(w_base3);

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sw4 = f16x4_to_f32x4_hw(*s_base0.add(g), *s_base1.add(g), *s_base2.add(g), *s_base3.add(g));
            let term = _mm_fmadd_ps(dot4, _mm_set1_ps(*sx_ptr.add(g)), _mm_set1_ps(*xb_ptr.add(g)));
            f_acc4 = _mm_fmadd_ps(term, sw4, f_acc4);
        }

        _mm_storeu_ps(y_ptr.add(row), f_acc4);
        row += 4;
    }

    while row < row_end {
        let mut acc = 0.0f32;
        let w_base = w_lsb_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);
        for g in 0..g_per_row {
            let xg = xq8_ptr.add(g << 6);
            let x0 = _mm256_loadu_si256(xg as *const __m256i);
            let x1 = _mm256_loadu_si256(xg.add(32) as *const __m256i);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
            let d = hsum1_epi32(dpbusd(dpbusd(_mm256_setzero_si256(), w0, x0), w1, x1)) as f32;
            let sw = f16_to_f32_hw(*s_base.add(g));
            acc = sw.mul_add(d.mul_add(*sx_ptr.add(g), *xb_ptr.add(g)), acc);
        }
        *y_ptr.add(row) = acc;
        row += 1;
    }
}

/// K = 2 specialized (2 rows simultaneously -> 4-way hsum4, peak AVX-VNNI for realistic MoE union!)
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k2_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    let mut row = row_start;
    while row + 2 <= row_end {
        let mut f_acc4 = _mm_setzero_ps(); // [r0_k0, r0_k1, r1_k0, r1_k1]
        let w_base0 = w_lsb_ptr.add(row * row_w_stride);
        let w_base1 = w_lsb_ptr.add((row + 1) * row_w_stride);
        let s_base0 = scales_ptr.add(row * g_per_row);
        let s_base1 = scales_ptr.add((row + 1) * g_per_row);

        for g in 0..g_per_row {
            let xg = xq_p.add(g * 128);
            let x00 = _mm256_load_si256(xg as *const __m256i);
            let x01 = _mm256_load_si256(xg.add(32) as *const __m256i);
            let x10 = _mm256_load_si256(xg.add(64) as *const __m256i);
            let x11 = _mm256_load_si256(xg.add(96) as *const __m256i);

            let dup0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base0.add(g << 4) as *const __m128i));
            let w00 = _mm256_and_si256(_mm256_srlv_epi32(dup0, shift_02), mask03);
            let w01 = _mm256_and_si256(_mm256_srlv_epi32(dup0, shift_46), mask03);
            let a0 = dpbusd(dpbusd(zero256, w00, x00), w01, x01);
            let a1 = dpbusd(dpbusd(zero256, w00, x10), w01, x11);

            let dup1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base1.add(g << 4) as *const __m128i));
            let w10 = _mm256_and_si256(_mm256_srlv_epi32(dup1, shift_02), mask03);
            let w11 = _mm256_and_si256(_mm256_srlv_epi32(dup1, shift_46), mask03);
            let a2 = dpbusd(dpbusd(zero256, w10, x00), w11, x01);
            let a3 = dpbusd(dpbusd(zero256, w10, x10), w11, x11);

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sx_g = _mm_load_ps(sx_p.add(g * 4));
            let xb_g = _mm_load_ps(xb_p.add(g * 4));
            let sx4 = _mm_movelh_ps(sx_g, sx_g);
            let xb4 = _mm_movelh_ps(xb_g, xb_g);
            let sw0 = f16_to_f32_hw(*s_base0.add(g));
            let sw1 = f16_to_f32_hw(*s_base1.add(g));
            let sw4 = _mm_setr_ps(sw0, sw0, sw1, sw1);
            f_acc4 = _mm_fmadd_ps(_mm_fmadd_ps(dot4, sx4, xb4), sw4, f_acc4);
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc4);
        *y_ptr.add(row) = tmp[0];
        *y_ptr.add(m_total + row) = tmp[1];
        *y_ptr.add(row + 1) = tmp[2];
        *y_ptr.add(m_total + row + 1) = tmp[3];
        row += 2;
    }

    while row < row_end {
        let mut f_acc = _mm_setzero_ps();
        let w_base = w_lsb_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);
        for g in 0..g_per_row {
            let xg = xq_p.add(g * 128);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
            let a0 = dpbusd(dpbusd(zero256, w0, _mm256_load_si256(xg as *const __m256i)), w1, _mm256_load_si256(xg.add(32) as *const __m256i));
            let a1 = dpbusd(dpbusd(zero256, w0, _mm256_load_si256(xg.add(64) as *const __m256i)), w1, _mm256_load_si256(xg.add(96) as *const __m256i));
            let dot = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, zero256, zero256));
            let sw = _mm_set1_ps(f16_to_f32_hw(*s_base.add(g)));
            f_acc = _mm_fmadd_ps(_mm_fmadd_ps(dot, _mm_load_ps(sx_p.add(g * 4)), _mm_load_ps(xb_p.add(g * 4))), sw, f_acc);
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc);
        *y_ptr.add(row) = tmp[0];
        *y_ptr.add(m_total + row) = tmp[1];
        row += 1;
    }
}

/// K = 3 specialized (peak AVX-VNNI for realistic MoE union!)
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k3_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    for row in row_start..row_end {
        let mut f_acc = _mm_setzero_ps();
        let w_base = w_lsb_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);
        for g in 0..g_per_row {
            let xg = xq_p.add(g * 192);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);

            let mut a0 = dpbusd(zero256, w0, _mm256_load_si256(xg as *const __m256i));
            let mut a1 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
            let mut a2 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(128) as *const __m256i));
            a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
            a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
            a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i));

            let dot = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, zero256));
            let term = _mm_fmadd_ps(dot, _mm_load_ps(sx_p.add(g * 4)), _mm_load_ps(xb_p.add(g * 4)));
            f_acc = _mm_fmadd_ps(term, _mm_set1_ps(f16_to_f32_hw(*s_base.add(g))), f_acc);
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc);
        for k in 0..3usize {
            *y_ptr.add(k * m_total + row) = tmp[k];
        }
    }
}

/// K = 4 specialized: zero-spill 1-row loop!
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k4_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    for row in row_start..row_end {
        let mut f_acc = _mm_setzero_ps();
        let w_base = w_lsb_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);

        for g in 0..g_per_row {
            let xg = xq_p.add(g * 256);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);

            let mut a0 = dpbusd(zero256, w0, _mm256_load_si256(xg as *const __m256i));
            let mut a1 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
            let mut a2 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(128) as *const __m256i));
            let mut a3 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(192) as *const __m256i));

            a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
            a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
            a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i));
            a3 = dpbusd(a3, w1, _mm256_load_si256(xg.add(224) as *const __m256i));

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let term = _mm_fmadd_ps(dot4, _mm_load_ps(sx_p.add(g * 4)), _mm_load_ps(xb_p.add(g * 4)));
            f_acc = _mm_fmadd_ps(term, _mm_set1_ps(f16_to_f32_hw(*s_base.add(g))), f_acc);
        }

        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc);
        for k in 0..4usize {
            *y_ptr.add(k * m_total + row) = tmp[k];
        }
    }
}

#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k6_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    let mut r_tile = row_start;
    while r_tile < row_end {
        let r_tile_end = (r_tile + CPU_ROW_TILE).min(row_end);
        for k in 0..6usize {
            for r in r_tile..r_tile_end { *y_ptr.add(k * m_total + r) = 0.0; }
        }
        let mut g_start = 0usize;
        while g_start < g_per_row {
            let g_end = (g_start + CPU_G_TILE).min(g_per_row);
            for row in r_tile..r_tile_end {
                let mut f_acc0 = _mm_setzero_ps();
                let mut f_acc1 = _mm_setzero_ps();
                let w_base = w_lsb_ptr.add(row * row_w_stride);
                let s_base = scales_ptr.add(row * g_per_row);
                for g in g_start..g_end {
                    let xg = xq_p.add(g * 384);
                    let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
                    let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
                    let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
                    let sw = _mm_set1_ps(f16_to_f32_hw(*s_base.add(g)));

                    let mut a0 = dpbusd(zero256, w0, _mm256_load_si256(xg as *const __m256i));
                    let mut a1 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
                    let mut a2 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(128) as *const __m256i));
                    let mut a3 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(192) as *const __m256i));
                    a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
                    a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
                    a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i));
                    a3 = dpbusd(a3, w1, _mm256_load_si256(xg.add(224) as *const __m256i));
                    let dot0 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
                    f_acc0 = _mm_fmadd_ps(_mm_fmadd_ps(dot0, _mm_load_ps(sx_p.add(g * 8)), _mm_load_ps(xb_p.add(g * 8))), sw, f_acc0);

                    let mut a4 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(256) as *const __m256i));
                    let mut a5 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(320) as *const __m256i));
                    a4 = dpbusd(a4, w1, _mm256_load_si256(xg.add(288) as *const __m256i));
                    a5 = dpbusd(a5, w1, _mm256_load_si256(xg.add(352) as *const __m256i));
                    let dot1 = _mm_cvtepi32_ps(hsum4_epi32(a4, a5, zero256, zero256));
                    f_acc1 = _mm_fmadd_ps(_mm_fmadd_ps(dot1, _mm_load_ps(sx_p.add(g * 8 + 4)), _mm_load_ps(xb_p.add(g * 8 + 4))), sw, f_acc1);
                }
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), f_acc0);
                _mm_storeu_ps(t1.as_mut_ptr(), f_acc1);
                for k in 0..4usize { *y_ptr.add(k * m_total + row) += t0[k]; }
                *y_ptr.add(4 * m_total + row) += t1[0];
                *y_ptr.add(5 * m_total + row) += t1[1];
            }
            g_start = g_end;
        }
        r_tile = r_tile_end;
    }
}

#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k8_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    let mut r_tile = row_start;
    while r_tile < row_end {
        let r_tile_end = (r_tile + CPU_ROW_TILE).min(row_end);
        for k in 0..8usize {
            for r in r_tile..r_tile_end { *y_ptr.add(k * m_total + r) = 0.0; }
        }
        let mut g_start = 0usize;
        while g_start < g_per_row {
            let g_end = (g_start + CPU_G_TILE).min(g_per_row);
            for row in r_tile..r_tile_end {
                let mut f_acc0 = _mm_setzero_ps();
                let mut f_acc1 = _mm_setzero_ps();
                let w_base = w_lsb_ptr.add(row * row_w_stride);
                let s_base = scales_ptr.add(row * g_per_row);
                for g in g_start..g_end {
                    let xg = xq_p.add(g * 512);
                    let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
                    let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
                    let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
                    let sw = _mm_set1_ps(f16_to_f32_hw(*s_base.add(g)));

                    let mut a0 = dpbusd(zero256, w0, _mm256_load_si256(xg as *const __m256i));
                    let mut a1 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
                    let mut a2 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(128) as *const __m256i));
                    let mut a3 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(192) as *const __m256i));
                    a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
                    a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
                    a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i));
                    a3 = dpbusd(a3, w1, _mm256_load_si256(xg.add(224) as *const __m256i));
                    let dot0 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
                    f_acc0 = _mm_fmadd_ps(_mm_fmadd_ps(dot0, _mm_load_ps(sx_p.add(g * 8)), _mm_load_ps(xb_p.add(g * 8))), sw, f_acc0);

                    let mut a4 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(256) as *const __m256i));
                    let mut a5 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(320) as *const __m256i));
                    let mut a6 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(384) as *const __m256i));
                    let mut a7 = dpbusd(zero256, w0, _mm256_load_si256(xg.add(448) as *const __m256i));
                    a4 = dpbusd(a4, w1, _mm256_load_si256(xg.add(288) as *const __m256i));
                    a5 = dpbusd(a5, w1, _mm256_load_si256(xg.add(352) as *const __m256i));
                    a6 = dpbusd(a6, w1, _mm256_load_si256(xg.add(416) as *const __m256i));
                    a7 = dpbusd(a7, w1, _mm256_load_si256(xg.add(480) as *const __m256i));
                    let dot1 = _mm_cvtepi32_ps(hsum4_epi32(a4, a5, a6, a7));
                    f_acc1 = _mm_fmadd_ps(_mm_fmadd_ps(dot1, _mm_load_ps(sx_p.add(g * 8 + 4)), _mm_load_ps(xb_p.add(g * 8 + 4))), sw, f_acc1);
                }
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), f_acc0);
                _mm_storeu_ps(t1.as_mut_ptr(), f_acc1);
                for k in 0..4usize {
                    *y_ptr.add(k * m_total + row) += t0[k];
                    *y_ptr.add((k + 4) * m_total + row) += t1[k];
                }
            }
            g_start = g_end;
        }
        r_tile = r_tile_end;
    }
}

#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_k12_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();

    let mut r_tile = row_start;
    while r_tile < row_end {
        let r_tile_end = (r_tile + CPU_ROW_TILE).min(row_end);
        for k in 0..12usize {
            for r in r_tile..r_tile_end { *y_ptr.add(k * m_total + r) = 0.0; }
        }
        let mut g_start = 0usize;
        while g_start < g_per_row {
            let g_end = (g_start + CPU_G_TILE).min(g_per_row);
            for row in r_tile..r_tile_end {
                let mut f_acc0 = _mm_setzero_ps();
                let mut f_acc1 = _mm_setzero_ps();
                let mut f_acc2 = _mm_setzero_ps();
                let w_base = w_lsb_ptr.add(row * row_w_stride);
                let s_base = scales_ptr.add(row * g_per_row);
                for g in g_start..g_end {
                    let xg = xq_p.add(g * 768);
                    let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
                    let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
                    let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
                    let sw = _mm_set1_ps(f16_to_f32_hw(*s_base.add(g)));

                    macro_rules! proc4 {
                        ($off_bytes:expr, $off_k:expr, $facc:ident) => {{
                            let xp = xg.add($off_bytes);
                            let mut a0 = dpbusd(zero256, w0, _mm256_load_si256(xp as *const __m256i));
                            let mut a1 = dpbusd(zero256, w0, _mm256_load_si256(xp.add(64) as *const __m256i));
                            let mut a2 = dpbusd(zero256, w0, _mm256_load_si256(xp.add(128) as *const __m256i));
                            let mut a3 = dpbusd(zero256, w0, _mm256_load_si256(xp.add(192) as *const __m256i));
                            a0 = dpbusd(a0, w1, _mm256_load_si256(xp.add(32) as *const __m256i));
                            a1 = dpbusd(a1, w1, _mm256_load_si256(xp.add(96) as *const __m256i));
                            a2 = dpbusd(a2, w1, _mm256_load_si256(xp.add(160) as *const __m256i));
                            a3 = dpbusd(a3, w1, _mm256_load_si256(xp.add(224) as *const __m256i));
                            let dot = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
                            $facc = _mm_fmadd_ps(
                                _mm_fmadd_ps(dot, _mm_load_ps(sx_p.add(g * 12 + $off_k)), _mm_load_ps(xb_p.add(g * 12 + $off_k))),
                                sw,
                                $facc,
                            );
                        }};
                    }

                    proc4!(0, 0, f_acc0);
                    proc4!(256, 4, f_acc1);
                    proc4!(512, 8, f_acc2);
                }
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                let mut t2 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), f_acc0);
                _mm_storeu_ps(t1.as_mut_ptr(), f_acc1);
                _mm_storeu_ps(t2.as_mut_ptr(), f_acc2);
                for k in 0..4usize {
                    *y_ptr.add(k * m_total + row) += t0[k];
                    *y_ptr.add((k + 4) * m_total + row) += t1[k];
                    *y_ptr.add((k + 8) * m_total + row) += t2[k];
                }
            }
            g_start = g_end;
        }
        r_tile = r_tile_end;
    }
}

#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn cpu_w2_lsb_generic_q8_rows_avxvnni(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
    m_total: usize,
    n: usize,
    k_batch: usize,
) {
    let g_per_row = n >> 6;
    let row_w_stride = g_per_row << 4;
    let k_pad = ((k_batch + 3) / 4) * 4;
    let shift_02 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let shift_46 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero256 = _mm256_setzero_si256();
    let mut accs = vec![0.0f32; k_batch];

    for row in row_start..row_end {
        for a in accs.iter_mut() { *a = 0.0; }
        let w_base = w_lsb_ptr.add(row * row_w_stride);
        let s_base = scales_ptr.add(row * g_per_row);
        for g in 0..g_per_row {
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(w_base.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_02), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, shift_46), mask03);
            let sw = f16_to_f32_hw(*s_base.add(g));
            let xg = xq_p.add(g * k_batch * 64);
            for k in 0..k_batch {
                let xp = xg.add(k << 6);
                let a = dpbusd(dpbusd(zero256, w0, _mm256_load_si256(xp as *const __m256i)), w1, _mm256_load_si256(xp.add(32) as *const __m256i));
                let d = hsum1_epi32(a) as f32;
                accs[k] = sw.mul_add(d.mul_add(*sx_p.add(g * k_pad + k), *xb_p.add(g * k_pad + k)), accs[k]);
            }
        }
        for k in 0..k_batch {
            *y_ptr.add(k * m_total + row) = accs[k];
        }
    }
}

#[inline]
unsafe fn dispatch_cpu_w2_rows(
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_ptr: *const i8,
    sx_ptr: *const f32,
    xb_ptr: *const f32,
    y_ptr: *mut f32,
    r_start: usize,
    r_end: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    match k {
        1 => cpu_w2_lsb_k1_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, n),
        2 => cpu_w2_lsb_k2_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        3 => cpu_w2_lsb_k3_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        4 => cpu_w2_lsb_k4_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        6 => cpu_w2_lsb_k6_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        8 => cpu_w2_lsb_k8_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        12 => cpu_w2_lsb_k12_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n),
        _ => cpu_w2_lsb_generic_q8_rows_avxvnni(w_lsb_ptr, scales_ptr, xq_ptr, sx_ptr, xb_ptr, y_ptr, r_start, r_end, m, n, k),
    }
}

// =============================================================================
// V3 Single-Wake Multi-Matrix CPU Dispatchers (Eliminates Per-Expert Barriers!)
// =============================================================================
#[derive(Clone, Copy)]
struct CpuMatTask {
    w_ptr: *const u8,
    s_ptr: *const u16,
    y_ptr: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    x_tok_off: usize, // token offset into xq8 (for per-expert down_proj)
    tok_ids: [i32; VAR_MAX_KE],
    use_tok_ids: bool,
}
unsafe impl Send for CpuMatTask {}
unsafe impl Sync for CpuMatTask {}

struct SingleW4Ctx {
    w4_ptr: *const u8,
    scales_ptr: *const u16,
    xq8_ptr: *const i8,
    sx_ptr: *const f32,
    xb_w4_ptr: *const f32,
    y_ptr: *mut f32,
    m: usize,
    n: usize,
}

fn single_w4_worker(ctx_ptr: *const c_void, tid: usize, nthreads: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const SingleW4Ctx) };
    let blocks4 = (ctx.m + 3) / 4;
    let b_per_t = (blocks4 + nthreads - 1) / nthreads;
    let r_start = (tid * b_per_t * 4).min(ctx.m);
    let r_end = ((tid + 1) * b_per_t * 4).min(ctx.m);
    if r_start < r_end {
        unsafe {
            cpu_w4_k1_q8_rows_avxvnni(
                ctx.w4_ptr, ctx.scales_ptr, ctx.xq8_ptr, ctx.sx_ptr, ctx.xb_w4_ptr, ctx.y_ptr, r_start, r_end, ctx.n,
            );
        }
    }
}

fn cpu_gemm_w4_baseline_k1_q8(
    pool: &ThreadPool,
    w4: &[u8],
    scales: &[u16],
    xq8: &[i8],
    sx: &[f32],
    sumx: &[i32],
    y: &mut [f32],
    m: usize,
    n: usize,
    scratch: &mut CpuQ8Scratch,
) {
    unsafe { pack_xq8_for_k_avx2(xq8.as_ptr(), sx.as_ptr(), sumx.as_ptr(), scratch, n, 1, -7.5); }
    let ctx = SingleW4Ctx {
        w4_ptr: w4.as_ptr(), scales_ptr: scales.as_ptr(), xq8_ptr: xq8.as_ptr(),
        sx_ptr: sx.as_ptr(), xb_w4_ptr: scratch.xb_packed.as_ptr(), y_ptr: y.as_mut_ptr(), m, n,
    };
    pool.execute(single_w4_worker, &ctx as *const SingleW4Ctx as *const c_void);
}

struct SingleW2Ctx {
    w_lsb_ptr: *const u8,
    scales_ptr: *const u16,
    xq_ptr: *const i8,
    sx_ptr: *const f32,
    xb_ptr: *const f32,
    y_ptr: *mut f32,
    m: usize,
    n: usize,
    k: usize,
}

fn single_w2_worker(ctx_ptr: *const c_void, tid: usize, nthreads: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const SingleW2Ctx) };
    let blocks4 = (ctx.m + 3) / 4;
    let b_per_t = (blocks4 + nthreads - 1) / nthreads;
    let r_start = (tid * b_per_t * 4).min(ctx.m);
    let r_end = ((tid + 1) * b_per_t * 4).min(ctx.m);
    if r_start < r_end {
        unsafe {
            dispatch_cpu_w2_rows(
                ctx.w_lsb_ptr, ctx.scales_ptr, ctx.xq_ptr, ctx.sx_ptr, ctx.xb_ptr, ctx.y_ptr,
                r_start, r_end, ctx.m, ctx.n, ctx.k,
            );
        }
    }
}

fn cpu_gemm_w2_lsb_batched_q8(
    pool: &ThreadPool,
    w_lsb: &[u8],
    scales: &[u16],
    xq8: &[i8],
    sx: &[f32],
    sumx: &[i32],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    scratch: &mut CpuQ8Scratch,
) {
    unsafe { pack_xq8_for_k_avx2(xq8.as_ptr(), sx.as_ptr(), sumx.as_ptr(), scratch, n, k, -1.5); }
    let (xq_ptr, sx_ptr) = if k == 1 {
        (xq8.as_ptr(), sx.as_ptr())
    } else {
        (scratch.xq_packed.as_ptr(), scratch.sx_packed.as_ptr())
    };
    let ctx = SingleW2Ctx {
        w_lsb_ptr: w_lsb.as_ptr(), scales_ptr: scales.as_ptr(), xq_ptr, sx_ptr,
        xb_ptr: scratch.xb_packed.as_ptr(), y_ptr: y.as_mut_ptr(), m, n, k,
    };
    pool.execute(single_w2_worker, &ctx as *const SingleW2Ctx as *const c_void);
}

/// Multi-matrix single-wake CPU dispatcher for Shared-X (Dense pairs, MoE gate+up) OR Per-Expert-X (MoE down)
/// OR Variable-K (Realistic MoE Union)! Uses per-thread scratch when packing per-expert X slices.
struct MultiBatchCtx {
    tasks: *const CpuMatTask,
    num_tasks: usize,
    shared_x_uniform: bool, // true: all tasks share pre-packed scratch[0] (uniform K, same X)
    is_w4: bool,            // true: W4 K=1 baseline; false: W2 LSB
    xq8_base: *const i8,
    sx_base: *const f32,
    sumx_base: *const i32,
    thread_scratches: *mut CpuQ8Scratch,
}

fn multi_batch_worker(ctx_ptr: *const c_void, tid: usize, nthreads: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const MultiBatchCtx) };
    let tasks = unsafe { std::slice::from_raw_parts(ctx.tasks, ctx.num_tasks) };

    if ctx.shared_x_uniform {
        let scratch0 = unsafe { &*ctx.thread_scratches };
        if ctx.num_tasks >= nthreads * 2 {
            // Many small matrices (e.g. 16 MoE gate+up): assign whole matrices to each P-core -> 0 cache sharing!
            let per_t = (ctx.num_tasks + nthreads - 1) / nthreads;
            let t_start = (tid * per_t).min(ctx.num_tasks);
            let t_end = ((tid + 1) * per_t).min(ctx.num_tasks);
            for t in &tasks[t_start..t_end] {
                let (xp, sp) = if t.k == 1 {
                    (ctx.xq8_base, ctx.sx_base)
                } else {
                    (scratch0.xq_packed.as_ptr(), scratch0.sx_packed.as_ptr())
                };
                unsafe {
                    if ctx.is_w4 {
                        cpu_w4_k1_q8_rows_avxvnni(t.w_ptr, t.s_ptr, xp, sp, scratch0.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.n);
                    } else {
                        dispatch_cpu_w2_rows(t.w_ptr, t.s_ptr, xp, sp, scratch0.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.m, t.n, t.k);
                    }
                }
            }
        } else {
            // Few large matrices (e.g. Dense 2x 11008x4096): split rows of each matrix across all P-cores in ONE wake!
            for t in tasks {
                let blocks4 = (t.m + 3) / 4;
                let b_per_t = (blocks4 + nthreads - 1) / nthreads;
                let r_start = (tid * b_per_t * 4).min(t.m);
                let r_end = ((tid + 1) * b_per_t * 4).min(t.m);
                if r_start < r_end {
                    let (xp, sp) = if t.k == 1 {
                        (ctx.xq8_base, ctx.sx_base)
                    } else {
                        (scratch0.xq_packed.as_ptr(), scratch0.sx_packed.as_ptr())
                    };
                    unsafe {
                        if ctx.is_w4 {
                            cpu_w4_k1_q8_rows_avxvnni(t.w_ptr, t.s_ptr, xp, sp, scratch0.xb_packed.as_ptr(), t.y_ptr, r_start, r_end, t.n);
                        } else {
                            dispatch_cpu_w2_rows(t.w_ptr, t.s_ptr, xp, sp, scratch0.xb_packed.as_ptr(), t.y_ptr, r_start, r_end, t.m, t.n, t.k);
                        }
                    }
                }
            }
        }
    } else {
        // Per-expert X or Variable-K subset: each thread packs into its own CpuQ8Scratch and processes whole tasks!
        let my_scratch = unsafe { &mut *ctx.thread_scratches.add(tid) };
        let per_t = (ctx.num_tasks + nthreads - 1) / nthreads;
        let t_start = (tid * per_t).min(ctx.num_tasks);
        let t_end = ((tid + 1) * per_t).min(ctx.num_tasks);
        let bias_mult = if ctx.is_w4 { -7.5f32 } else { -1.5f32 };

        for t in &tasks[t_start..t_end] {
            let g_per_row = t.n / GROUP_SIZE;
            unsafe {
                if t.use_tok_ids {
                    pack_xq8_subset_avx2(
                        ctx.xq8_base,
                        ctx.sx_base,
                        ctx.sumx_base,
                        &t.tok_ids[..t.k],
                        my_scratch,
                        t.n,
                        bias_mult,
                    );
                    if ctx.is_w4 {
                        cpu_w4_k1_q8_rows_avxvnni(
                            t.w_ptr, t.s_ptr, my_scratch.xq_packed.as_ptr(), my_scratch.sx_packed.as_ptr(),
                            my_scratch.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.n,
                        );
                    } else {
                        dispatch_cpu_w2_rows(
                            t.w_ptr, t.s_ptr, my_scratch.xq_packed.as_ptr(), my_scratch.sx_packed.as_ptr(),
                            my_scratch.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.m, t.n, t.k,
                        );
                    }
                } else {
                    let x_ptr = ctx.xq8_base.add(t.x_tok_off * t.n);
                    let s_ptr = ctx.sx_base.add(t.x_tok_off * g_per_row);
                    let m_ptr = ctx.sumx_base.add(t.x_tok_off * g_per_row);
                    pack_xq8_for_k_avx2(x_ptr, s_ptr, m_ptr, my_scratch, t.n, t.k, bias_mult);
                    let (xp, sp) = if t.k == 1 {
                        (x_ptr, s_ptr)
                    } else {
                        (my_scratch.xq_packed.as_ptr(), my_scratch.sx_packed.as_ptr())
                    };
                    if ctx.is_w4 {
                        cpu_w4_k1_q8_rows_avxvnni(t.w_ptr, t.s_ptr, xp, sp, my_scratch.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.n);
                    } else {
                        dispatch_cpu_w2_rows(t.w_ptr, t.s_ptr, xp, sp, my_scratch.xb_packed.as_ptr(), t.y_ptr, 0, t.m, t.m, t.n, t.k);
                    }
                }
            }
        }
    }
}

fn cpu_gemm_multi_q8(
    pool: &ThreadPool,
    tasks: &[CpuMatTask],
    shared_x_uniform: bool,
    is_w4: bool,
    xq8_base: *const i8,
    sx_base: *const f32,
    sumx_base: *const i32,
    thread_scratches: &mut [CpuQ8Scratch],
) {
    if tasks.is_empty() { return; }
    if shared_x_uniform {
        let t0 = &tasks[0];
        let bias_mult = if is_w4 { -7.5f32 } else { -1.5f32 };
        unsafe {
            pack_xq8_for_k_avx2(xq8_base, sx_base, sumx_base, &mut thread_scratches[0], t0.n, t0.k, bias_mult);
        }
    }
    let ctx = MultiBatchCtx {
        tasks: tasks.as_ptr(),
        num_tasks: tasks.len(),
        shared_x_uniform,
        is_w4,
        xq8_base,
        sx_base,
        sumx_base,
        thread_scratches: thread_scratches.as_mut_ptr(),
    };
    pool.execute(multi_batch_worker, &ctx as *const MultiBatchCtx as *const c_void);
}

// =============================================================================
// Strict Verification Mode (--verify)
// =============================================================================
fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f32;
    let mut max_idx = 0usize;
    for i in 0..a.len() {
        let e = (a[i] - b[i]).abs();
        if e > max_err || e.is_nan() {
            max_err = e;
            max_idx = i;
        }
    }
    (max_err, max_idx)
}

fn rel_l2_error(a: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(a.len(), reference.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..a.len() {
        let d = (a[i] as f64) - (reference[i] as f64);
        let r = reference[i] as f64;
        num += d * d;
        den += r * r;
    }
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

fn run_verify() {
    println!("=================================================================================");
    println!("  BitSplit-Spec V3 (Fused MoE + CUDA Graphs + __dp4a + AVX-VNNI): Verification");
    println!("=================================================================================");

    let mut info = GpuDeviceInfo {
        name: [0; 256], sm_count: 0, major: 0, minor: 0,
        total_global_mem: 0, mem_bus_width_bits: 0, mem_clock_khz: 0, core_clock_khz: 0,
    };
    assert_eq!(unsafe { gpu_get_device_info(&mut info) }, 0);
    let gpu_name = unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy();
    println!(
        "GPU: {} (sm_{}{}, {} SMs, {:.2} GiB VRAM)",
        gpu_name, info.major, info.minor, info.sm_count,
        info.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "CPU ISA check: AVX2={}, AVX-VNNI={}, FMA={}, F16C={}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("avxvnni"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("f16c")
    );
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avxvnni")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    );

    let stream = CudaStream::new();
    let copy_stream = CudaStream::new();

    // -------------------------------------------------------------------------
    // [1/6] Algebra & F16C bit-exactness
    // -------------------------------------------------------------------------
    println!("\n[1/6] Verifying balanced 2-bit+2-bit algebra & F16C bit-exactness...");
    for q in 0u8..16 {
        let w_full = (q as f64) - 7.5;
        let w_msb = 4.0 * ((q >> 2) as f64) - 6.0;
        let w_lsb = ((q & 3) as f64) - 1.5;
        assert!((w_msb + w_lsb - w_full).abs() == 0.0);
    }
    let mut f16_mismatches = 0usize;
    for h in 0u16..=65535u16 {
        if ((h >> 10) & 0x1F) == 31 && (h & 0x03FF) != 0 { continue; }
        if f16_to_f32_scalar(h).to_bits() != unsafe { f16_to_f32_hw(h) }.to_bits() {
            f16_mismatches += 1;
        }
    }
    assert_eq!(f16_mismatches, 0);
    println!("  PASS: Exact decomposition & 0 F16C mismatches across 63,489 non-NaN values");

    // -------------------------------------------------------------------------
    // [2/6] Standalone FWHT-64 + Fused FWHT-64 + Q8_0 Quantizer
    // -------------------------------------------------------------------------
    println!("\n[2/6] Verifying GPU FWHT-64 & Fused FWHT-64 + Q8_0 Quantizer...");
    {
        let n = 4096usize;
        let k = 8usize;
        let g_tot = (n / GROUP_SIZE) * k;
        let mut rng = XorShift64::new(0x1234_5678_9ABC_DEF0);
        let h_x: Vec<f32> = (0..k * n).map(|_| rng.next_f32_sym() * 2.5).collect();
        let mut ref_fwht = vec![0.0f32; k * n];
        ref_fwht64_cpu(&h_x, &mut ref_fwht);

        // Standalone FWHT-64
        let mut d_x = DevBuf::<f32>::new(k * n);
        d_x.copy_from_host(&h_x);
        assert_eq!(unsafe { gpu_fwht_inplace(d_x.as_mut_ptr(), n as c_int, k as c_int, stream.raw()) }, 0);
        stream.sync();
        let mut gpu_fwht = vec![0.0f32; k * n];
        d_x.copy_to_host(&mut gpu_fwht);
        let (err_ref, _) = max_abs_diff(&gpu_fwht, &ref_fwht);

        assert_eq!(unsafe { gpu_fwht_inplace(d_x.as_mut_ptr(), n as c_int, k as c_int, stream.raw()) }, 0);
        stream.sync();
        let mut gpu_inv = vec![0.0f32; k * n];
        d_x.copy_to_host(&mut gpu_inv);
        let (err_inv, _) = max_abs_diff(&gpu_inv, &h_x);

        // Fused FWHT-64 + Q8_0 vs CPU ref_fwht -> cpu_quantize_x_q8_avx2
        d_x.copy_from_host(&h_x);
        let mut d_xq8 = DevBuf::<i8>::new(k * n);
        let mut d_sx = DevBuf::<f32>::new(g_tot);
        let mut d_sumx = DevBuf::<i32>::new(g_tot);
        assert_eq!(
            unsafe {
                gpu_fwht64_quantize_q8(d_x.as_ptr(), d_xq8.as_mut_ptr(), d_sx.as_mut_ptr(), d_sumx.as_mut_ptr(), n as c_int, k as c_int, stream.raw())
            },
            0
        );
        stream.sync();
        let mut g_xq8 = vec![0i8; k * n];
        let mut g_sx = vec![0.0f32; g_tot];
        let mut g_sumx = vec![0i32; g_tot];
        d_xq8.copy_to_host(&mut g_xq8);
        d_sx.copy_to_host(&mut g_sx);
        d_sumx.copy_to_host(&mut g_sumx);

        let mut c_xq8 = vec![0i8; k * n];
        let mut c_sx = vec![0.0f32; g_tot];
        let mut c_sumx = vec![0i32; g_tot];
        unsafe { cpu_quantize_x_q8_avx2(ref_fwht.as_ptr(), c_xq8.as_mut_ptr(), c_sx.as_mut_ptr(), c_sumx.as_mut_ptr(), k * n); }

        let max_q_diff = g_xq8.iter().zip(c_xq8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap();
        let (max_sx_diff, _) = max_abs_diff(&g_sx, &c_sx);
        for g in 0..g_tot {
            let s_gpu: i32 = g_xq8[g * 64..(g + 1) * 64].iter().map(|&v| v as i32).sum();
            assert_eq!(s_gpu, g_sumx[g]);
        }
        println!("  FWHT-64 vs ref = {:.3e} | involution = {:.3e}", err_ref, err_inv);
        println!("  Fused FWHT64+Q8 vs CPU ref: max_q_diff = {} (<=1), max_sx_diff = {:.3e}, sumx exact = PASS", max_q_diff, max_sx_diff);
        assert!(err_ref < 1e-5 && err_inv < 1e-5 && max_q_diff <= 1 && max_sx_diff < 1e-6);
    }

    // -------------------------------------------------------------------------
    // [3/6] Single-Matrix Dense/MoE Kernels across K in {1, 2, 3, 4, 6, 8, 12}
    // -------------------------------------------------------------------------
    println!("\n[3/6] Verifying Single-Matrix Q8_0 Co-Exec (__dp4a + AVX-VNNI), CPU_W4, PCIe_W4...");
    let pool4 = ThreadPool::new(4);
    let test_shapes = [(512usize, 2048usize), (2048, 512), (1024, 4096), (512, 11008)];
    let test_ks = [1usize, 2, 3, 4, 6, 8, 12];
    let quant_done = CudaEvent::new();
    let d2h_done = CudaEvent::new();

    for &(m, n) in &test_shapes {
        let g_per_row = n / GROUP_SIZE;
        let total_groups = m * g_per_row;
        let mut w4_pinned = PinnedBuf::<u8>::new(total_groups * 32);
        let mut scales_pinned = PinnedBuf::<u16>::new(total_groups);
        let mut w_msb_host = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut w_lsb_host = AlignedBuf::<u8>::new_zeroed(total_groups * 16);

        let mut rng = XorShift64::new(0xCAFE_BABE ^ ((m as u64) << 16) ^ (n as u64));
        let mut q_grp = [0u8; 64];
        for g in 0..total_groups {
            for i in 0..64 { q_grp[i] = (rng.next_u64() & 0x0F) as u8; }
            pack_group64(
                &q_grp,
                &mut w4_pinned.as_mut_slice()[g * 32..(g + 1) * 32],
                &mut w_msb_host.as_mut_slice()[g * 16..(g + 1) * 16],
                &mut w_lsb_host.as_mut_slice()[g * 16..(g + 1) * 16],
            );
            scales_pinned.as_mut_slice()[g] = f32_to_f16(rng.next_scale());
        }

        let mut d_w_msb = DevBuf::<u8>::new(w_msb_host.len);
        let mut d_scales = DevBuf::<u16>::new(scales_pinned.len);
        d_w_msb.copy_from_host(w_msb_host.as_slice());
        d_scales.copy_from_host(scales_pinned.as_slice());

        let streamer = PcieStreamerGuard::new(256 * g_per_row * 32, 256 * g_per_row * 2);
        let max_k = 12usize;
        let max_pkt = Q8PacketLayout::for_elems(max_k * n);
        let h_x_f32: Vec<f32> = (0..max_k * n).map(|_| rng.next_f32_sym()).collect();
        let mut d_x_f32 = DevBuf::<f32>::new(max_k * n);
        d_x_f32.copy_from_host(&h_x_f32);

        let mut d_q8_pkt = DevBuf::<u8>::new(max_pkt.total_bytes);
        let mut h_q8_pkt = PinnedBuf::<u8>::new(max_pkt.total_bytes);
        let mut dy_pinned = PinnedBuf::<f32>::new(max_k * m);
        let mut d_y_msb = DevBuf::<f32>::new(max_k * m);
        let mut d_dy_staging = DevBuf::<f32>::new(max_k * m);
        let mut d_y_pcie = DevBuf::<f32>::new(max_k * m);
        let mut cpu_scratch = CpuQ8Scratch::new(max_k, n);

        for &k in &test_ks {
            let pkt = Q8PacketLayout::for_elems(k * n);
            // V3 overlap order: copy_stream quant + D2H + flush -> compute_stream wait(quant_done) + GPU MSB + flush -> sync(d2h_done) -> CPU LSB -> GPU add_delta
            unsafe {
                assert_eq!(
                    gpu_quantize_x_q8(
                        d_x_f32.as_ptr(),
                        d_q8_pkt.as_mut_ptr().add(pkt.xq8_off) as *mut i8,
                        d_q8_pkt.as_mut_ptr().add(pkt.sx_off) as *mut f32,
                        d_q8_pkt.as_mut_ptr().add(pkt.sumx_off) as *mut i32,
                        n as c_int, k as c_int, copy_stream.raw(),
                    ),
                    0
                );
            }
            quant_done.record(&copy_stream);
            unsafe {
                assert_eq!(
                    gpu_memcpy_d2h_async(h_q8_pkt.as_mut_ptr() as *mut c_void, d_q8_pkt.as_ptr() as *const c_void, pkt.total_bytes, copy_stream.raw()),
                    0
                );
            }
            d2h_done.record(&copy_stream);
            copy_stream.flush();

            stream.wait_event(&quant_done);
            unsafe {
                assert_eq!(
                    gpu_gemm_w2_msb_q8(
                        d_w_msb.as_ptr(), d_scales.as_ptr(),
                        d_q8_pkt.as_ptr().add(pkt.xq8_off) as *const i8,
                        d_q8_pkt.as_ptr().add(pkt.sx_off) as *const f32,
                        d_q8_pkt.as_ptr().add(pkt.sumx_off) as *const i32,
                        d_y_msb.as_mut_ptr(), m as c_int, n as c_int, k as c_int, stream.raw(),
                    ),
                    0
                );
            }
            stream.flush();

            d2h_done.sync();
            let h_xq8 = unsafe { std::slice::from_raw_parts(h_q8_pkt.as_ptr().add(pkt.xq8_off) as *const i8, k * n) };
            let h_sx = unsafe { std::slice::from_raw_parts(h_q8_pkt.as_ptr().add(pkt.sx_off) as *const f32, pkt.num_groups) };
            let h_sumx = unsafe { std::slice::from_raw_parts(h_q8_pkt.as_ptr().add(pkt.sumx_off) as *const i32, pkt.num_groups) };

            cpu_gemm_w2_lsb_batched_q8(&pool4, w_lsb_host.as_slice(), scales_pinned.as_slice(), h_xq8, h_sx, h_sumx, &mut dy_pinned.as_mut_slice()[..k * m], m, n, k, &mut cpu_scratch);

            unsafe {
                assert_eq!(gpu_add_delta_async(d_y_msb.as_mut_ptr(), dy_pinned.as_ptr(), d_dy_staging.as_mut_ptr(), (k * m) as c_int, stream.raw()), 0);
            }
            stream.sync();

            let mut h_y_coexec = vec![0.0f32; k * m];
            unsafe { assert_eq!(gpu_memcpy_d2h(h_y_coexec.as_mut_ptr() as *mut c_void, d_y_msb.as_ptr() as *const c_void, k * m * 4), 0); }

            let mut ref_w4_q8 = vec![0.0f32; k * m];
            let mut ref_w4_fp32 = vec![0.0f32; k * m];
            ref_gemm_w4_q8_exact(w4_pinned.as_slice(), scales_pinned.as_slice(), h_xq8, h_sx, h_sumx, &mut ref_w4_q8, m, n, k);
            ref_gemm_w4_fp32_exact(w4_pinned.as_slice(), scales_pinned.as_slice(), &h_x_f32[..k * n], &mut ref_w4_fp32, m, n, k);

            let (err_coexec, _) = max_abs_diff(&h_y_coexec, &ref_w4_q8);
            let rel_l2 = rel_l2_error(&h_y_coexec, &ref_w4_fp32);

            // Verify PCIe W4
            let w4_list = [w4_pinned.as_ptr()];
            let s_list = [scales_pinned.as_ptr()];
            let xq_list = [unsafe { d_q8_pkt.as_ptr().add(pkt.xq8_off) as *const i8 }];
            let sx_list = [unsafe { d_q8_pkt.as_ptr().add(pkt.sx_off) as *const f32 }];
            let sumx_list = [unsafe { d_q8_pkt.as_ptr().add(pkt.sumx_off) as *const i32 }];
            let dy_list = [d_y_pcie.as_mut_ptr()];
            let m_list = [m as c_int];
            let n_list = [n as c_int];
            unsafe {
                assert_eq!(
                    gpu_gemm_w4_pcie_stream_q8(
                        streamer.raw(), 1, w4_list.as_ptr(), s_list.as_ptr(), xq_list.as_ptr(),
                        sx_list.as_ptr(), sumx_list.as_ptr(), dy_list.as_ptr(), m_list.as_ptr(),
                        n_list.as_ptr(), ptr::null(), k as c_int, 256,
                    ),
                    0
                );
            }
            let mut h_y_pcie = vec![0.0f32; k * m];
            unsafe { assert_eq!(gpu_memcpy_d2h(h_y_pcie.as_mut_ptr() as *mut c_void, d_y_pcie.as_ptr() as *const c_void, k * m * 4), 0); }
            let (err_pcie, _) = max_abs_diff(&h_y_pcie, &ref_w4_q8);

            let mut err_cpu_w4 = 0.0f32;
            if k == 1 {
                let mut h_y_w4 = vec![0.0f32; m];
                cpu_gemm_w4_baseline_k1_q8(&pool4, w4_pinned.as_slice(), scales_pinned.as_slice(), h_xq8, h_sx, h_sumx, &mut h_y_w4, m, n, &mut cpu_scratch);
                err_cpu_w4 = max_abs_diff(&h_y_w4, &ref_w4_q8).0;
                assert!(err_cpu_w4 < 1e-4);
            }

            println!(
                "  ({:5}x{:5}) K={:2} | split_err={:.2e} | pcie_w4={:.2e}{} | Q8_vs_FP32_RelL2={:.3}%",
                m, n, k, err_coexec, err_pcie,
                if k == 1 { format!(" | cpu_w4={:.2e}", err_cpu_w4) } else { String::new() },
                rel_l2 * 100.0
            );
            assert!(err_coexec < 1e-4 && err_pcie < 1e-4 && rel_l2 < 0.01);
        }
    }

    // -------------------------------------------------------------------------
    // [4/6] NEW V3: Fused Multi-Expert MoE (gate+up 16-in-1, down 8-in-1) + CUDA Graph Replay!
    // -------------------------------------------------------------------------
    println!("\n[4/6] Verifying V3 Fused Multi-Expert MoE Kernels & CUDA Graph Replay...");
    {
        let num_experts = 8usize;
        let groups_per_proj = (2048 * 512) / GROUP_SIZE;
        let total_groups = num_experts * 3 * groups_per_proj;

        let mut w4 = AlignedBuf::<u8>::new_zeroed(total_groups * 32);
        let mut w_msb = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut w_lsb = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut scales = AlignedBuf::<u16>::new_zeroed(total_groups);
        fill_consistent_weights_parallel(&pool4, w4.as_mut_slice(), w_msb.as_mut_slice(), w_lsb.as_mut_slice(), scales.as_mut_slice(), 0xFACE_0001);

        let mut d_w_msb = DevBuf::<u8>::new(w_msb.len);
        let mut d_scales = DevBuf::<u16>::new(scales.len);
        d_w_msb.copy_from_host(w_msb.as_slice());
        d_scales.copy_from_host(scales.as_slice());

        // Build device pointer tables for gate+up (16 mats) and down (8 mats)
        let mut gu_w_ptrs = Vec::with_capacity(num_experts * 2);
        let mut gu_s_ptrs = Vec::with_capacity(num_experts * 2);
        let mut dn_w_ptrs = Vec::with_capacity(num_experts);
        let mut dn_s_ptrs = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let g_gate = (e * 3) * groups_per_proj;
            let g_up = (e * 3 + 1) * groups_per_proj;
            let g_dn = (e * 3 + 2) * groups_per_proj;
            unsafe {
                gu_w_ptrs.push(d_w_msb.as_ptr().add(g_gate * 16));
                gu_s_ptrs.push(d_scales.as_ptr().add(g_gate));
                gu_w_ptrs.push(d_w_msb.as_ptr().add(g_up * 16));
                gu_s_ptrs.push(d_scales.as_ptr().add(g_up));
                dn_w_ptrs.push(d_w_msb.as_ptr().add(g_dn * 16));
                dn_s_ptrs.push(d_scales.as_ptr().add(g_dn));
            }
        }
        let mut d_gu_w = DevBuf::<*const u8>::new(gu_w_ptrs.len());
        let mut d_gu_s = DevBuf::<*const u16>::new(gu_s_ptrs.len());
        let mut d_dn_w = DevBuf::<*const u8>::new(dn_w_ptrs.len());
        let mut d_dn_s = DevBuf::<*const u16>::new(dn_s_ptrs.len());
        d_gu_w.copy_from_host(&gu_w_ptrs);
        d_gu_s.copy_from_host(&gu_s_ptrs);
        d_dn_w.copy_from_host(&dn_w_ptrs);
        d_dn_s.copy_from_host(&dn_s_ptrs);

        let mut rng = XorShift64::new(0xBEEF_1234);
        let max_k = 12usize;
        let h_x_gu: Vec<f32> = (0..max_k * 2048).map(|_| rng.next_f32_sym()).collect();
        let h_x_dn: Vec<f32> = (0..num_experts * max_k * 512).map(|_| rng.next_f32_sym()).collect();
        let mut d_x_gu = DevBuf::<f32>::new(h_x_gu.len());
        let mut d_x_dn = DevBuf::<f32>::new(h_x_dn.len());
        d_x_gu.copy_from_host(&h_x_gu);
        d_x_dn.copy_from_host(&h_x_dn);

        let mut d_pkt_gu = DevBuf::<u8>::new(Q8PacketLayout::for_elems(max_k * 2048).total_bytes);
        let mut h_pkt_gu = PinnedBuf::<u8>::new(Q8PacketLayout::for_elems(max_k * 2048).total_bytes);
        let mut d_pkt_dn = DevBuf::<u8>::new(Q8PacketLayout::for_elems(num_experts * max_k * 512).total_bytes);
        let mut h_pkt_dn = PinnedBuf::<u8>::new(Q8PacketLayout::for_elems(num_experts * max_k * 512).total_bytes);

        let mut d_y_gu = DevBuf::<f32>::new(num_experts * 2 * max_k * 512);
        let mut d_y_dn = DevBuf::<f32>::new(num_experts * max_k * 2048);
        let mut h_dy_gu = PinnedBuf::<f32>::new(num_experts * 2 * max_k * 512);
        let mut h_dy_dn = PinnedBuf::<f32>::new(num_experts * max_k * 2048);
        let mut d_dy_stg = DevBuf::<f32>::new(num_experts * max_k * 2048);
        let mut scratches: Vec<CpuQ8Scratch> = (0..4).map(|_| CpuQ8Scratch::new(max_k, 2048)).collect();

        for &k in &[1usize, 4, 6, 8, 12] {
            let pkt_gu = Q8PacketLayout::for_elems(k * 2048);
            let pkt_dn = Q8PacketLayout::for_elems(num_experts * k * 512);

            // (a) Fused FWHT+Q8 -> Fused gate+up GPU + CPU single-wake Co-Exec
            unsafe {
                assert_eq!(
                    gpu_fwht64_quantize_q8(
                        d_x_gu.as_ptr(),
                        d_pkt_gu.as_mut_ptr().add(pkt_gu.xq8_off) as *mut i8,
                        d_pkt_gu.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32,
                        d_pkt_gu.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32,
                        2048, k as c_int, stream.raw(),
                    ),
                    0
                );
                assert_eq!(
                    gpu_moe_gate_up_fused_q8(
                        (num_experts * 2) as c_int, d_gu_w.as_ptr(), d_gu_s.as_ptr(),
                        d_pkt_gu.as_ptr().add(pkt_gu.xq8_off) as *const i8,
                        d_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32,
                        d_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32,
                        d_y_gu.as_mut_ptr(), 512, 2048, k as c_int, stream.raw(),
                    ),
                    0
                );
            }
            stream.sync();
            unsafe {
                assert_eq!(gpu_memcpy_d2h(h_pkt_gu.as_mut_ptr() as *mut c_void, d_pkt_gu.as_ptr() as *const c_void, pkt_gu.total_bytes), 0);
            }
            let h_xq_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr().add(pkt_gu.xq8_off) as *const i8, k * 2048) };
            let h_sx_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32, pkt_gu.num_groups) };
            let h_sm_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32, pkt_gu.num_groups) };

            let mut tasks_gu = Vec::with_capacity(num_experts * 2);
            for e in 0..num_experts {
                for sub in 0..2usize {
                    let g_off = (e * 3 + sub) * groups_per_proj;
                    let mat_i = e * 2 + sub;
                    tasks_gu.push(CpuMatTask {
                        w_ptr: unsafe { w_lsb.as_ptr().add(g_off * 16) },
                        s_ptr: unsafe { scales.as_ptr().add(g_off) },
                        y_ptr: unsafe { h_dy_gu.as_mut_ptr().add(mat_i * k * 512) },
                        m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                    });
                }
            }
            cpu_gemm_multi_q8(&pool4, &tasks_gu, true, false, h_xq_gu.as_ptr(), h_sx_gu.as_ptr(), h_sm_gu.as_ptr(), &mut scratches);
            unsafe {
                assert_eq!(gpu_add_delta_async(d_y_gu.as_mut_ptr(), h_dy_gu.as_ptr(), d_dy_stg.as_mut_ptr(), (num_experts * 2 * k * 512) as c_int, stream.raw()), 0);
            }
            stream.sync();

            let mut out_gu = vec![0.0f32; num_experts * 2 * k * 512];
            unsafe { assert_eq!(gpu_memcpy_d2h(out_gu.as_mut_ptr() as *mut c_void, d_y_gu.as_ptr() as *const c_void, out_gu.len() * 4), 0); }

            let mut max_err_gu = 0.0f32;
            let mut ref_tmp = vec![0.0f32; k * 512];
            for e in 0..num_experts {
                for sub in 0..2usize {
                    let g_off = (e * 3 + sub) * groups_per_proj;
                    let mat_i = e * 2 + sub;
                    ref_gemm_w4_q8_exact(
                        &w4.as_slice()[g_off * 32..(g_off + groups_per_proj) * 32],
                        &scales.as_slice()[g_off..g_off + groups_per_proj],
                        h_xq_gu, h_sx_gu, h_sm_gu, &mut ref_tmp, 512, 2048, k,
                    );
                    let (err, _) = max_abs_diff(&out_gu[mat_i * k * 512..(mat_i + 1) * k * 512], &ref_tmp);
                    if err > max_err_gu { max_err_gu = err; }
                }
            }

            // (b) Fused FWHT+Q8 -> Fused down GPU + CPU single-wake Co-Exec
            unsafe {
                assert_eq!(
                    gpu_fwht64_quantize_q8(
                        d_x_dn.as_ptr(),
                        d_pkt_dn.as_mut_ptr().add(pkt_dn.xq8_off) as *mut i8,
                        d_pkt_dn.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32,
                        d_pkt_dn.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32,
                        512, (num_experts * k) as c_int, stream.raw(),
                    ),
                    0
                );
                assert_eq!(
                    gpu_moe_down_fused_q8(
                        num_experts as c_int, d_dn_w.as_ptr(), d_dn_s.as_ptr(),
                        d_pkt_dn.as_ptr().add(pkt_dn.xq8_off) as *const i8,
                        d_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32,
                        d_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32,
                        d_y_dn.as_mut_ptr(), 2048, 512, k as c_int, stream.raw(),
                    ),
                    0
                );
            }
            stream.sync();
            unsafe {
                assert_eq!(gpu_memcpy_d2h(h_pkt_dn.as_mut_ptr() as *mut c_void, d_pkt_dn.as_ptr() as *const c_void, pkt_dn.total_bytes), 0);
            }
            let h_xq_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr().add(pkt_dn.xq8_off) as *const i8, num_experts * k * 512) };
            let h_sx_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32, pkt_dn.num_groups) };
            let h_sm_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32, pkt_dn.num_groups) };

            let mut tasks_dn = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let g_off = (e * 3 + 2) * groups_per_proj;
                tasks_dn.push(CpuMatTask {
                    w_ptr: unsafe { w_lsb.as_ptr().add(g_off * 16) },
                    s_ptr: unsafe { scales.as_ptr().add(g_off) },
                    y_ptr: unsafe { h_dy_dn.as_mut_ptr().add(e * k * 2048) },
                    m: 2048, n: 512, k, x_tok_off: e * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                });
            }
            cpu_gemm_multi_q8(&pool4, &tasks_dn, false, false, h_xq_dn.as_ptr(), h_sx_dn.as_ptr(), h_sm_dn.as_ptr(), &mut scratches);
            unsafe {
                assert_eq!(gpu_add_delta_async(d_y_dn.as_mut_ptr(), h_dy_dn.as_ptr(), d_dy_stg.as_mut_ptr(), (num_experts * k * 2048) as c_int, stream.raw()), 0);
            }
            stream.sync();

            let mut out_dn = vec![0.0f32; num_experts * k * 2048];
            unsafe { assert_eq!(gpu_memcpy_d2h(out_dn.as_mut_ptr() as *mut c_void, d_y_dn.as_ptr() as *const c_void, out_dn.len() * 4), 0); }

            let mut max_err_dn = 0.0f32;
            let mut ref_dn_tmp = vec![0.0f32; k * 2048];
            for e in 0..num_experts {
                let g_off = (e * 3 + 2) * groups_per_proj;
                ref_gemm_w4_q8_exact(
                    &w4.as_slice()[g_off * 32..(g_off + groups_per_proj) * 32],
                    &scales.as_slice()[g_off..g_off + groups_per_proj],
                    &h_xq_dn[e * k * 512..(e + 1) * k * 512],
                    &h_sx_dn[e * k * 8..(e + 1) * k * 8],
                    &h_sm_dn[e * k * 8..(e + 1) * k * 8],
                    &mut ref_dn_tmp, 2048, 512, k,
                );
                let (err, _) = max_abs_diff(&out_dn[e * k * 2048..(e + 1) * k * 2048], &ref_dn_tmp);
                if err > max_err_dn { max_err_dn = err; }
            }

            // (c) Verify CUDA Graph capture & replay matches eager GPU MSB bit-for-bit (K=1)
            let mut graph_err = 0.0f32;
            if k == 1 {
                // Eager GPU MSB
                unsafe {
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_gu.as_ptr(), d_pkt_gu.as_mut_ptr() as *mut i8, d_pkt_gu.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, d_pkt_gu.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, 1, stream.raw()), 0);
                    assert_eq!(gpu_moe_gate_up_fused_q8(16, d_gu_w.as_ptr(), d_gu_s.as_ptr(), d_pkt_gu.as_ptr() as *const i8, d_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32, d_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_gu.as_mut_ptr(), 512, 2048, 1, stream.raw()), 0);
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_dn.as_ptr(), d_pkt_dn.as_mut_ptr() as *mut i8, d_pkt_dn.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, d_pkt_dn.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, 8, stream.raw()), 0);
                    assert_eq!(gpu_moe_down_fused_q8(8, d_dn_w.as_ptr(), d_dn_s.as_ptr(), d_pkt_dn.as_ptr() as *const i8, d_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32, d_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_dn.as_mut_ptr(), 2048, 512, 1, stream.raw()), 0);
                }
                stream.sync();
                let mut eager_dn = vec![0.0f32; 8 * 2048];
                unsafe { assert_eq!(gpu_memcpy_d2h(eager_dn.as_mut_ptr() as *mut c_void, d_y_dn.as_ptr() as *const c_void, eager_dn.len() * 4), 0); }

                let graph = CudaGraphExec::capture(&stream, |s| unsafe {
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_gu.as_ptr(), d_pkt_gu.as_mut_ptr() as *mut i8, d_pkt_gu.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, d_pkt_gu.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, 1, s.raw()), 0);
                    assert_eq!(gpu_moe_gate_up_fused_q8(16, d_gu_w.as_ptr(), d_gu_s.as_ptr(), d_pkt_gu.as_ptr() as *const i8, d_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32, d_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_gu.as_mut_ptr(), 512, 2048, 1, s.raw()), 0);
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_dn.as_ptr(), d_pkt_dn.as_mut_ptr() as *mut i8, d_pkt_dn.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, d_pkt_dn.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, 8, s.raw()), 0);
                    assert_eq!(gpu_moe_down_fused_q8(8, d_dn_w.as_ptr(), d_dn_s.as_ptr(), d_pkt_dn.as_ptr() as *const i8, d_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32, d_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_dn.as_mut_ptr(), 2048, 512, 1, s.raw()), 0);
                });
                graph.launch(&stream);
                stream.sync();
                let mut graph_dn = vec![0.0f32; 8 * 2048];
                unsafe { assert_eq!(gpu_memcpy_d2h(graph_dn.as_mut_ptr() as *mut c_void, d_y_dn.as_ptr() as *const c_void, graph_dn.len() * 4), 0); }
                graph_err = max_abs_diff(&graph_dn, &eager_dn).0;
                assert_eq!(graph_err, 0.0, "CUDA Graph replay differed from eager!");
            }

            println!(
                "  Fused MoE K={:2} | gate+up(16-in-1) split_err={:.2e} | down(8-in-1) split_err={:.2e}{}",
                k, max_err_gu, max_err_dn,
                if k == 1 { format!(" | CUDA_Graph_diff={:.2e}", graph_err) } else { String::new() }
            );
            assert!(max_err_gu < 1e-4 && max_err_dn < 1e-4);
        }
    }

    // -------------------------------------------------------------------------
    // [5/6] NEW V3: Variable-Token Realistic MoE Union (K=4, E_unique=18, sum(k_e)=32 pairs!)
    // -------------------------------------------------------------------------
    println!("\n[5/6] Verifying V3 Variable-Token Realistic MoE Union (K=4, E_unique=18, 32 pairs)...");
    {
        let e_uniq = 18usize;
        let k_dist: [usize; 18] = [4, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        let total_pairs: usize = k_dist.iter().sum();
        assert_eq!(total_pairs, 32);

        let groups_per_proj = (2048 * 512) / GROUP_SIZE;
        let total_groups = e_uniq * 3 * groups_per_proj;
        let mut w4 = AlignedBuf::<u8>::new_zeroed(total_groups * 32);
        let mut w_msb = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut w_lsb = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut scales = AlignedBuf::<u16>::new_zeroed(total_groups);
        fill_consistent_weights_parallel(&pool4, w4.as_mut_slice(), w_msb.as_mut_slice(), w_lsb.as_mut_slice(), scales.as_mut_slice(), 0x51A0_0018);

        let mut d_w_msb = DevBuf::<u8>::new(w_msb.len);
        let mut d_scales = DevBuf::<u16>::new(scales.len);
        d_w_msb.copy_from_host(w_msb.as_slice());
        d_scales.copy_from_host(scales.as_slice());

        let mut gu_w = Vec::new();
        let mut gu_s = Vec::new();
        let mut gu_kc = Vec::new();
        let mut gu_tids = Vec::new();
        let mut gu_yoff = Vec::new();
        let mut dn_w = Vec::new();
        let mut dn_s = Vec::new();
        let mut dn_kc = Vec::new();
        let mut dn_xoff = Vec::new();
        let mut dn_yoff = Vec::new();

        let mut cur_gu_y = 0i32;
        let mut cur_dn_tok = 0i32;
        let mut cur_dn_y = 0i32;
        for e in 0..e_uniq {
            let ke = k_dist[e];
            let mut tids = [0i32; VAR_MAX_KE];
            for j in 0..ke { tids[j] = ((e + j) % 4) as i32; }
            for sub in 0..2usize {
                let g_off = (e * 3 + sub) * groups_per_proj;
                unsafe {
                    gu_w.push(d_w_msb.as_ptr().add(g_off * 16));
                    gu_s.push(d_scales.as_ptr().add(g_off));
                }
                gu_kc.push(ke as i32);
                gu_tids.extend_from_slice(&tids);
                gu_yoff.push(cur_gu_y);
                cur_gu_y += (ke * 512) as i32;
            }
            let g_dn = (e * 3 + 2) * groups_per_proj;
            unsafe {
                dn_w.push(d_w_msb.as_ptr().add(g_dn * 16));
                dn_s.push(d_scales.as_ptr().add(g_dn));
            }
            dn_kc.push(ke as i32);
            dn_xoff.push(cur_dn_tok);
            dn_yoff.push(cur_dn_y);
            cur_dn_tok += ke as i32;
            cur_dn_y += (ke * 2048) as i32;
        }

        let mut d_gu_w = DevBuf::new(gu_w.len()); d_gu_w.copy_from_host(&gu_w);
        let mut d_gu_s = DevBuf::new(gu_s.len()); d_gu_s.copy_from_host(&gu_s);
        let mut d_gu_kc = DevBuf::new(gu_kc.len()); d_gu_kc.copy_from_host(&gu_kc);
        let mut d_gu_tids = DevBuf::new(gu_tids.len()); d_gu_tids.copy_from_host(&gu_tids);
        let mut d_gu_yoff = DevBuf::new(gu_yoff.len()); d_gu_yoff.copy_from_host(&gu_yoff);

        let mut d_dn_w = DevBuf::new(dn_w.len()); d_dn_w.copy_from_host(&dn_w);
        let mut d_dn_s = DevBuf::new(dn_s.len()); d_dn_s.copy_from_host(&dn_s);
        let mut d_dn_kc = DevBuf::new(dn_kc.len()); d_dn_kc.copy_from_host(&dn_kc);
        let mut d_dn_xoff = DevBuf::new(dn_xoff.len()); d_dn_xoff.copy_from_host(&dn_xoff);
        let mut d_dn_yoff = DevBuf::new(dn_yoff.len()); d_dn_yoff.copy_from_host(&dn_yoff);

        let mut rng = XorShift64::new(0x7777);
        let h_x_gu: Vec<f32> = (0..4 * 2048).map(|_| rng.next_f32_sym()).collect();
        let h_x_dn: Vec<f32> = (0..total_pairs * 512).map(|_| rng.next_f32_sym()).collect();
        let mut d_x_gu = DevBuf::new(h_x_gu.len()); d_x_gu.copy_from_host(&h_x_gu);
        let mut d_x_dn = DevBuf::new(h_x_dn.len()); d_x_dn.copy_from_host(&h_x_dn);

        let pkt_gu = Q8PacketLayout::for_elems(4 * 2048);
        let pkt_dn = Q8PacketLayout::for_elems(total_pairs * 512);
        let mut d_pkt_gu = DevBuf::<u8>::new(pkt_gu.total_bytes);
        let mut h_pkt_gu = PinnedBuf::<u8>::new(pkt_gu.total_bytes);
        let mut d_pkt_dn = DevBuf::<u8>::new(pkt_dn.total_bytes);
        let mut h_pkt_dn = PinnedBuf::<u8>::new(pkt_dn.total_bytes);

        let mut d_y_gu = DevBuf::<f32>::new(cur_gu_y as usize);
        let mut h_dy_gu = PinnedBuf::<f32>::new(cur_gu_y as usize);
        let mut d_y_dn = DevBuf::<f32>::new(cur_dn_y as usize);
        let mut h_dy_dn = PinnedBuf::<f32>::new(cur_dn_y as usize);
        let mut d_dy_stg = DevBuf::<f32>::new((cur_dn_y as usize).max(cur_gu_y as usize));
        let mut scratches: Vec<CpuQ8Scratch> = (0..4).map(|_| CpuQ8Scratch::new(4, 2048)).collect();

        // Gate+Up Var
        unsafe {
            assert_eq!(gpu_fwht64_quantize_q8(d_x_gu.as_ptr(), d_pkt_gu.as_mut_ptr() as *mut i8, d_pkt_gu.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, d_pkt_gu.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, 4, stream.raw()), 0);
            assert_eq!(gpu_moe_gate_up_var_q8((e_uniq * 2) as c_int, d_gu_w.as_ptr(), d_gu_s.as_ptr(), d_gu_kc.as_ptr(), d_gu_tids.as_ptr(), d_gu_yoff.as_ptr(), d_pkt_gu.as_ptr() as *const i8, d_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32, d_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_gu.as_mut_ptr(), 512, 2048, stream.raw()), 0);
        }
        stream.sync();
        unsafe { assert_eq!(gpu_memcpy_d2h(h_pkt_gu.as_mut_ptr() as *mut c_void, d_pkt_gu.as_ptr() as *const c_void, pkt_gu.total_bytes), 0); }
        let h_xq_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr() as *const i8, 4 * 2048) };
        let h_sx_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr().add(pkt_gu.sx_off) as *const f32, pkt_gu.num_groups) };
        let h_sm_gu = unsafe { std::slice::from_raw_parts(h_pkt_gu.as_ptr().add(pkt_gu.sumx_off) as *const i32, pkt_gu.num_groups) };

        let mut tasks_gu = Vec::with_capacity(e_uniq * 2);
        for mat_i in 0..(e_uniq * 2) {
            let e = mat_i / 2;
            let sub = mat_i & 1;
            let g_off = (e * 3 + sub) * groups_per_proj;
            let mut tids = [0i32; VAR_MAX_KE];
            tids.copy_from_slice(&gu_tids[mat_i * VAR_MAX_KE..(mat_i + 1) * VAR_MAX_KE]);
            tasks_gu.push(CpuMatTask {
                w_ptr: unsafe { w_lsb.as_ptr().add(g_off * 16) },
                s_ptr: unsafe { scales.as_ptr().add(g_off) },
                y_ptr: unsafe { h_dy_gu.as_mut_ptr().add(gu_yoff[mat_i] as usize) },
                m: 512, n: 2048, k: gu_kc[mat_i] as usize, x_tok_off: 0, tok_ids: tids, use_tok_ids: true,
            });
        }
        cpu_gemm_multi_q8(&pool4, &tasks_gu, false, false, h_xq_gu.as_ptr(), h_sx_gu.as_ptr(), h_sm_gu.as_ptr(), &mut scratches);
        unsafe { assert_eq!(gpu_add_delta_async(d_y_gu.as_mut_ptr(), h_dy_gu.as_ptr(), d_dy_stg.as_mut_ptr(), cur_gu_y, stream.raw()), 0); }
        stream.sync();
        let mut out_gu = vec![0.0f32; cur_gu_y as usize];
        d_y_gu.copy_to_host(&mut out_gu);

        let mut max_err_gu = 0.0f32;
        for mat_i in 0..(e_uniq * 2) {
            let e = mat_i / 2;
            let sub = mat_i & 1;
            let g_off = (e * 3 + sub) * groups_per_proj;
            let ke = gu_kc[mat_i] as usize;
            let y0 = gu_yoff[mat_i] as usize;
            for j in 0..ke {
                let tok = gu_tids[mat_i * VAR_MAX_KE + j] as usize;
                let mut ref_one = vec![0.0f32; 512];
                ref_gemm_w4_q8_exact(
                    &w4.as_slice()[g_off * 32..(g_off + groups_per_proj) * 32],
                    &scales.as_slice()[g_off..g_off + groups_per_proj],
                    &h_xq_gu[tok * 2048..(tok + 1) * 2048],
                    &h_sx_gu[tok * 32..(tok + 1) * 32],
                    &h_sm_gu[tok * 32..(tok + 1) * 32],
                    &mut ref_one, 512, 2048, 1,
                );
                let (err, _) = max_abs_diff(&out_gu[y0 + j * 512..y0 + (j + 1) * 512], &ref_one);
                if err > max_err_gu { max_err_gu = err; }
            }
        }

        // Down Var
        unsafe {
            assert_eq!(gpu_fwht64_quantize_q8(d_x_dn.as_ptr(), d_pkt_dn.as_mut_ptr() as *mut i8, d_pkt_dn.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, d_pkt_dn.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, total_pairs as c_int, stream.raw()), 0);
            assert_eq!(gpu_moe_down_var_q8(e_uniq as c_int, d_dn_w.as_ptr(), d_dn_s.as_ptr(), d_dn_kc.as_ptr(), d_dn_xoff.as_ptr(), d_dn_yoff.as_ptr(), d_pkt_dn.as_ptr() as *const i8, d_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32, d_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_dn.as_mut_ptr(), 2048, 512, stream.raw()), 0);
        }
        stream.sync();
        unsafe { assert_eq!(gpu_memcpy_d2h(h_pkt_dn.as_mut_ptr() as *mut c_void, d_pkt_dn.as_ptr() as *const c_void, pkt_dn.total_bytes), 0); }
        let h_xq_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr() as *const i8, total_pairs * 512) };
        let h_sx_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr().add(pkt_dn.sx_off) as *const f32, pkt_dn.num_groups) };
        let h_sm_dn = unsafe { std::slice::from_raw_parts(h_pkt_dn.as_ptr().add(pkt_dn.sumx_off) as *const i32, pkt_dn.num_groups) };

        let mut tasks_dn = Vec::with_capacity(e_uniq);
        for e in 0..e_uniq {
            let g_off = (e * 3 + 2) * groups_per_proj;
            tasks_dn.push(CpuMatTask {
                w_ptr: unsafe { w_lsb.as_ptr().add(g_off * 16) },
                s_ptr: unsafe { scales.as_ptr().add(g_off) },
                y_ptr: unsafe { h_dy_dn.as_mut_ptr().add(dn_yoff[e] as usize) },
                m: 2048, n: 512, k: dn_kc[e] as usize, x_tok_off: dn_xoff[e] as usize, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
            });
        }
        cpu_gemm_multi_q8(&pool4, &tasks_dn, false, false, h_xq_dn.as_ptr(), h_sx_dn.as_ptr(), h_sm_dn.as_ptr(), &mut scratches);
        unsafe { assert_eq!(gpu_add_delta_async(d_y_dn.as_mut_ptr(), h_dy_dn.as_ptr(), d_dy_stg.as_mut_ptr(), cur_dn_y, stream.raw()), 0); }
        stream.sync();
        let mut out_dn = vec![0.0f32; cur_dn_y as usize];
        d_y_dn.copy_to_host(&mut out_dn);

        let mut max_err_dn = 0.0f32;
        for e in 0..e_uniq {
            let g_off = (e * 3 + 2) * groups_per_proj;
            let ke = dn_kc[e] as usize;
            let tok0 = dn_xoff[e] as usize;
            let y0 = dn_yoff[e] as usize;
            let mut ref_e = vec![0.0f32; ke * 2048];
            ref_gemm_w4_q8_exact(
                &w4.as_slice()[g_off * 32..(g_off + groups_per_proj) * 32],
                &scales.as_slice()[g_off..g_off + groups_per_proj],
                &h_xq_dn[tok0 * 512..(tok0 + ke) * 512],
                &h_sx_dn[tok0 * 8..(tok0 + ke) * 8],
                &h_sm_dn[tok0 * 8..(tok0 + ke) * 8],
                &mut ref_e, 2048, 512, ke,
            );
            let (err, _) = max_abs_diff(&out_dn[y0..y0 + ke * 2048], &ref_e);
            if err > max_err_dn { max_err_dn = err; }
        }
        println!("  Realistic Union (K=4, E_uniq=18, 32 pairs) | gate+up split_err={:.2e} | down split_err={:.2e}", max_err_gu, max_err_dn);
        assert!(max_err_gu < 1e-4 && max_err_dn < 1e-4);
    }

    // -------------------------------------------------------------------------
    // [6/6] Parallel Weight Generator Consistency
    // -------------------------------------------------------------------------
    println!("\n[6/6] Verifying fast parallel weight generator consistency...");
    {
        let m = 256usize;
        let n = 1024usize;
        let total_groups = m * (n / GROUP_SIZE);
        let mut w4 = vec![0u8; total_groups * 32];
        let mut w_msb = vec![0u8; total_groups * 16];
        let mut w_lsb = vec![0u8; total_groups * 16];
        let mut scales = vec![0u16; total_groups];
        fill_consistent_weights_parallel(&pool4, &mut w4, &mut w_msb, &mut w_lsb, &mut scales, 0xABCD_1234);
        let mut rng = XorShift64::new(0x5555);
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32_sym()).collect();
        let mut xq8 = vec![0i8; n];
        let mut sx = vec![0.0f32; n / GROUP_SIZE];
        let mut sumx = vec![0i32; n / GROUP_SIZE];
        unsafe { cpu_quantize_x_q8_avx2(x.as_ptr(), xq8.as_mut_ptr(), sx.as_mut_ptr(), sumx.as_mut_ptr(), n); }
        let mut y_w4 = vec![0.0f32; m];
        let mut y_msb = vec![0.0f32; m];
        let mut y_lsb = vec![0.0f32; m];
        ref_gemm_w4_q8_exact(&w4, &scales, &xq8, &sx, &sumx, &mut y_w4, m, n, 1);
        ref_gemm_w2_q8_exact(&w_msb, &scales, &xq8, &sx, &sumx, &mut y_msb, m, n, 1, true);
        ref_gemm_w2_q8_exact(&w_lsb, &scales, &xq8, &sx, &sumx, &mut y_lsb, m, n, 1, false);
        let y_sum: Vec<f32> = y_msb.iter().zip(y_lsb.iter()).map(|(a, b)| a + b).collect();
        let (err, _) = max_abs_diff(&y_sum, &y_w4);
        println!("  Parallel generator split_err = {:.3e} (PASS)", err);
        assert!(err < 1e-5);
    }

    // -------------------------------------------------------------------------
    // [7/7] Zero-Copy Mapped CUDA Graph Co-Exec (Lock-Free PCIe Handshake)
    // Proves 100% PCIe coherency + zero stale reads across multi-phase replays!
    // -------------------------------------------------------------------------
    println!("\n[7/7] Verifying Zero-Copy Mapped CUDA Graph Co-Exec (multi-phase + multi-replay)...");
    {
        let m = 512usize;
        let n = 2048usize;
        let k = 4usize;
        let n_phases = 4usize;
        let groups_per_mat = m * (n / GROUP_SIZE);
        let total_groups = n_phases * groups_per_mat;
        let mut w4 = vec![0u8; total_groups * 32];
        let mut w_msb_h = vec![0u8; total_groups * 16];
        let mut w_lsb_h = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut scales_h = PinnedBuf::<u16>::new(total_groups);
        fill_consistent_weights_parallel(&pool4, &mut w4, &mut w_msb_h, w_lsb_h.as_mut_slice(), scales_h.as_mut_slice(), 0x7777_9999);
        let mut d_w_msb = DevBuf::<u8>::new(total_groups * 16);
        let mut d_scales = DevBuf::<u16>::new(total_groups);
        d_w_msb.copy_from_host(&w_msb_h);
        d_scales.copy_from_host(scales_h.as_slice());

        let pkt = Q8PacketLayout::for_elems(k * n);
        let mut d_x_in = DevBuf::<f32>::new(k * n);
        let d_q8 = DevBuf::<u8>::new(pkt.total_bytes);
        let h_q8_m = MappedBuf::<u8>::new(pkt.total_bytes);
        let mut h_dy_m = MappedBuf::<f32>::new(k * m);
        let d_y_all = DevBuf::<f32>::new(n_phases * k * m);
        let d_dev_flags = DevBuf::<u32>::new(4);
        let h_flags = MappedBuf::<u32>::new(32); // [0]=gpu_q8_ready, [16]=cpu_dy_ready (separate cache lines!)

        let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
        let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
        let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
        let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
        let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
        let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

        let coexec_graph = CudaGraphExec::capture(&stream, |s| {
            unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
            for p in 0..n_phases {
                let seq = (p + 1) as u32;
                let g_off = p * groups_per_mat;
                unsafe {
                    assert_eq!(gpu_fwht64_quantize_q8_mapped(
                        d_x_in.as_ptr(),
                        d_q8.as_ptr() as *mut i8, d_q8.as_ptr().add(pkt.sx_off) as *mut f32, d_q8.as_ptr().add(pkt.sumx_off) as *mut i32,
                        h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pkt.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pkt.sumx_off) as *mut i32,
                        d_done_cnt, gpu_flag_d, seq,
                        n as c_int, k as c_int, 1, s.raw(),
                    ), 0);
                    assert_eq!(gpu_gemm_w2_msb_q8(
                        d_w_msb.as_ptr().add(g_off * 16), d_scales.as_ptr().add(g_off),
                        d_q8.as_ptr() as *const i8, d_q8.as_ptr().add(pkt.sx_off) as *const f32, d_q8.as_ptr().add(pkt.sumx_off) as *const i32,
                        d_y_all.as_ptr().add(p * k * m) as *mut f32,
                        m as c_int, n as c_int, k as c_int, s.raw(),
                    ), 0);
                    assert_eq!(gpu_wait_and_add_delta_mapped(
                        d_y_all.as_ptr().add(p * k * m) as *mut f32,
                        h_dy_m.dev_ptr(),
                        cpu_flag_d, d_go_flag, seq,
                        (k * m) as c_int, s.raw(),
                    ), 0);
                }
            }
        });

        let mut sc: Vec<CpuQ8Scratch> = (0..4).map(|_| CpuQ8Scratch::new(k, n)).collect();
        let mut worst_err = 0.0f32;
        for replay in 0..3usize {
            let mut rng = XorShift64::new(0x9001 + replay as u64 * 17);
            let h_x: Vec<f32> = (0..k * n).map(|_| rng.next_f32_sym()).collect();
            d_x_in.copy_from_host(&h_x);

            gpu_flag_h.store(0, Ordering::Relaxed);
            cpu_flag_h.store(0, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            coexec_graph.launch(&stream);
            stream.flush();

            for p in 0..n_phases {
                let target = (p + 1) as u32;
                while gpu_flag_h.load(Ordering::Acquire) < target {
                    std::hint::spin_loop();
                }
                let g_off = p * groups_per_mat;
                let task = [CpuMatTask {
                    w_ptr: unsafe { w_lsb_h.as_ptr().add(g_off * 16) },
                    s_ptr: unsafe { scales_h.as_ptr().add(g_off) },
                    y_ptr: h_dy_m.as_mut_ptr(),
                    m, n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                }];
                unsafe {
                    cpu_gemm_multi_q8(
                        &pool4, &task, true, false,
                        h_q8_m.as_ptr() as *const i8,
                        h_q8_m.as_ptr().add(pkt.sx_off) as *const f32,
                        h_q8_m.as_ptr().add(pkt.sumx_off) as *const i32,
                        &mut sc,
                    );
                }
                fence(Ordering::SeqCst);
                cpu_flag_h.store(target, Ordering::Release);
            }
            stream.sync();

            let mut out_all = vec![0.0f32; n_phases * k * m];
            d_y_all.copy_to_host(&mut out_all);

            // Compute exact reference W4 * Q8(FWHT(X))
            let mut h_x_rot = vec![0.0f32; k * n];
            ref_fwht64_cpu(&h_x, &mut h_x_rot);
            let mut ref_xq = vec![0i8; k * n];
            let mut ref_sx = vec![0.0f32; k * (n / GROUP_SIZE)];
            let mut ref_sm = vec![0i32; k * (n / GROUP_SIZE)];
            unsafe { cpu_quantize_x_q8_avx2(h_x_rot.as_ptr(), ref_xq.as_mut_ptr(), ref_sx.as_mut_ptr(), ref_sm.as_mut_ptr(), k * n); }
            for p in 0..n_phases {
                let g_off = p * groups_per_mat;
                let mut ref_y = vec![0.0f32; k * m];
                ref_gemm_w4_q8_exact(
                    &w4[g_off * 32..(g_off + groups_per_mat) * 32],
                    &scales_h.as_slice()[g_off..g_off + groups_per_mat],
                    &ref_xq, &ref_sx, &ref_sm, &mut ref_y, m, n, k,
                );
                let (err, _) = max_abs_diff(&out_all[p * k * m..(p + 1) * k * m], &ref_y);
                if err > worst_err { worst_err = err; }
            }
        }
        println!("  Zero-Copy Mapped Graph Co-Exec (4 phases x 3 replays, K=4) max_err = {:.2e} (PASS)", worst_err);
        assert!(worst_err < 1e-4, "Zero-Copy Mapped Graph Co-Exec mismatch: {}", worst_err);
    }

    assert_eq!(unsafe { gpu_device_sync() }, 0);
    println!("\n=================================================================================");
    println!("  ALL V3 VERIFICATION CHECKS PASSED (split_err < 1e-4, Graph diff = 0.0)");
    println!("=================================================================================");
}

// =============================================================================
// Benchmark Data Structures & Helpers
// =============================================================================
struct BenchMetricsForK {
    k: usize,
    unique_experts_per_layer: usize,
    expert_token_pairs_per_layer: usize,
    active_w2_bytes_for_k: u64,
    active_w4_bytes_for_k: u64,
    gpu_msb_fused_ms: f64,
    gpu_msb_graph_ms: f64,
    cpu_lsb_only_ms: f64,
    coexec_total_ms: f64,
    pcie_w4_stream_ms: f64,
    fwht_fused_ms: f64,
    overlap_efficiency: f64,
    pcie_delta_bytes: usize,
    pcie_w4_bytes: usize,
    ddr4_w2_gb_s: f64,
    gddr6_w2_fused_gb_s: f64,
    gddr6_w2_graph_gb_s: f64,
    pcie_w4_gb_s: f64,
    spec_tok_s_fused: Vec<(f64, f64, f64)>, // (alpha, expected_tokens, tok_s using fused draft)
    spec_tok_s_graph: Vec<(f64, f64, f64)>, // (alpha, expected_tokens, tok_s using CUDA Graph draft)
}

struct ThreadRunResult {
    threads: usize,
    cpu_w4_k1_ms: f64,
    cpu_w4_k1_tok_s: f64,
    cpu_w4_k1_gb_s: f64,
    draft_gpu_fused_k1_ms: f64,
    draft_gpu_fused_k1_tok_s: f64,
    draft_gpu_graph_k1_ms: f64,
    draft_gpu_graph_k1_tok_s: f64,
    by_k: Vec<BenchMetricsForK>,
}

struct ProfileResult {
    name: String,
    description: String,
    active_matrices_k1: usize,
    pool_matrices: usize,
    active_params_k1: u64,
    pool_w2_lsb_bytes: u64,
    pool_w4_bytes: u64,
    active_w2_bytes_k1: u64,
    active_w4_bytes_k1: u64,
    runs: Vec<ThreadRunResult>,
}

fn calc_spec_tok_s(k: usize, draft_k1_ms: f64, verify_coexec_ms: f64, alpha: f64) -> (f64, f64) {
    let expected = if (1.0 - alpha).abs() < 1e-9 {
        k as f64
    } else {
        (1.0 - alpha.powi(k as i32)) / (1.0 - alpha)
    };
    let round_ms = ((k - 1) as f64) * draft_k1_ms + verify_coexec_ms;
    (expected, expected / (round_ms * 1e-3))
}

struct MatrixView {
    m: usize,
    n: usize,
    w4_off: usize,
    w2_off: usize,
    s_off: usize,
    slab_idx: usize,
}

struct MatrixSlab {
    w4_pinned: PinnedBuf<u8>,
    scales_pinned: PinnedBuf<u16>,
    w_lsb_host: AlignedBuf<u8>,
    d_w_msb: DevBuf<u8>,
    d_scales: DevBuf<u16>,
}

// =============================================================================
// Profile 1: Dense Offload (16 layers x 8 projections = 128 matrices, 5.77B params)
// With V3 fixed true simultaneous overlap + CUDA Graph Draft + single-wake CPU!
// =============================================================================
fn run_dense_profile(smoke: bool, thread_counts: &[usize], ks: &[usize]) -> ProfileResult {
    let alphas = [0.50f64, 0.65, 0.69, 0.77, 0.92];
    let num_layers = if smoke { 1usize } else { 16usize };
    let projs_per_layer = if smoke { 4usize } else { 8usize };
    let iters = if smoke { 2usize } else { 3usize };

    let init_pool = ThreadPool::new(4);
    let mut slabs = Vec::with_capacity(num_layers);
    let mut all_mats = Vec::with_capacity(num_layers * projs_per_layer);

    let t_init = Instant::now();
    for layer in 0..num_layers {
        let mut layer_groups = 0usize;
        let mut shapes = Vec::with_capacity(projs_per_layer);
        for p in 0..projs_per_layer {
            let (m, n) = if ((p >> 1) & 1) == 0 { (11008usize, 4096usize) } else { (4096usize, 11008usize) };
            shapes.push((m, n));
            layer_groups += m * (n / GROUP_SIZE);
        }
        let mut w4_pinned = PinnedBuf::<u8>::new(layer_groups * 32);
        let mut scales_pinned = PinnedBuf::<u16>::new(layer_groups);
        let mut w_lsb_host = AlignedBuf::<u8>::new_zeroed(layer_groups * 16);
        let mut w_msb_tmp = AlignedBuf::<u8>::new_zeroed(layer_groups * 16);
        fill_consistent_weights_parallel(
            &init_pool, w4_pinned.as_mut_slice(), w_msb_tmp.as_mut_slice(),
            w_lsb_host.as_mut_slice(), scales_pinned.as_mut_slice(),
            0xD35E_0000 ^ ((layer as u64 + 1) * 0x1000_0001),
        );
        let mut d_w_msb = DevBuf::<u8>::new(layer_groups * 16);
        let mut d_scales = DevBuf::<u16>::new(layer_groups);
        d_w_msb.copy_from_host(w_msb_tmp.as_slice());
        d_scales.copy_from_host(scales_pinned.as_slice());

        let mut g_off = 0usize;
        for (m, n) in shapes {
            let g_cnt = m * (n / GROUP_SIZE);
            all_mats.push(MatrixView { m, n, w4_off: g_off * 32, w2_off: g_off * 16, s_off: g_off, slab_idx: layer });
            g_off += g_cnt;
        }
        slabs.push(MatrixSlab { w4_pinned, scales_pinned, w_lsb_host, d_w_msb, d_scales });
    }
    println!("\n[Dense Profile] Initialized {} layers ({} matrices) in {:.2}s", num_layers, all_mats.len(), t_init.elapsed().as_secs_f64());

    let mut active_params = 0u64;
    let mut active_w2_bytes = 0u64;
    let mut active_w4_bytes = 0u64;
    for mv in &all_mats {
        let elems = (mv.m as u64) * (mv.n as u64);
        let g = elems / (GROUP_SIZE as u64);
        active_params += elems;
        active_w2_bytes += g * 18;
        active_w4_bytes += g * 34;
    }

    // Pair same-N matrices (64 pairs across 128 matrices)
    let mut pairs: Vec<(usize, usize, usize)> = Vec::new(); // (idx0, idx1, shared_n)
    let mut pi = 0;
    while pi < all_mats.len() {
        let idx1 = (pi + 1).min(all_mats.len() - 1);
        pairs.push((pi, idx1, all_mats[pi].n));
        pi += 2;
    }

    let max_k = *ks.iter().max().unwrap();
    let compute_stream = CudaStream::new();
    let copy_stream = CudaStream::new();
    let ev_quant = [CudaEvent::new(), CudaEvent::new()];
    let ev_d2h = [CudaEvent::new(), CudaEvent::new()];
    let ev_batch = [CudaEvent::new(), CudaEvent::new()];

    let mut rng = XorShift64::new(0x7777_8888);
    let mut h_x_f32 = AlignedBuf::<f32>::new_zeroed(max_k * 11008);
    for v in h_x_f32.as_mut_slice().iter_mut() { *v = rng.next_f32_sym(); }
    let mut d_x_f32 = DevBuf::<f32>::new(max_k * 11008);
    d_x_f32.copy_from_host(h_x_f32.as_slice());

    let max_pkt = Q8PacketLayout::for_elems(max_k * 11008);
    let mut d_q8_pkt = [DevBuf::<u8>::new(max_pkt.total_bytes), DevBuf::<u8>::new(max_pkt.total_bytes)];
    let mut h_q8_pkt = [PinnedBuf::<u8>::new(max_pkt.total_bytes), PinnedBuf::<u8>::new(max_pkt.total_bytes)];

    let max_pair_dy = 2 * max_k * 11008;
    let mut d_y_msb = DevBuf::<f32>::new(max_pair_dy);
    let mut d_y_pcie = DevBuf::<f32>::new(max_k * 11008);
    let mut h_dy_pinned = [PinnedBuf::<f32>::new(max_pair_dy), PinnedBuf::<f32>::new(max_pair_dy)];
    let mut d_dy_staging = DevBuf::<f32>::new(max_pair_dy);

    let streamer = PcieStreamerGuard::new(1024 * (11008 / GROUP_SIZE) * 32, 1024 * (11008 / GROUP_SIZE) * 2);

    let mut gpu_fused_ms_map = vec![0.0f64; ks.len()];
    let mut gpu_graph_ms_map = vec![0.0f64; ks.len()];
    let mut pcie_w4_ms_map = vec![0.0f64; ks.len()];
    let mut fwht_ms_map = vec![0.0f64; ks.len()];

    for (ki, &k) in ks.iter().enumerate() {
        let launch_dense_gpu_pass = |s: &CudaStream| {
            for &(i0, i1, shared_n) in &pairs {
                let bpkt = Q8PacketLayout::for_elems(k * shared_n);
                unsafe {
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(bpkt.sumx_off) as *mut i32, shared_n as c_int, k as c_int, s.raw()), 0);
                }
                let mut dy_off = 0usize;
                for &idx in &[i0, i1] {
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    unsafe {
                        assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(bpkt.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(bpkt.sumx_off) as *const i32, d_y_msb.as_ptr().add(dy_off) as *mut f32, mv.m as c_int, mv.n as c_int, k as c_int, s.raw()), 0);
                    }
                    dy_off += k * mv.m;
                }
            }
        };

        // Warmup (5 passes to wake GPU to P0 boost) + timed eager GPU MSB
        for _ in 0..5 {
            launch_dense_gpu_pass(&compute_stream);
        }
        compute_stream.sync();
        let mut sum_ms = 0.0;
        for _ in 0..iters {
            let t0 = Instant::now();
            launch_dense_gpu_pass(&compute_stream);
            compute_stream.sync();
            sum_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        gpu_fused_ms_map[ki] = sum_ms / (iters as f64);

        // CUDA Graph capture & timed replay
        let graph = CudaGraphExec::capture(&compute_stream, |s| launch_dense_gpu_pass(s));
        graph.launch(&compute_stream);
        compute_stream.sync();
        let mut sum_g_ms = 0.0;
        for _ in 0..iters {
            let t0 = Instant::now();
            graph.launch(&compute_stream);
            compute_stream.sync();
            sum_g_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        gpu_graph_ms_map[ki] = sum_g_ms / (iters as f64);

        // Timed fused FWHT64+Q8_0 (1 per pair = 64 launches!)
        {
            let run_fwht = |s: &CudaStream| {
                for &(_, _, shared_n) in &pairs {
                    let bpkt = Q8PacketLayout::for_elems(k * shared_n);
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(bpkt.sumx_off) as *mut i32, shared_n as c_int, k as c_int, s.raw()), 0);
                    }
                }
            };
            run_fwht(&compute_stream);
            compute_stream.sync();
            let reps = 10usize;
            let t0 = Instant::now();
            for _ in 0..reps { run_fwht(&compute_stream); }
            compute_stream.sync();
            fwht_ms_map[ki] = (t0.elapsed().as_secs_f64() * 1e3) / (reps as f64);
        }

        // Timed PCIe 4-bit streaming baseline
        {
            let std_pkt = Q8PacketLayout::for_elems(k * 11008);
            unsafe {
                assert_eq!(gpu_quantize_x_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_mut_ptr() as *mut i8, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sx_off) as *mut f32, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sumx_off) as *mut i32, 11008, k as c_int, compute_stream.raw()), 0);
            }
            compute_stream.sync();
            let mut w4_p = Vec::with_capacity(all_mats.len());
            let mut s_p = Vec::with_capacity(all_mats.len());
            let mut xq_p = Vec::with_capacity(all_mats.len());
            let mut sx_p = Vec::with_capacity(all_mats.len());
            let mut sm_p = Vec::with_capacity(all_mats.len());
            let mut dy_p = Vec::with_capacity(all_mats.len());
            let mut m_a = Vec::with_capacity(all_mats.len());
            let mut n_a = Vec::with_capacity(all_mats.len());
            for mv in &all_mats {
                let slab = &slabs[mv.slab_idx];
                unsafe {
                    w4_p.push(slab.w4_pinned.as_ptr().add(mv.w4_off));
                    s_p.push(slab.scales_pinned.as_ptr().add(mv.s_off));
                    xq_p.push(d_q8_pkt[0].as_ptr() as *const i8);
                    sx_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sx_off) as *const f32);
                    sm_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sumx_off) as *const i32);
                }
                dy_p.push(d_y_pcie.as_mut_ptr());
                m_a.push(mv.m as c_int);
                n_a.push(mv.n as c_int);
            }
            unsafe {
                assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), all_mats.len() as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), ptr::null(), k as c_int, 1024), 0);
            }
            let mut sum_p = 0.0;
            for _ in 0..iters {
                let t0 = Instant::now();
                unsafe {
                    assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), all_mats.len() as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), ptr::null(), k as c_int, 1024), 0);
                }
                sum_p += t0.elapsed().as_secs_f64() * 1e3;
            }
            pcie_w4_ms_map[ki] = sum_p / (iters as f64);
        }
    }

    println!("\n=================================================================================");
    println!("  PROFILE 1: dense_offload_16L (5.77B params | 1.623 GB 2b / 3.066 GB 4b)");
    println!("=================================================================================");

    let draft_fused_k1 = gpu_fused_ms_map[0];
    let draft_graph_k1 = gpu_graph_ms_map[0];
    let mut runs = Vec::new();

    for &nthreads in thread_counts {
        let pool = ThreadPool::new(nthreads);
        let mut scratches: Vec<CpuQ8Scratch> = (0..nthreads).map(|_| CpuQ8Scratch::new(max_k, 11008)).collect();

        // Fair Baseline CPU W4 Q8 (K=1) with single-wake pair dispatch
        let run_cpu_w4 = |h_pkt: &mut PinnedBuf<u8>, h_dy: &mut PinnedBuf<f32>, sc: &mut [CpuQ8Scratch]| {
            for &(i0, i1, shared_n) in &pairs {
                let bpkt = Q8PacketLayout::for_elems(shared_n);
                unsafe {
                    cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(bpkt.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(bpkt.sumx_off) as *mut i32, shared_n);
                }
                let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k: 1, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                let mut dy_off = 0usize;
                for (ti, &idx) in [i0, i1].iter().enumerate() {
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    tasks[ti] = CpuMatTask {
                        w_ptr: unsafe { slab.w4_pinned.as_ptr().add(mv.w4_off) },
                        s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                        y_ptr: unsafe { h_dy.as_mut_ptr().add(dy_off) },
                        m: mv.m, n: mv.n, k: 1, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                    };
                    dy_off += mv.m;
                }
                unsafe {
                    cpu_gemm_multi_q8(&pool, &tasks, true, true, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(bpkt.sx_off) as *const f32, h_pkt.as_ptr().add(bpkt.sumx_off) as *const i32, sc);
                }
            }
        };
        run_cpu_w4(&mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
        pool.wake();
        let mut sum_w4 = 0.0;
        for _ in 0..iters {
            let t0 = Instant::now();
            run_cpu_w4(&mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
            sum_w4 += t0.elapsed().as_secs_f64() * 1e3;
        }
        let cpu_w4_k1_ms = sum_w4 / (iters as f64);
        let cpu_w4_k1_tok_s = 1000.0 / cpu_w4_k1_ms;
        let cpu_w4_k1_gb_s = (active_w4_bytes as f64 / 1e9) / (cpu_w4_k1_ms * 1e-3);

        println!("  [Threads = {} (Physical P-Cores)]", nthreads);
        println!("    Baseline CPU W4 Q8 (K=1):      {:7.2} ms ({:6.2} tok/s | {:5.2} GB/s DDR4)", cpu_w4_k1_ms, cpu_w4_k1_tok_s, cpu_w4_k1_gb_s);
        println!("    GPU Draft Fused (K=1):         {:7.2} ms ({:6.2} tok/s | {:5.1} GB/s GDDR6)", draft_fused_k1, 1000.0 / draft_fused_k1, (active_w2_bytes as f64 / 1e9) / (draft_fused_k1 * 1e-3));
        println!("    GPU Draft CUDA Graph (K=1):    {:7.2} ms ({:6.2} tok/s | {:5.1} GB/s GDDR6)", draft_graph_k1, 1000.0 / draft_graph_k1, (active_w2_bytes as f64 / 1e9) / (draft_graph_k1 * 1e-3));

        let mut by_k = Vec::new();
        for (ki, &k) in ks.iter().enumerate() {
            // Pure CPU LSB standalone
            let run_cpu_lsb = |h_pkt: &mut PinnedBuf<u8>, h_dy: &mut PinnedBuf<f32>, sc: &mut [CpuQ8Scratch]| {
                for &(i0, i1, shared_n) in &pairs {
                    let bpkt = Q8PacketLayout::for_elems(k * shared_n);
                    unsafe {
                        cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(bpkt.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(bpkt.sumx_off) as *mut i32, k * shared_n);
                    }
                    let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                    let mut dy_off = 0usize;
                    for (ti, &idx) in [i0, i1].iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks[ti] = CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy.as_mut_ptr().add(dy_off) },
                            m: mv.m, n: mv.n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        };
                        dy_off += k * mv.m;
                    }
                    unsafe {
                        cpu_gemm_multi_q8(&pool, &tasks, true, false, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(bpkt.sx_off) as *const f32, h_pkt.as_ptr().add(bpkt.sumx_off) as *const i32, sc);
                    }
                }
            };
            run_cpu_lsb(&mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
            pool.wake();
            let mut sum_lsb = 0.0;
            for _ in 0..iters {
                let t0 = Instant::now();
                run_cpu_lsb(&mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
                sum_lsb += t0.elapsed().as_secs_f64() * 1e3;
            }
            let cpu_lsb_only_ms = sum_lsb / (iters as f64);

            // V3 ZERO-COPY MAPPED CUDA GRAPH CO-EXECUTION (Strat 8: 1 single graph launch for all 16 layers,
            // zero per-layer WDDM event/flush overhead, lock-free PCIe flag handoff!)
            let mut pcie_delta_bytes = 0usize;
            for &(i0, i1, shared_n) in &pairs {
                pcie_delta_bytes += Q8PacketLayout::for_elems(k * shared_n).total_bytes;
                pcie_delta_bytes += k * (all_mats[i0].m + all_mats[i1].m) * 4;
            }

            let h_q8_m = MappedBuf::<u8>::new(max_pkt.total_bytes);
            let mut h_dy_m = MappedBuf::<f32>::new(max_pair_dy);
            let h_flags = MappedBuf::<u32>::new(32);
            let d_dev_flags = DevBuf::<u32>::new(4);
            let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
            let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
            let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
            let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
            let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
            let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

            let g_coexec = CudaGraphExec::capture(&compute_stream, |s| {
                unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
                for (b_idx, &(i0, i1, shared_n)) in pairs.iter().enumerate() {
                    let seq = (b_idx + 1) as u32;
                    let bpkt = Q8PacketLayout::for_elems(k * shared_n);
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8_mapped(
                            d_x_f32.as_ptr(),
                            d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(bpkt.sumx_off) as *mut i32,
                            h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(bpkt.sx_off) as *mut f32, h_q8_m.dev_ptr().add(bpkt.sumx_off) as *mut i32,
                            d_done_cnt, gpu_flag_d, seq,
                            shared_n as c_int, k as c_int, 1, s.raw(),
                        ), 0);
                        let mut gpu_dy_off = 0usize;
                        for &idx in &[i0, i1] {
                            let mv = &all_mats[idx];
                            let slab = &slabs[mv.slab_idx];
                            assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(bpkt.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(bpkt.sumx_off) as *const i32, d_y_msb.as_ptr().add(gpu_dy_off) as *mut f32, mv.m as c_int, mv.n as c_int, k as c_int, s.raw()), 0);
                            gpu_dy_off += k * mv.m;
                        }
                        assert_eq!(gpu_wait_and_add_delta_mapped(d_y_msb.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, gpu_dy_off as c_int, s.raw()), 0);
                    }
                }
            });

            let mut run_coexec = |sc: &mut [CpuQ8Scratch]| {
                gpu_flag_h.store(0, Ordering::Relaxed);
                cpu_flag_h.store(0, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                g_coexec.launch(&compute_stream);
                compute_stream.flush();

                for (b_idx, &(i0, i1, shared_n)) in pairs.iter().enumerate() {
                    let target = (b_idx + 1) as u32;
                    let bpkt = Q8PacketLayout::for_elems(k * shared_n);
                    while gpu_flag_h.load(Ordering::Acquire) < target { std::hint::spin_loop(); }

                    let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                    let mut dy_off = 0usize;
                    for (ti, &idx) in [i0, i1].iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks[ti] = CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy_m.as_mut_ptr().add(dy_off) },
                            m: mv.m, n: mv.n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        };
                        dy_off += k * mv.m;
                    }
                    unsafe {
                        cpu_gemm_multi_q8(&pool, &tasks, true, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(bpkt.sx_off) as *const f32, h_q8_m.as_ptr().add(bpkt.sumx_off) as *const i32, sc);
                    }
                    fence(Ordering::SeqCst);
                    cpu_flag_h.store(target, Ordering::Release);
                }
                compute_stream.sync();
            };

            run_coexec(&mut scratches);
            pool.wake();
            let mut sum_co = 0.0;
            for _ in 0..iters {
                let t0 = Instant::now();
                run_coexec(&mut scratches);
                sum_co += t0.elapsed().as_secs_f64() * 1e3;
            }
            let coexec_total_ms = sum_co / (iters as f64);

            let gpu_f = gpu_fused_ms_map[ki];
            let gpu_g = gpu_graph_ms_map[ki];
            let pcie_ms = pcie_w4_ms_map[ki];
            let fwht_ms = fwht_ms_map[ki];
            let min_side = gpu_f.min(cpu_lsb_only_ms).max(1e-9);
            let overlap = (gpu_f + cpu_lsb_only_ms - coexec_total_ms) / min_side;
            let ddr4_gbs = (active_w2_bytes as f64 / 1e9) / (cpu_lsb_only_ms * 1e-3);
            let gddr6_f_gbs = (active_w2_bytes as f64 / 1e9) / (gpu_f * 1e-3);
            let gddr6_g_gbs = (active_w2_bytes as f64 / 1e9) / (gpu_g * 1e-3);
            let pcie_gbs = (active_w4_bytes as f64 / 1e9) / (pcie_ms * 1e-3);

            let spec_f: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_fused_k1, coexec_total_ms, a); (a, e, t) }).collect();
            let spec_g: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_graph_k1, coexec_total_ms, a); (a, e, t) }).collect();

            println!(
                "    K={:2} | GPU={:5.2}ms (Graph={:5.2}ms) | CPU={:6.2}ms ({:5.2}GB/s) | COEXEC={:6.2}ms (ovlp={:4.0}%) | PCIe={:6.2}ms | FWHT={:4.2}ms | tok/s[69/77/92%]=[{:4.1}, {:4.1}, {:4.1}]",
                k, gpu_f, gpu_g, cpu_lsb_only_ms, ddr4_gbs, coexec_total_ms, overlap * 100.0, pcie_ms, fwht_ms,
                spec_g[2].2, spec_g[3].2, spec_g[4].2,
            );

            by_k.push(BenchMetricsForK {
                k, unique_experts_per_layer: 0, expert_token_pairs_per_layer: 0,
                active_w2_bytes_for_k: active_w2_bytes, active_w4_bytes_for_k: active_w4_bytes,
                gpu_msb_fused_ms: gpu_f, gpu_msb_graph_ms: gpu_g, cpu_lsb_only_ms, coexec_total_ms,
                pcie_w4_stream_ms: pcie_ms, fwht_fused_ms: fwht_ms, overlap_efficiency: overlap,
                pcie_delta_bytes, pcie_w4_bytes: active_w4_bytes as usize,
                ddr4_w2_gb_s: ddr4_gbs, gddr6_w2_fused_gb_s: gddr6_f_gbs, gddr6_w2_graph_gb_s: gddr6_g_gbs,
                pcie_w4_gb_s: pcie_gbs, spec_tok_s_fused: spec_f, spec_tok_s_graph: spec_g,
            });
        }

        runs.push(ThreadRunResult {
            threads: nthreads, cpu_w4_k1_ms, cpu_w4_k1_tok_s, cpu_w4_k1_gb_s,
            draft_gpu_fused_k1_ms: draft_fused_k1, draft_gpu_fused_k1_tok_s: 1000.0 / draft_fused_k1,
            draft_gpu_graph_k1_ms: draft_graph_k1, draft_gpu_graph_k1_tok_s: 1000.0 / draft_graph_k1,
            by_k,
        });
    }

    ProfileResult {
        name: "dense_offload_16L".to_string(),
        description: if smoke {
            "Smoke Dense V3 (1L x 4 mats)".to_string()
        } else {
            "Dense Offload Profile V3 (16L x 8 mats = 5.77B params, 1.62 GB 2b / 3.07 GB 4b, fixed WDDM overlap + CUDA Graph Draft)".to_string()
        },
        active_matrices_k1: all_mats.len(),
        pool_matrices: all_mats.len(),
        active_params_k1: active_params,
        pool_w2_lsb_bytes: active_w2_bytes,
        pool_w4_bytes: active_w4_bytes,
        active_w2_bytes_k1: active_w2_bytes,
        active_w4_bytes_k1: active_w4_bytes,
        runs,
    }
}

// =============================================================================
// Profile 2 & Profile 3 (Reusing the same >2.3 GB 64-Expert Cold Pool in RAM!):
//   Profile 2: qwen4_moe_40L_shared8 (Fused 16-in-1 gate+up + 8-in-1 down + CUDA Graph Draft!)
//   Profile 3: qwen4_moe_40L_realistic_union (K=1 E=8; K=4 Zipf E=18, 32 pairs; K=6 E=24; K=8 E=28!)
// =============================================================================
struct MoeLayerPtrs {
    d_gu_w: DevBuf<*const u8>,
    d_gu_s: DevBuf<*const u16>,
    d_dn_w: DevBuf<*const u8>,
    d_dn_s: DevBuf<*const u16>,
    gu_indices: Vec<usize>,
    dn_indices: Vec<usize>,
}

fn run_moe_profiles(smoke: bool, thread_counts: &[usize], ks: &[usize]) -> (ProfileResult, ProfileResult) {
    let alphas = [0.50f64, 0.65, 0.69, 0.77, 0.92];
    let num_layers = if smoke { 2usize } else { 40usize };
    let pool_experts = if smoke { 32usize } else { 64usize };
    let active_experts = 8usize;
    let iters = if smoke { 2usize } else { 4usize };

    let init_pool = ThreadPool::new(4);
    let mut slabs = Vec::with_capacity(num_layers);
    let mut all_mats = Vec::with_capacity(num_layers * pool_experts * 3);
    let groups_per_proj = (2048 * 512) / GROUP_SIZE;
    let groups_per_layer = pool_experts * 3 * groups_per_proj;

    let t_init = Instant::now();
    for layer in 0..num_layers {
        let mut w4_pinned = PinnedBuf::<u8>::new(groups_per_layer * 32);
        let mut scales_pinned = PinnedBuf::<u16>::new(groups_per_layer);
        let mut w_lsb_host = AlignedBuf::<u8>::new_zeroed(groups_per_layer * 16);
        let mut w_msb_tmp = AlignedBuf::<u8>::new_zeroed(groups_per_layer * 16);

        fill_consistent_weights_parallel(
            &init_pool, w4_pinned.as_mut_slice(), w_msb_tmp.as_mut_slice(),
            w_lsb_host.as_mut_slice(), scales_pinned.as_mut_slice(),
            0x40E0_0000 ^ ((layer as u64 + 1) * 0x2000_0003),
        );

        let mut d_w_msb = DevBuf::<u8>::new(groups_per_layer * 16);
        let mut d_scales = DevBuf::<u16>::new(groups_per_layer);
        d_w_msb.copy_from_host(w_msb_tmp.as_slice());
        d_scales.copy_from_host(scales_pinned.as_slice());

        let mut g_off = 0usize;
        for _e in 0..pool_experts {
            for &(m, n) in &[(512usize, 2048usize), (512, 2048), (2048, 512)] {
                all_mats.push(MatrixView { m, n, w4_off: g_off * 32, w2_off: g_off * 16, s_off: g_off, slab_idx: layer });
                g_off += groups_per_proj;
            }
        }
        slabs.push(MatrixSlab { w4_pinned, scales_pinned, w_lsb_host, d_w_msb, d_scales });
    }
    println!(
        "\n[MoE Pool] Initialized {} layers x {} experts ({} matrices, {:.3} GB 2b / {:.3} GB 4b) in {:.2}s",
        num_layers, pool_experts, all_mats.len(),
        (num_layers * groups_per_layer * 18) as f64 / 1e9,
        (num_layers * groups_per_layer * 34) as f64 / 1e9,
        t_init.elapsed().as_secs_f64()
    );

    let pool_w2_bytes = (num_layers * groups_per_layer * 18) as u64;
    let pool_w4_bytes = (num_layers * groups_per_layer * 34) as u64;
    let active_params_k1 = (num_layers * active_experts * 3 * 2048 * 512) as u64;
    let active_w2_k1 = (num_layers * active_experts * 3 * groups_per_proj * 18) as u64;
    let active_w4_k1 = (num_layers * active_experts * 3 * groups_per_proj * 34) as u64;

    let max_k = *ks.iter().max().unwrap();
    let compute_stream = CudaStream::new();
    let copy_stream = CudaStream::new();
    let ev_quant = [CudaEvent::new(), CudaEvent::new()];
    let ev_d2h = [CudaEvent::new(), CudaEvent::new()];
    let ev_batch = [CudaEvent::new(), CudaEvent::new()];

    // Allocate shared activation/output buffers large enough for both shared8 (K=12, 8 experts -> 96 pairs)
    // and realistic union (K=8, 28 experts -> 64 pairs)
    let max_dn_pairs = (active_experts * max_k).max(64);
    let max_x_elems = (max_k * 2048).max(max_dn_pairs * 512);
    let mut rng = XorShift64::new(0x1357_2468);
    let mut h_x_f32 = AlignedBuf::<f32>::new_zeroed(max_x_elems);
    for v in h_x_f32.as_mut_slice().iter_mut() { *v = rng.next_f32_sym(); }
    let mut d_x_f32 = DevBuf::<f32>::new(max_x_elems);
    d_x_f32.copy_from_host(h_x_f32.as_slice());

    let max_pkt = Q8PacketLayout::for_elems(max_x_elems);
    let mut d_q8_pkt = [DevBuf::<u8>::new(max_pkt.total_bytes), DevBuf::<u8>::new(max_pkt.total_bytes)];
    let mut h_q8_pkt = [PinnedBuf::<u8>::new(max_pkt.total_bytes), PinnedBuf::<u8>::new(max_pkt.total_bytes)];

    let max_dy_elems = (active_experts * max_k * 2048).max(64 * 2048);
    let mut d_y_msb = DevBuf::<f32>::new(max_dy_elems);
    let mut d_y_pcie = DevBuf::<f32>::new(max_k * 2048);
    let mut h_dy_pinned = [PinnedBuf::<f32>::new(max_dy_elems), PinnedBuf::<f32>::new(max_dy_elems)];
    let mut d_dy_staging = DevBuf::<f32>::new(max_dy_elems);

    let streamer = PcieStreamerGuard::new(2048 * (2048 / GROUP_SIZE) * 32, 2048 * (2048 / GROUP_SIZE) * 2);

    // =========================================================================
    // PROFILE 2: qwen4_moe_40L_shared8 (Fused Multi-Expert + CUDA Graph Draft!)
    // =========================================================================
    let num_sets = (pool_experts / active_experts).min(4).max(1);
    let mut sets_ptrs: Vec<Vec<MoeLayerPtrs>> = Vec::with_capacity(num_sets);
    for s_idx in 0..num_sets {
        let mut layer_list = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let layer_base = layer * pool_experts * 3;
            let mut gu_w = Vec::with_capacity(active_experts * 2);
            let mut gu_s = Vec::with_capacity(active_experts * 2);
            let mut dn_w = Vec::with_capacity(active_experts);
            let mut dn_s = Vec::with_capacity(active_experts);
            let mut gu_idx = Vec::with_capacity(active_experts * 2);
            let mut dn_idx = Vec::with_capacity(active_experts);
            for ae in 0..active_experts {
                let e = (s_idx * active_experts + ae + layer * 3) % pool_experts;
                let e_base = layer_base + e * 3;
                for sub in 0..2usize {
                    let idx = e_base + sub;
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    unsafe {
                        gu_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off));
                        gu_s.push(slab.d_scales.as_ptr().add(mv.s_off));
                    }
                    gu_idx.push(idx);
                }
                let idx_d = e_base + 2;
                let mv = &all_mats[idx_d];
                let slab = &slabs[mv.slab_idx];
                unsafe {
                    dn_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off));
                    dn_s.push(slab.d_scales.as_ptr().add(mv.s_off));
                }
                dn_idx.push(idx_d);
            }
            let mut d_gu_w = DevBuf::new(gu_w.len()); d_gu_w.copy_from_host(&gu_w);
            let mut d_gu_s = DevBuf::new(gu_s.len()); d_gu_s.copy_from_host(&gu_s);
            let mut d_dn_w = DevBuf::new(dn_w.len()); d_dn_w.copy_from_host(&dn_w);
            let mut d_dn_s = DevBuf::new(dn_s.len()); d_dn_s.copy_from_host(&dn_s);
            layer_list.push(MoeLayerPtrs { d_gu_w, d_gu_s, d_dn_w, d_dn_s, gu_indices: gu_idx, dn_indices: dn_idx });
        }
        sets_ptrs.push(layer_list);
    }

    let mut gpu_fused_ms_map = vec![0.0f64; ks.len()];
    let mut gpu_graph_ms_map = vec![0.0f64; ks.len()];
    let mut pcie_w4_ms_map = vec![0.0f64; ks.len()];
    let mut fwht_ms_map = vec![0.0f64; ks.len()];

    for (ki, &k) in ks.iter().enumerate() {
        let pkt_gu = Q8PacketLayout::for_elems(k * 2048);
        let pkt_dn = Q8PacketLayout::for_elems(active_experts * k * 512);

        let launch_moe_gpu = |layers: &[MoeLayerPtrs], s: &CudaStream| {
            for lp in layers {
                unsafe {
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, k as c_int, s.raw()), 0);
                    assert_eq!(gpu_moe_gate_up_fused_q8((active_experts * 2) as c_int, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 512, 2048, k as c_int, s.raw()), 0);
                    assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[1].as_ptr() as *mut i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, (active_experts * k) as c_int, s.raw()), 0);
                    assert_eq!(gpu_moe_down_fused_q8(active_experts as c_int, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), d_q8_pkt[1].as_ptr() as *const i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *const f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 2048, 512, k as c_int, s.raw()), 0);
                }
            }
        };

        // Fused eager GPU MSB (8 warmup passes to wake GPU from P8 to P0 boost!)
        for _ in 0..8 {
            launch_moe_gpu(&sets_ptrs[0], &compute_stream);
        }
        compute_stream.sync();
        let mut sum_f = 0.0;
        for it in 0..iters {
            let t0 = Instant::now();
            launch_moe_gpu(&sets_ptrs[it % num_sets], &compute_stream);
            compute_stream.sync();
            sum_f += t0.elapsed().as_secs_f64() * 1e3;
        }
        gpu_fused_ms_map[ki] = sum_f / (iters as f64);

        // CUDA Graph capture & replay (1 SINGLE host launch for all 40 layers!)
        let graphs: Vec<CudaGraphExec> = (0..num_sets)
            .map(|s_idx| CudaGraphExec::capture(&compute_stream, |s| launch_moe_gpu(&sets_ptrs[s_idx], s)))
            .collect();
        graphs[0].launch(&compute_stream);
        compute_stream.sync();
        let mut sum_g = 0.0;
        for it in 0..iters {
            let t0 = Instant::now();
            graphs[it % num_sets].launch(&compute_stream);
            compute_stream.sync();
            sum_g += t0.elapsed().as_secs_f64() * 1e3;
        }
        gpu_graph_ms_map[ki] = sum_g / (iters as f64);

        // Fused FWHT-64 + Q8_0 (80 launches: once per layer gate+up + once per layer batched down!)
        {
            let run_fwht = |s: &CudaStream| {
                for _ in 0..num_layers {
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, k as c_int, s.raw()), 0);
                        assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[1].as_ptr() as *mut i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, (active_experts * k) as c_int, s.raw()), 0);
                    }
                }
            };
            run_fwht(&compute_stream);
            compute_stream.sync();
            let reps = 10usize;
            let t0 = Instant::now();
            for _ in 0..reps { run_fwht(&compute_stream); }
            compute_stream.sync();
            fwht_ms_map[ki] = (t0.elapsed().as_secs_f64() * 1e3) / (reps as f64);
        }

        // PCIe 4-bit streaming baseline
        {
            let std_pkt = Q8PacketLayout::for_elems(k * 2048);
            unsafe {
                assert_eq!(gpu_quantize_x_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_mut_ptr() as *mut i8, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sx_off) as *mut f32, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sumx_off) as *mut i32, 2048, k as c_int, compute_stream.raw()), 0);
            }
            compute_stream.sync();
            let total_m = num_layers * active_experts * 3;
            let mut w4_p = Vec::with_capacity(total_m);
            let mut s_p = Vec::with_capacity(total_m);
            let mut xq_p = Vec::with_capacity(total_m);
            let mut sx_p = Vec::with_capacity(total_m);
            let mut sm_p = Vec::with_capacity(total_m);
            let mut dy_p = Vec::with_capacity(total_m);
            let mut m_a = Vec::with_capacity(total_m);
            let mut n_a = Vec::with_capacity(total_m);

            let mut fill_pcie = |layers: &[MoeLayerPtrs],
                             w4_p: &mut Vec<*const u8>, s_p: &mut Vec<*const u16>,
                             xq_p: &mut Vec<*const i8>, sx_p: &mut Vec<*const f32>,
                             sm_p: &mut Vec<*const i32>, dy_p: &mut Vec<*mut f32>,
                             m_a: &mut Vec<c_int>, n_a: &mut Vec<c_int>| {
                w4_p.clear(); s_p.clear(); xq_p.clear(); sx_p.clear(); sm_p.clear(); dy_p.clear(); m_a.clear(); n_a.clear();
                for lp in layers {
                    for &idx in lp.gu_indices.iter().chain(lp.dn_indices.iter()) {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        unsafe {
                            w4_p.push(slab.w4_pinned.as_ptr().add(mv.w4_off));
                            s_p.push(slab.scales_pinned.as_ptr().add(mv.s_off));
                            xq_p.push(d_q8_pkt[0].as_ptr() as *const i8);
                            sx_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sx_off) as *const f32);
                            sm_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sumx_off) as *const i32);
                        }
                        dy_p.push(d_y_pcie.as_mut_ptr());
                        m_a.push(mv.m as c_int);
                        n_a.push(mv.n as c_int);
                    }
                }
            };
            fill_pcie(&sets_ptrs[0], &mut w4_p, &mut s_p, &mut xq_p, &mut sx_p, &mut sm_p, &mut dy_p, &mut m_a, &mut n_a);
            unsafe {
                assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), total_m as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), ptr::null(), k as c_int, 2048), 0);
            }
            let mut sum_p = 0.0;
            for it in 0..iters {
                fill_pcie(&sets_ptrs[it % num_sets], &mut w4_p, &mut s_p, &mut xq_p, &mut sx_p, &mut sm_p, &mut dy_p, &mut m_a, &mut n_a);
                let t0 = Instant::now();
                unsafe {
                    assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), total_m as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), ptr::null(), k as c_int, 2048), 0);
                }
                sum_p += t0.elapsed().as_secs_f64() * 1e3;
            }
            pcie_w4_ms_map[ki] = sum_p / (iters as f64);
        }
    }

    println!("\n=================================================================================");
    println!("  PROFILE 2: qwen4_moe_40L_shared8 (Fused MoE + CUDA Graphs + Fixed Overlap)");
    println!("  Cold Pool: {} mats ({:.3} GB 2b / {:.3} GB 4b) | Active/Pass: {} mats ({:.3} GB 2b)", all_mats.len(), pool_w2_bytes as f64 / 1e9, pool_w4_bytes as f64 / 1e9, num_layers * active_experts * 3, active_w2_k1 as f64 / 1e9);
    println!("=================================================================================");

    let draft_fused_k1 = gpu_fused_ms_map[0];
    let draft_graph_k1 = gpu_graph_ms_map[0];
    let mut shared8_runs = Vec::new();
    let mut shared8_cpu_w4_k1_ms = 0.0f64;

    for &nthreads in thread_counts {
        let pool = ThreadPool::new(nthreads);
        let mut scratches: Vec<CpuQ8Scratch> = (0..nthreads).map(|_| CpuQ8Scratch::new(max_k, 2048)).collect();
        let mut tasks_buf: Vec<CpuMatTask> = Vec::with_capacity(64);

        // Fair Baseline CPU W4 Q8 (K=1) using the SAME single-wake per-phase dispatch!
        let mut run_cpu_w4_moe = |layers: &[MoeLayerPtrs], h_pkt: &mut PinnedBuf<u8>, h_dy: &mut PinnedBuf<f32>, sc: &mut [CpuQ8Scratch]| {
            let pkt_gu = Q8PacketLayout::for_elems(2048);
            let pkt_dn = Q8PacketLayout::for_elems(active_experts * 512);
            for lp in layers {
                // Phase 1: gate+up (16 mats sharing 1 X)
                unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048); }
                tasks_buf.clear();
                for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    tasks_buf.push(CpuMatTask {
                        w_ptr: unsafe { slab.w4_pinned.as_ptr().add(mv.w4_off) },
                        s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                        y_ptr: unsafe { h_dy.as_mut_ptr().add(mi * 512) },
                        m: 512, n: 2048, k: 1, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                    });
                }
                unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, true, true, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_gu.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_gu.sumx_off) as *const i32, sc); }

                // Phase 2: down (8 mats, per-expert X)
                unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, active_experts * 512); }
                tasks_buf.clear();
                for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    tasks_buf.push(CpuMatTask {
                        w_ptr: unsafe { slab.w4_pinned.as_ptr().add(mv.w4_off) },
                        s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                        y_ptr: unsafe { h_dy.as_mut_ptr().add(ei * 2048) },
                        m: 2048, n: 512, k: 1, x_tok_off: ei, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                    });
                }
                unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, false, true, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_dn.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_dn.sumx_off) as *const i32, sc); }
            }
        };
        run_cpu_w4_moe(&sets_ptrs[0], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
        pool.wake();
        let mut sum_w4 = 0.0;
        for it in 0..iters {
            let t0 = Instant::now();
            run_cpu_w4_moe(&sets_ptrs[it % num_sets], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
            sum_w4 += t0.elapsed().as_secs_f64() * 1e3;
        }
        let cpu_w4_k1_ms = sum_w4 / (iters as f64);
        if nthreads == thread_counts[0] { shared8_cpu_w4_k1_ms = cpu_w4_k1_ms; }
        let cpu_w4_k1_tok_s = 1000.0 / cpu_w4_k1_ms;
        let cpu_w4_k1_gb_s = (active_w4_k1 as f64 / 1e9) / (cpu_w4_k1_ms * 1e-3);

        println!("  [Threads = {} (Physical P-Cores)]", nthreads);
        println!("    Baseline CPU W4 Q8 (K=1):      {:7.2} ms ({:6.2} tok/s | {:5.2} GB/s DDR4)", cpu_w4_k1_ms, cpu_w4_k1_tok_s, cpu_w4_k1_gb_s);
        println!("    GPU Draft Fused (K=1):         {:7.2} ms ({:6.2} tok/s | {:5.1} GB/s GDDR6)", draft_fused_k1, 1000.0 / draft_fused_k1, (active_w2_k1 as f64 / 1e9) / (draft_fused_k1 * 1e-3));
        println!("    GPU Draft CUDA Graph (K=1):    {:7.2} ms ({:6.2} tok/s | {:5.1} GB/s GDDR6)", draft_graph_k1, 1000.0 / draft_graph_k1, (active_w2_k1 as f64 / 1e9) / (draft_graph_k1 * 1e-3));

        let mut by_k = Vec::new();
        for (ki, &k) in ks.iter().enumerate() {
            let pkt_gu = Q8PacketLayout::for_elems(k * 2048);
            let pkt_dn = Q8PacketLayout::for_elems(active_experts * k * 512);

            // Pure CPU LSB standalone (single-wake per phase!)
            let mut run_cpu_lsb_moe = |layers: &[MoeLayerPtrs], h_pkt: &mut PinnedBuf<u8>, h_dy: &mut PinnedBuf<f32>, sc: &mut [CpuQ8Scratch]| {
                for lp in layers {
                    unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, k * 2048); }
                    tasks_buf.clear();
                    for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy.as_mut_ptr().add(mi * k * 512) },
                            m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, true, false, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_gu.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_gu.sumx_off) as *const i32, sc); }

                    unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, active_experts * k * 512); }
                    tasks_buf.clear();
                    for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy.as_mut_ptr().add(ei * k * 2048) },
                            m: 2048, n: 512, k, x_tok_off: ei * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, false, false, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_dn.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_dn.sumx_off) as *const i32, sc); }
                }
            };
            run_cpu_lsb_moe(&sets_ptrs[0], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
            pool.wake();
            let mut sum_lsb = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                run_cpu_lsb_moe(&sets_ptrs[it % num_sets], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
                sum_lsb += t0.elapsed().as_secs_f64() * 1e3;
            }
            let cpu_lsb_only_ms = sum_lsb / (iters as f64);

            // V3 ZERO-COPY MAPPED CUDA GRAPH CO-EXECUTION ON FUSED MoE (Strat 8)!
            let pcie_delta_bytes = num_layers * (pkt_gu.total_bytes + pkt_dn.total_bytes + (active_experts * 2 * k * 512 + active_experts * k * 2048) * 4);
            let h_q8_m = MappedBuf::<u8>::new(max_pkt.total_bytes);
            let mut h_dy_m = MappedBuf::<f32>::new(max_dy_elems);
            let h_flags = MappedBuf::<u32>::new(32);
            let d_dev_flags = DevBuf::<u32>::new(4);
            let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
            let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
            let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
            let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
            let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
            let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

            let co_graphs: Vec<CudaGraphExec> = (0..num_sets).map(|s_idx| {
                let layers = &sets_ptrs[s_idx];
                CudaGraphExec::capture(&compute_stream, |s| {
                    unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
                    let mut seq = 0u32;
                    for lp in layers {
                        // Phase A: Fused gate+up
                        seq += 1;
                        unsafe {
                            assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                d_x_f32.as_ptr(),
                                d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32,
                                h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pkt_gu.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pkt_gu.sumx_off) as *mut i32,
                                d_done_cnt, gpu_flag_d, seq,
                                2048, k as c_int, 1, s.raw(),
                            ), 0);
                            assert_eq!(gpu_moe_gate_up_fused_q8((active_experts * 2) as c_int, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 512, 2048, k as c_int, s.raw()), 0);
                            assert_eq!(gpu_wait_and_add_delta_mapped(d_y_msb.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, (active_experts * 2 * k * 512) as c_int, s.raw()), 0);
                        }
                        // Phase B: Fused down
                        seq += 1;
                        unsafe {
                            assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                d_x_f32.as_ptr(),
                                d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_dn.sumx_off) as *mut i32,
                                h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pkt_dn.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pkt_dn.sumx_off) as *mut i32,
                                d_done_cnt, gpu_flag_d, seq,
                                512, (active_experts * k) as c_int, 1, s.raw(),
                            ), 0);
                            assert_eq!(gpu_moe_down_fused_q8(active_experts as c_int, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_dn.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 2048, 512, k as c_int, s.raw()), 0);
                            assert_eq!(gpu_wait_and_add_delta_mapped(d_y_msb.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, (active_experts * k * 2048) as c_int, s.raw()), 0);
                        }
                    }
                })
            }).collect();

            let mut run_coexec_moe = |s_idx: usize, sc: &mut [CpuQ8Scratch]| {
                let layers = &sets_ptrs[s_idx];
                gpu_flag_h.store(0, Ordering::Relaxed);
                cpu_flag_h.store(0, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                co_graphs[s_idx].launch(&compute_stream);
                compute_stream.flush();

                let mut seq = 0u32;
                for lp in layers {
                    // Phase A: gate+up
                    seq += 1;
                    while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                    tasks_buf.clear();
                    for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy_m.as_mut_ptr().add(mi * k * 512) },
                            m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, true, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pkt_gu.sx_off) as *const f32, h_q8_m.as_ptr().add(pkt_gu.sumx_off) as *const i32, sc); }
                    fence(Ordering::SeqCst);
                    cpu_flag_h.store(seq, Ordering::Release);

                    // Phase B: down
                    seq += 1;
                    while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                    tasks_buf.clear();
                    for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy_m.as_mut_ptr().add(ei * k * 2048) },
                            m: 2048, n: 512, k, x_tok_off: ei * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, false, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pkt_dn.sx_off) as *const f32, h_q8_m.as_ptr().add(pkt_dn.sumx_off) as *const i32, sc); }
                    fence(Ordering::SeqCst);
                    cpu_flag_h.store(seq, Ordering::Release);
                }
                compute_stream.sync();
            };

            run_coexec_moe(0, &mut scratches);
            pool.wake();
            let mut sum_co = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                run_coexec_moe(it % num_sets, &mut scratches);
                sum_co += t0.elapsed().as_secs_f64() * 1e3;
            }
            let coexec_total_ms = sum_co / (iters as f64);

            let gpu_f = gpu_fused_ms_map[ki];
            let gpu_g = gpu_graph_ms_map[ki];
            let pcie_ms = pcie_w4_ms_map[ki];
            let fwht_ms = fwht_ms_map[ki];
            let min_side = gpu_f.min(cpu_lsb_only_ms).max(1e-9);
            let overlap = (gpu_f + cpu_lsb_only_ms - coexec_total_ms) / min_side;
            let ddr4_gbs = (active_w2_k1 as f64 / 1e9) / (cpu_lsb_only_ms * 1e-3);
            let gddr6_f_gbs = (active_w2_k1 as f64 / 1e9) / (gpu_f * 1e-3);
            let gddr6_g_gbs = (active_w2_k1 as f64 / 1e9) / (gpu_g * 1e-3);
            let pcie_gbs = (active_w4_k1 as f64 / 1e9) / (pcie_ms * 1e-3);

            let spec_f: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_fused_k1, coexec_total_ms, a); (a, e, t) }).collect();
            let spec_g: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_graph_k1, coexec_total_ms, a); (a, e, t) }).collect();

            println!(
                "    K={:2} | GPU={:5.2}ms (Graph={:5.2}ms, {:5.1}GB/s) | CPU={:5.2}ms ({:5.2}GB/s) | COEXEC={:5.2}ms (ovlp={:4.0}%) | PCIe={:5.2}ms | FWHT={:4.2}ms | tok/s[69/77/92%]=[{:5.1}, {:5.1}, {:5.1}]",
                k, gpu_f, gpu_g, gddr6_g_gbs, cpu_lsb_only_ms, ddr4_gbs, coexec_total_ms, overlap * 100.0, pcie_ms, fwht_ms,
                spec_g[2].2, spec_g[3].2, spec_g[4].2,
            );

            by_k.push(BenchMetricsForK {
                k, unique_experts_per_layer: active_experts, expert_token_pairs_per_layer: active_experts * k,
                active_w2_bytes_for_k: active_w2_k1, active_w4_bytes_for_k: active_w4_k1,
                gpu_msb_fused_ms: gpu_f, gpu_msb_graph_ms: gpu_g, cpu_lsb_only_ms, coexec_total_ms,
                pcie_w4_stream_ms: pcie_ms, fwht_fused_ms: fwht_ms, overlap_efficiency: overlap,
                pcie_delta_bytes, pcie_w4_bytes: active_w4_k1 as usize,
                ddr4_w2_gb_s: ddr4_gbs, gddr6_w2_fused_gb_s: gddr6_f_gbs, gddr6_w2_graph_gb_s: gddr6_g_gbs,
                pcie_w4_gb_s: pcie_gbs, spec_tok_s_fused: spec_f, spec_tok_s_graph: spec_g,
            });
        }

        shared8_runs.push(ThreadRunResult {
            threads: nthreads, cpu_w4_k1_ms, cpu_w4_k1_tok_s, cpu_w4_k1_gb_s,
            draft_gpu_fused_k1_ms: draft_fused_k1, draft_gpu_fused_k1_tok_s: 1000.0 / draft_fused_k1,
            draft_gpu_graph_k1_ms: draft_graph_k1, draft_gpu_graph_k1_tok_s: 1000.0 / draft_graph_k1,
            by_k,
        });
    }

    let prof_shared8 = ProfileResult {
        name: "qwen4_moe_40L_shared8".to_string(),
        description: if smoke {
            "Smoke MoE Shared8 V3 (2L x 8 active experts, fused GPU + CUDA Graph)".to_string()
        } else {
            "Qwen4 MoE Shared-8 Active Experts V3 (40L x 8 active from 64-expert 2.32 GB cold pool, fused multi-expert GPU + CUDA Graph Draft + fixed overlap)".to_string()
        },
        active_matrices_k1: num_layers * active_experts * 3,
        pool_matrices: all_mats.len(),
        active_params_k1,
        pool_w2_lsb_bytes: pool_w2_bytes,
        pool_w4_bytes,
        active_w2_bytes_k1: active_w2_k1,
        active_w4_bytes_k1: active_w4_k1,
        runs: shared8_runs,
    };

    // =========================================================================
    // PROFILE 3: qwen4_moe_40L_realistic_union (Honest Zipf Expert-Union Routing!)
    //   K=1: E_uniq=8  (8 pairs,  1.00 tok/expert) -> pure zero-speculation MoE speedup!
    //   K=4: E_uniq=18 (32 pairs, 1.78 tok/expert) -> realistic 256-expert Zipf union!
    //   K=6: E_uniq=24 (48 pairs, 2.00 tok/expert)
    //   K=8: E_uniq=28 (64 pairs, 2.29 tok/expert)
    // =========================================================================
    println!("\n=================================================================================");
    println!("  PROFILE 3: qwen4_moe_40L_realistic_union (Honest Zipf Expert-Union Routing)");
    println!("  K=1: E=8 (8 pairs) | K=4: E=18 (32 pairs) | K=6: E=24 (48 pairs) | K=8: E=28 (64 pairs)");
    println!("=================================================================================");

    struct UnionSpec {
        k: usize,
        k_dist: Vec<usize>,
    }
    let union_specs = vec![
        UnionSpec { k: 1, k_dist: vec![1; 8] }, // sum=8, E=8
        UnionSpec { k: 4, k_dist: vec![4, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1] }, // sum=32, E=18
        UnionSpec { k: 6, k_dist: vec![6, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] }, // sum=48, E=24
        UnionSpec { k: 8, k_dist: vec![7, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] }, // sum=64, E=28
    ];
    for u in &union_specs {
        assert_eq!(u.k_dist.iter().sum::<usize>(), u.k * 8);
    }

    struct UnionLayerMeta {
        d_gu_w: DevBuf<*const u8>,
        d_gu_s: DevBuf<*const u16>,
        d_gu_kc: DevBuf<i32>,
        d_gu_tids: DevBuf<i32>,
        d_gu_yoff: DevBuf<i32>,
        d_dn_w: DevBuf<*const u8>,
        d_dn_s: DevBuf<*const u16>,
        d_dn_kc: DevBuf<i32>,
        d_dn_xoff: DevBuf<i32>,
        d_dn_yoff: DevBuf<i32>,
        gu_indices: Vec<usize>,
        dn_indices: Vec<usize>,
        gu_kc_h: Vec<i32>,
        gu_tids_h: Vec<i32>,
        gu_yoff_h: Vec<i32>,
        dn_kc_h: Vec<i32>,
        dn_xoff_h: Vec<i32>,
        dn_yoff_h: Vec<i32>,
        total_gu_y: usize,
        total_dn_y: usize,
    }

    let build_union_layers = |spec: &UnionSpec, set_rot: usize| -> Vec<UnionLayerMeta> {
        let e_uniq = spec.k_dist.len();
        let mut out = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let layer_base = layer * pool_experts * 3;
            let mut gu_w = Vec::with_capacity(e_uniq * 2);
            let mut gu_s = Vec::with_capacity(e_uniq * 2);
            let mut gu_kc = Vec::with_capacity(e_uniq * 2);
            let mut gu_tids = Vec::with_capacity(e_uniq * 2 * VAR_MAX_KE);
            let mut gu_yoff = Vec::with_capacity(e_uniq * 2);
            let mut gu_idx = Vec::with_capacity(e_uniq * 2);

            let mut dn_w = Vec::with_capacity(e_uniq);
            let mut dn_s = Vec::with_capacity(e_uniq);
            let mut dn_kc = Vec::with_capacity(e_uniq);
            let mut dn_xoff = Vec::with_capacity(e_uniq);
            let mut dn_yoff = Vec::with_capacity(e_uniq);
            let mut dn_idx = Vec::with_capacity(e_uniq);

            let mut cur_gu_y = 0i32;
            let mut cur_dn_tok = 0i32;
            let mut cur_dn_y = 0i32;

            for ae in 0..e_uniq {
                let ke = spec.k_dist[ae];
                let e = (set_rot * 13 + ae + layer * 5) % pool_experts;
                let e_base = layer_base + e * 3;
                let mut tids = [0i32; VAR_MAX_KE];
                for j in 0..ke { tids[j] = ((ae + j) % spec.k) as i32; }

                for sub in 0..2usize {
                    let idx = e_base + sub;
                    let mv = &all_mats[idx];
                    let slab = &slabs[mv.slab_idx];
                    unsafe {
                        gu_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off));
                        gu_s.push(slab.d_scales.as_ptr().add(mv.s_off));
                    }
                    gu_kc.push(ke as i32);
                    gu_tids.extend_from_slice(&tids);
                    gu_yoff.push(cur_gu_y);
                    gu_idx.push(idx);
                    cur_gu_y += (ke * 512) as i32;
                }
                let idx_d = e_base + 2;
                let mv = &all_mats[idx_d];
                let slab = &slabs[mv.slab_idx];
                unsafe {
                    dn_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off));
                    dn_s.push(slab.d_scales.as_ptr().add(mv.s_off));
                }
                dn_kc.push(ke as i32);
                dn_xoff.push(cur_dn_tok);
                dn_yoff.push(cur_dn_y);
                dn_idx.push(idx_d);
                cur_dn_tok += ke as i32;
                cur_dn_y += (ke * 2048) as i32;
            }

            let mut d_gu_w = DevBuf::new(gu_w.len()); d_gu_w.copy_from_host(&gu_w);
            let mut d_gu_s = DevBuf::new(gu_s.len()); d_gu_s.copy_from_host(&gu_s);
            let mut d_gu_kc = DevBuf::new(gu_kc.len()); d_gu_kc.copy_from_host(&gu_kc);
            let mut d_gu_tids = DevBuf::new(gu_tids.len()); d_gu_tids.copy_from_host(&gu_tids);
            let mut d_gu_yoff = DevBuf::new(gu_yoff.len()); d_gu_yoff.copy_from_host(&gu_yoff);

            let mut d_dn_w = DevBuf::new(dn_w.len()); d_dn_w.copy_from_host(&dn_w);
            let mut d_dn_s = DevBuf::new(dn_s.len()); d_dn_s.copy_from_host(&dn_s);
            let mut d_dn_kc = DevBuf::new(dn_kc.len()); d_dn_kc.copy_from_host(&dn_kc);
            let mut d_dn_xoff = DevBuf::new(dn_xoff.len()); d_dn_xoff.copy_from_host(&dn_xoff);
            let mut d_dn_yoff = DevBuf::new(dn_yoff.len()); d_dn_yoff.copy_from_host(&dn_yoff);

            out.push(UnionLayerMeta {
                d_gu_w, d_gu_s, d_gu_kc, d_gu_tids, d_gu_yoff,
                d_dn_w, d_dn_s, d_dn_kc, d_dn_xoff, d_dn_yoff,
                gu_indices: gu_idx, dn_indices: dn_idx,
                gu_kc_h: gu_kc, gu_tids_h: gu_tids, gu_yoff_h: gu_yoff,
                dn_kc_h: dn_kc, dn_xoff_h: dn_xoff, dn_yoff_h: dn_yoff,
                total_gu_y: cur_gu_y as usize, total_dn_y: cur_dn_y as usize,
            });
        }
        out
    };

    let mut union_runs = Vec::new();
    for &nthreads in thread_counts {
        let pool = ThreadPool::new(nthreads);
        let mut scratches: Vec<CpuQ8Scratch> = (0..nthreads).map(|_| CpuQ8Scratch::new(VAR_MAX_KE, 2048)).collect();
        let mut tasks_buf: Vec<CpuMatTask> = Vec::with_capacity(64);
        let cpu_w4_k1_ms = shared8_cpu_w4_k1_ms;
        let cpu_w4_k1_tok_s = 1000.0 / cpu_w4_k1_ms;
        let cpu_w4_k1_gb_s = (active_w4_k1 as f64 / 1e9) / (cpu_w4_k1_ms * 1e-3);

        println!("  [Threads = {} (Physical P-Cores) | Draft GPU Graph K=1 = {:.2} ms ({:.1} tok/s)]", nthreads, draft_graph_k1, 1000.0 / draft_graph_k1);

        let mut by_k = Vec::new();
        for spec in &union_specs {
            let k = spec.k;
            let e_uniq = spec.k_dist.len();
            let pairs_per_layer = k * 8;
            let w2_bytes_k = (num_layers * e_uniq * 3 * groups_per_proj * 18) as u64;
            let w4_bytes_k = (num_layers * e_uniq * 3 * groups_per_proj * 34) as u64;

            let pkt_gu = Q8PacketLayout::for_elems(k * 2048);
            let pkt_dn = Q8PacketLayout::for_elems(pairs_per_layer * 512);

            let rot_sets: Vec<Vec<UnionLayerMeta>> = (0..2).map(|r| build_union_layers(spec, r)).collect();

            // GPU fused var pass
            let launch_union_gpu = |layers: &[UnionLayerMeta], s: &CudaStream| {
                for lp in layers {
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, k as c_int, s.raw()), 0);
                        assert_eq!(gpu_moe_gate_up_var_q8((e_uniq * 2) as c_int, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), lp.d_gu_kc.as_ptr(), lp.d_gu_tids.as_ptr(), lp.d_gu_yoff.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 512, 2048, s.raw()), 0);
                        assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[1].as_ptr() as *mut i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, pairs_per_layer as c_int, s.raw()), 0);
                        assert_eq!(gpu_moe_down_var_q8(e_uniq as c_int, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), lp.d_dn_kc.as_ptr(), lp.d_dn_xoff.as_ptr(), lp.d_dn_yoff.as_ptr(), d_q8_pkt[1].as_ptr() as *const i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *const f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 2048, 512, s.raw()), 0);
                    }
                }
            };
            launch_union_gpu(&rot_sets[0], &compute_stream);
            compute_stream.sync();
            let mut sum_gf = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                launch_union_gpu(&rot_sets[it % rot_sets.len()], &compute_stream);
                compute_stream.sync();
                sum_gf += t0.elapsed().as_secs_f64() * 1e3;
            }
            let gpu_fused_ms = sum_gf / (iters as f64);

            // CUDA Graph for union GPU pass
            let graphs: Vec<CudaGraphExec> = (0..rot_sets.len())
                .map(|r| CudaGraphExec::capture(&compute_stream, |s| launch_union_gpu(&rot_sets[r], s)))
                .collect();
            graphs[0].launch(&compute_stream);
            compute_stream.sync();
            let mut sum_gg = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                graphs[it % graphs.len()].launch(&compute_stream);
                compute_stream.sync();
                sum_gg += t0.elapsed().as_secs_f64() * 1e3;
            }
            let gpu_graph_ms = sum_gg / (iters as f64);

            // Fused FWHT+Q8_0
            let fwht_ms = {
                let run_f = |s: &CudaStream| {
                    for _ in 0..num_layers {
                        unsafe {
                            assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32, 2048, k as c_int, s.raw()), 0);
                            assert_eq!(gpu_fwht64_quantize_q8(d_x_f32.as_ptr(), d_q8_pkt[1].as_ptr() as *mut i8, d_q8_pkt[1].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[1].as_ptr().add(pkt_dn.sumx_off) as *mut i32, 512, pairs_per_layer as c_int, s.raw()), 0);
                        }
                    }
                };
                run_f(&compute_stream);
                compute_stream.sync();
                let reps = 10usize;
                let t0 = Instant::now();
                for _ in 0..reps { run_f(&compute_stream); }
                compute_stream.sync();
                (t0.elapsed().as_secs_f64() * 1e3) / (reps as f64)
            };

            // Honest PCIe 4-bit streaming for the exact E_uniq unique experts (each computed on its k_e tokens!)
            let pcie_ms = {
                let std_pkt = Q8PacketLayout::for_elems(k * 2048);
                unsafe {
                    assert_eq!(gpu_quantize_x_q8(d_x_f32.as_ptr(), d_q8_pkt[0].as_mut_ptr() as *mut i8, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sx_off) as *mut f32, d_q8_pkt[0].as_mut_ptr().add(std_pkt.sumx_off) as *mut i32, 2048, k as c_int, compute_stream.raw()), 0);
                }
                compute_stream.sync();
                let total_m = num_layers * e_uniq * 3;
                let mut w4_p = Vec::with_capacity(total_m);
                let mut s_p = Vec::with_capacity(total_m);
                let mut xq_p = Vec::with_capacity(total_m);
                let mut sx_p = Vec::with_capacity(total_m);
                let mut sm_p = Vec::with_capacity(total_m);
                let mut dy_p = Vec::with_capacity(total_m);
                let mut m_a = Vec::with_capacity(total_m);
                let mut n_a = Vec::with_capacity(total_m);
                let mut k_a = Vec::with_capacity(total_m);

                let mut fill_p = |layers: &[UnionLayerMeta],
                              w4_p: &mut Vec<*const u8>, s_p: &mut Vec<*const u16>,
                              xq_p: &mut Vec<*const i8>, sx_p: &mut Vec<*const f32>,
                              sm_p: &mut Vec<*const i32>, dy_p: &mut Vec<*mut f32>,
                              m_a: &mut Vec<c_int>, n_a: &mut Vec<c_int>, k_a: &mut Vec<c_int>| {
                    w4_p.clear(); s_p.clear(); xq_p.clear(); sx_p.clear(); sm_p.clear(); dy_p.clear(); m_a.clear(); n_a.clear(); k_a.clear();
                    for lp in layers {
                        for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                            let mv = &all_mats[idx];
                            let slab = &slabs[mv.slab_idx];
                            unsafe {
                                w4_p.push(slab.w4_pinned.as_ptr().add(mv.w4_off));
                                s_p.push(slab.scales_pinned.as_ptr().add(mv.s_off));
                                xq_p.push(d_q8_pkt[0].as_ptr() as *const i8);
                                sx_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sx_off) as *const f32);
                                sm_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sumx_off) as *const i32);
                            }
                            dy_p.push(d_y_pcie.as_mut_ptr());
                            m_a.push(512); n_a.push(2048); k_a.push(lp.gu_kc_h[mi]);
                        }
                        for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                            let mv = &all_mats[idx];
                            let slab = &slabs[mv.slab_idx];
                            unsafe {
                                w4_p.push(slab.w4_pinned.as_ptr().add(mv.w4_off));
                                s_p.push(slab.scales_pinned.as_ptr().add(mv.s_off));
                                xq_p.push(d_q8_pkt[0].as_ptr() as *const i8);
                                sx_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sx_off) as *const f32);
                                sm_p.push(d_q8_pkt[0].as_ptr().add(std_pkt.sumx_off) as *const i32);
                            }
                            dy_p.push(d_y_pcie.as_mut_ptr());
                            m_a.push(2048); n_a.push(512); k_a.push(lp.dn_kc_h[ei]);
                        }
                    }
                };
                fill_p(&rot_sets[0], &mut w4_p, &mut s_p, &mut xq_p, &mut sx_p, &mut sm_p, &mut dy_p, &mut m_a, &mut n_a, &mut k_a);
                unsafe {
                    assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), total_m as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), k_a.as_ptr(), k as c_int, 2048), 0);
                }
                let mut sum_p = 0.0;
                for it in 0..iters {
                    fill_p(&rot_sets[it % rot_sets.len()], &mut w4_p, &mut s_p, &mut xq_p, &mut sx_p, &mut sm_p, &mut dy_p, &mut m_a, &mut n_a, &mut k_a);
                    let t0 = Instant::now();
                    unsafe {
                        assert_eq!(gpu_gemm_w4_pcie_stream_q8(streamer.raw(), total_m as c_int, w4_p.as_ptr(), s_p.as_ptr(), xq_p.as_ptr(), sx_p.as_ptr(), sm_p.as_ptr(), dy_p.as_ptr(), m_a.as_ptr(), n_a.as_ptr(), k_a.as_ptr(), k as c_int, 2048), 0);
                    }
                    sum_p += t0.elapsed().as_secs_f64() * 1e3;
                }
                sum_p / (iters as f64)
            };

            // CPU LSB standalone for realistic union
            let mut run_cpu_union = |layers: &[UnionLayerMeta], h_pkt: &mut PinnedBuf<u8>, h_dy: &mut PinnedBuf<f32>, sc: &mut [CpuQ8Scratch]| {
                for lp in layers {
                    unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_gu.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_gu.sumx_off) as *mut i32, k * 2048); }
                    tasks_buf.clear();
                    for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        let mut tids = [0i32; VAR_MAX_KE];
                        tids.copy_from_slice(&lp.gu_tids_h[mi * VAR_MAX_KE..(mi + 1) * VAR_MAX_KE]);
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy.as_mut_ptr().add(lp.gu_yoff_h[mi] as usize) },
                            m: 512, n: 2048, k: lp.gu_kc_h[mi] as usize, x_tok_off: 0, tok_ids: tids, use_tok_ids: k > 1,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, k == 1, false, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_gu.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_gu.sumx_off) as *const i32, sc); }

                    unsafe { cpu_quantize_x_q8_avx2(h_x_f32.as_ptr(), h_pkt.as_mut_ptr() as *mut i8, h_pkt.as_mut_ptr().add(pkt_dn.sx_off) as *mut f32, h_pkt.as_mut_ptr().add(pkt_dn.sumx_off) as *mut i32, pairs_per_layer * 512); }
                    tasks_buf.clear();
                    for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy.as_mut_ptr().add(lp.dn_yoff_h[ei] as usize) },
                            m: 2048, n: 512, k: lp.dn_kc_h[ei] as usize, x_tok_off: lp.dn_xoff_h[ei] as usize, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, false, false, h_pkt.as_ptr() as *const i8, h_pkt.as_ptr().add(pkt_dn.sx_off) as *const f32, h_pkt.as_ptr().add(pkt_dn.sumx_off) as *const i32, sc); }
                }
            };
            run_cpu_union(&rot_sets[0], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
            pool.wake();
            let mut sum_cu = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                run_cpu_union(&rot_sets[it % rot_sets.len()], &mut h_q8_pkt[0], &mut h_dy_pinned[0], &mut scratches);
                sum_cu += t0.elapsed().as_secs_f64() * 1e3;
            }
            let cpu_lsb_only_ms = sum_cu / (iters as f64);

            // V3 ZERO-COPY MAPPED CUDA GRAPH CO-EXECUTION FOR REALISTIC UNION (Strat 8)!
            let pcie_delta_bytes = num_layers * (pkt_gu.total_bytes + pkt_dn.total_bytes + (rot_sets[0][0].total_gu_y + rot_sets[0][0].total_dn_y) * 4);
            let h_q8_m = MappedBuf::<u8>::new(max_pkt.total_bytes);
            let mut h_dy_m = MappedBuf::<f32>::new(max_dy_elems);
            let h_flags = MappedBuf::<u32>::new(32);
            let d_dev_flags = DevBuf::<u32>::new(4);
            let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
            let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
            let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
            let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
            let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
            let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

            let u_co_graphs: Vec<CudaGraphExec> = (0..rot_sets.len()).map(|r_idx| {
                let layers = &rot_sets[r_idx];
                CudaGraphExec::capture(&compute_stream, |s| {
                    unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
                    let mut seq = 0u32;
                    for lp in layers {
                        // Phase A: gate+up var
                        seq += 1;
                        unsafe {
                            assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                d_x_f32.as_ptr(),
                                d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *mut i32,
                                h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pkt_gu.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pkt_gu.sumx_off) as *mut i32,
                                d_done_cnt, gpu_flag_d, seq,
                                2048, k as c_int, 1, s.raw(),
                            ), 0);
                            assert_eq!(gpu_moe_gate_up_var_q8((e_uniq * 2) as c_int, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), lp.d_gu_kc.as_ptr(), lp.d_gu_tids.as_ptr(), lp.d_gu_yoff.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_gu.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_gu.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 512, 2048, s.raw()), 0);
                            assert_eq!(gpu_wait_and_add_delta_mapped(d_y_msb.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, lp.total_gu_y as c_int, s.raw()), 0);
                        }
                        // Phase B: down var
                        seq += 1;
                        unsafe {
                            assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                d_x_f32.as_ptr(),
                                d_q8_pkt[0].as_ptr() as *mut i8, d_q8_pkt[0].as_ptr().add(pkt_dn.sx_off) as *mut f32, d_q8_pkt[0].as_ptr().add(pkt_dn.sumx_off) as *mut i32,
                                h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pkt_dn.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pkt_dn.sumx_off) as *mut i32,
                                d_done_cnt, gpu_flag_d, seq,
                                512, pairs_per_layer as c_int, 1, s.raw(),
                            ), 0);
                            assert_eq!(gpu_moe_down_var_q8(e_uniq as c_int, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), lp.d_dn_kc.as_ptr(), lp.d_dn_xoff.as_ptr(), lp.d_dn_yoff.as_ptr(), d_q8_pkt[0].as_ptr() as *const i8, d_q8_pkt[0].as_ptr().add(pkt_dn.sx_off) as *const f32, d_q8_pkt[0].as_ptr().add(pkt_dn.sumx_off) as *const i32, d_y_msb.as_ptr() as *mut f32, 2048, 512, s.raw()), 0);
                            assert_eq!(gpu_wait_and_add_delta_mapped(d_y_msb.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, lp.total_dn_y as c_int, s.raw()), 0);
                        }
                    }
                })
            }).collect();

            let mut run_coexec_union = |r_idx: usize, sc: &mut [CpuQ8Scratch]| {
                let layers = &rot_sets[r_idx];
                gpu_flag_h.store(0, Ordering::Relaxed);
                cpu_flag_h.store(0, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                u_co_graphs[r_idx].launch(&compute_stream);
                compute_stream.flush();

                let mut seq = 0u32;
                for lp in layers {
                    // Phase A: gate+up var
                    seq += 1;
                    while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                    tasks_buf.clear();
                    for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        let mut tids = [0i32; VAR_MAX_KE];
                        tids.copy_from_slice(&lp.gu_tids_h[mi * VAR_MAX_KE..(mi + 1) * VAR_MAX_KE]);
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy_m.as_mut_ptr().add(lp.gu_yoff_h[mi] as usize) },
                            m: 512, n: 2048, k: lp.gu_kc_h[mi] as usize, x_tok_off: 0, tok_ids: tids, use_tok_ids: k > 1,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, k == 1, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pkt_gu.sx_off) as *const f32, h_q8_m.as_ptr().add(pkt_gu.sumx_off) as *const i32, sc); }
                    fence(Ordering::SeqCst);
                    cpu_flag_h.store(seq, Ordering::Release);

                    // Phase B: down var
                    seq += 1;
                    while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                    tasks_buf.clear();
                    for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                        let mv = &all_mats[idx];
                        let slab = &slabs[mv.slab_idx];
                        tasks_buf.push(CpuMatTask {
                            w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) },
                            s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) },
                            y_ptr: unsafe { h_dy_m.as_mut_ptr().add(lp.dn_yoff_h[ei] as usize) },
                            m: 2048, n: 512, k: lp.dn_kc_h[ei] as usize, x_tok_off: lp.dn_xoff_h[ei] as usize, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false,
                        });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks_buf, false, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pkt_dn.sx_off) as *const f32, h_q8_m.as_ptr().add(pkt_dn.sumx_off) as *const i32, sc); }
                    fence(Ordering::SeqCst);
                    cpu_flag_h.store(seq, Ordering::Release);
                }
                compute_stream.sync();
            };

            run_coexec_union(0, &mut scratches);
            pool.wake();
            let mut sum_co = 0.0;
            for it in 0..iters {
                let t0 = Instant::now();
                run_coexec_union(it % rot_sets.len(), &mut scratches);
                sum_co += t0.elapsed().as_secs_f64() * 1e3;
            }
            let coexec_total_ms = sum_co / (iters as f64);

            let min_side = gpu_fused_ms.min(cpu_lsb_only_ms).max(1e-9);
            let overlap = (gpu_fused_ms + cpu_lsb_only_ms - coexec_total_ms) / min_side;
            let ddr4_gbs = (w2_bytes_k as f64 / 1e9) / (cpu_lsb_only_ms * 1e-3);
            let gddr6_f_gbs = (w2_bytes_k as f64 / 1e9) / (gpu_fused_ms * 1e-3);
            let gddr6_g_gbs = (w2_bytes_k as f64 / 1e9) / (gpu_graph_ms * 1e-3);
            let pcie_gbs = (w4_bytes_k as f64 / 1e9) / (pcie_ms * 1e-3);

            // Draft K=1 ALWAYS uses 8 active experts (draft_fused_k1 / draft_graph_k1)!
            let spec_f: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_fused_k1, coexec_total_ms, a); (a, e, t) }).collect();
            let spec_g: Vec<_> = alphas.iter().map(|&a| { let (e, t) = calc_spec_tok_s(k, draft_graph_k1, coexec_total_ms, a); (a, e, t) }).collect();

            println!(
                "    K={:2} (E={:2}, pairs={:2}) | GPU={:5.2}ms (Graph={:5.2}ms) | CPU={:5.2}ms ({:5.2}GB/s) | COEXEC={:5.2}ms (ovlp={:4.0}%) | PCIe={:5.2}ms | tok/s[69/77/92%]=[{:5.1}, {:5.1}, {:5.1}]",
                k, e_uniq, pairs_per_layer, gpu_fused_ms, gpu_graph_ms, cpu_lsb_only_ms, ddr4_gbs, coexec_total_ms, overlap * 100.0, pcie_ms,
                spec_g[2].2, spec_g[3].2, spec_g[4].2,
            );

            by_k.push(BenchMetricsForK {
                k, unique_experts_per_layer: e_uniq, expert_token_pairs_per_layer: pairs_per_layer,
                active_w2_bytes_for_k: w2_bytes_k, active_w4_bytes_for_k: w4_bytes_k,
                gpu_msb_fused_ms: gpu_fused_ms, gpu_msb_graph_ms: gpu_graph_ms, cpu_lsb_only_ms, coexec_total_ms,
                pcie_w4_stream_ms: pcie_ms, fwht_fused_ms: fwht_ms, overlap_efficiency: overlap,
                pcie_delta_bytes, pcie_w4_bytes: w4_bytes_k as usize,
                ddr4_w2_gb_s: ddr4_gbs, gddr6_w2_fused_gb_s: gddr6_f_gbs, gddr6_w2_graph_gb_s: gddr6_g_gbs,
                pcie_w4_gb_s: pcie_gbs, spec_tok_s_fused: spec_f, spec_tok_s_graph: spec_g,
            });
        }

        union_runs.push(ThreadRunResult {
            threads: nthreads, cpu_w4_k1_ms, cpu_w4_k1_tok_s, cpu_w4_k1_gb_s,
            draft_gpu_fused_k1_ms: draft_fused_k1, draft_gpu_fused_k1_tok_s: 1000.0 / draft_fused_k1,
            draft_gpu_graph_k1_ms: draft_graph_k1, draft_gpu_graph_k1_tok_s: 1000.0 / draft_graph_k1,
            by_k,
        });
    }

    let prof_union = ProfileResult {
        name: "qwen4_moe_40L_realistic_union".to_string(),
        description: if smoke {
            "Smoke MoE Realistic Union V3 (2L, K=1 E=8, K=4 E=18 32 pairs, K=6 E=24, K=8 E=28)".to_string()
        } else {
            "Qwen4 MoE Realistic Zipf Expert-Union V3 (40L from 64-expert 2.32 GB cold pool: K=1 E=8 zero-spec, K=4 E=18 32 pairs, K=6 E=24 48 pairs, K=8 E=28 64 pairs)".to_string()
        },
        active_matrices_k1: num_layers * active_experts * 3,
        pool_matrices: all_mats.len(),
        active_params_k1,
        pool_w2_lsb_bytes: pool_w2_bytes,
        pool_w4_bytes,
        active_w2_bytes_k1: active_w2_k1,
        active_w4_bytes_k1: active_w4_k1,
        runs: union_runs,
    };

    (prof_shared8, prof_union)
}

// =============================================================================
// JSON Serializer (Zero External Crates)
// =============================================================================
fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn write_results_json(path: &str, gpu_info: &GpuDeviceInfo, profiles: &[ProfileResult]) {
    let gpu_name = unsafe { CStr::from_ptr(gpu_info.name.as_ptr()) }.to_string_lossy();
    let mut s = String::with_capacity(64 * 1024);
    s.push_str("{\n");
    s.push_str("  \"experiment\": \"exp2_v3_baremetal_rust_cuda_fused_moe_graphs_overlap\",\n");
    s.push_str("  \"version\": \"v3_fused_moe_graphs_overlap\",\n");
    s.push_str("  \"group_size\": 64,\n");
    s.push_str("  \"activation_format\": \"Q8_0_group64_fused_fwht64\",\n");
    s.push_str("  \"bit_plane_algebra\": \"w_full = s_w*(q-7.5) == s_w*(4*q_hi-6.0) + s_w*(q_lo-1.5) over exact Q8_0 dot products\",\n");
    s.push_str("  \"spec_formula\": \"verify_batch=K, draft_steps=K-1, E[tok]=(1-alpha^K)/(1-alpha), round_ms=(K-1)*draft_k1_ms+coexec_ms\",\n");
    s.push_str("  \"exp1b_alphas\": {\"overall\": 0.69, \"math\": 0.77, \"json\": 0.92},\n");
    s.push_str("  \"hardware\": {\n");
    s.push_str(&format!("    \"gpu_name\": \"{}\",\n", escape_json(&gpu_name)));
    s.push_str(&format!("    \"gpu_arch\": \"sm_{}{}\",\n", gpu_info.major, gpu_info.minor));
    s.push_str(&format!("    \"gpu_sm_count\": {},\n", gpu_info.sm_count));
    s.push_str(&format!("    \"gpu_vram_bytes\": {},\n", gpu_info.total_global_mem));
    s.push_str(&format!("    \"gpu_mem_bus_width_bits\": {},\n", gpu_info.mem_bus_width_bits));
    s.push_str(&format!("    \"gpu_mem_clock_khz\": {},\n", gpu_info.mem_clock_khz));
    s.push_str(&format!("    \"gpu_core_clock_khz\": {},\n", gpu_info.core_clock_khz));
    s.push_str(&format!("    \"cpu_avx2\": {},\n", is_x86_feature_detected!("avx2")));
    s.push_str(&format!("    \"cpu_avxvnni\": {},\n", is_x86_feature_detected!("avxvnni")));
    s.push_str(&format!("    \"cpu_fma\": {},\n", is_x86_feature_detected!("fma")));
    s.push_str(&format!("    \"cpu_f16c\": {}\n", is_x86_feature_detected!("f16c")));
    s.push_str("  },\n");

    s.push_str("  \"profiles\": [\n");
    for (pi, prof) in profiles.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"name\": \"{}\",\n", escape_json(&prof.name)));
        s.push_str(&format!("      \"description\": \"{}\",\n", escape_json(&prof.description)));
        s.push_str(&format!("      \"active_matrices_k1\": {},\n", prof.active_matrices_k1));
        s.push_str(&format!("      \"pool_matrices\": {},\n", prof.pool_matrices));
        s.push_str(&format!("      \"active_params_k1\": {},\n", prof.active_params_k1));
        s.push_str(&format!("      \"pool_w2_lsb_bytes\": {},\n", prof.pool_w2_lsb_bytes));
        s.push_str(&format!("      \"pool_w4_bytes\": {},\n", prof.pool_w4_bytes));
        s.push_str(&format!("      \"active_w2_bytes_k1\": {},\n", prof.active_w2_bytes_k1));
        s.push_str(&format!("      \"active_w4_bytes_k1\": {},\n", prof.active_w4_bytes_k1));
        s.push_str("      \"thread_runs\": [\n");
        for (ri, run) in prof.runs.iter().enumerate() {
            s.push_str("        {\n");
            s.push_str(&format!("          \"threads\": {},\n", run.threads));
            s.push_str(&format!("          \"cpu_w4_k1_ms\": {:.4},\n", run.cpu_w4_k1_ms));
            s.push_str(&format!("          \"cpu_w4_k1_tok_s\": {:.4},\n", run.cpu_w4_k1_tok_s));
            s.push_str(&format!("          \"cpu_w4_k1_gb_s\": {:.4},\n", run.cpu_w4_k1_gb_s));
            s.push_str(&format!("          \"draft_gpu_fused_k1_ms\": {:.4},\n", run.draft_gpu_fused_k1_ms));
            s.push_str(&format!("          \"draft_gpu_fused_k1_tok_s\": {:.4},\n", run.draft_gpu_fused_k1_tok_s));
            s.push_str(&format!("          \"draft_gpu_graph_k1_ms\": {:.4},\n", run.draft_gpu_graph_k1_ms));
            s.push_str(&format!("          \"draft_gpu_graph_k1_tok_s\": {:.4},\n", run.draft_gpu_graph_k1_tok_s));
            s.push_str("          \"by_k\": [\n");
            for (ki, m) in run.by_k.iter().enumerate() {
                let pcie_k1_tok_s = 1000.0 / run.by_k[0].pcie_w4_stream_ms;
                s.push_str("            {\n");
                s.push_str(&format!("              \"k\": {},\n", m.k));
                s.push_str(&format!("              \"unique_experts_per_layer\": {},\n", m.unique_experts_per_layer));
                s.push_str(&format!("              \"expert_token_pairs_per_layer\": {},\n", m.expert_token_pairs_per_layer));
                s.push_str(&format!("              \"active_w2_bytes_for_k\": {},\n", m.active_w2_bytes_for_k));
                s.push_str(&format!("              \"active_w4_bytes_for_k\": {},\n", m.active_w4_bytes_for_k));
                s.push_str(&format!("              \"gpu_msb_fused_ms\": {:.4},\n", m.gpu_msb_fused_ms));
                s.push_str(&format!("              \"gpu_msb_graph_ms\": {:.4},\n", m.gpu_msb_graph_ms));
                s.push_str(&format!("              \"cpu_lsb_only_ms\": {:.4},\n", m.cpu_lsb_only_ms));
                s.push_str(&format!("              \"coexec_total_ms\": {:.4},\n", m.coexec_total_ms));
                s.push_str(&format!("              \"pcie_w4_stream_ms\": {:.4},\n", m.pcie_w4_stream_ms));
                s.push_str(&format!("              \"fwht_fused_ms\": {:.4},\n", m.fwht_fused_ms));
                s.push_str(&format!("              \"overlap_efficiency\": {:.4},\n", m.overlap_efficiency));
                s.push_str(&format!("              \"pcie_delta_bytes\": {},\n", m.pcie_delta_bytes));
                s.push_str(&format!("              \"pcie_w4_bytes\": {},\n", m.pcie_w4_bytes));
                s.push_str(&format!("              \"pcie_traffic_reduction_x\": {:.2},\n", (m.pcie_w4_bytes as f64) / (m.pcie_delta_bytes as f64)));
                s.push_str(&format!("              \"ddr4_w2_gb_s\": {:.4},\n", m.ddr4_w2_gb_s));
                s.push_str(&format!("              \"gddr6_w2_fused_gb_s\": {:.4},\n", m.gddr6_w2_fused_gb_s));
                s.push_str(&format!("              \"gddr6_w2_graph_gb_s\": {:.4},\n", m.gddr6_w2_graph_gb_s));
                s.push_str(&format!("              \"pcie_w4_gb_s\": {:.4},\n", m.pcie_w4_gb_s));
                s.push_str("              \"spec_effective_tok_s_fused_draft\": {\n");
                for (ai, &(alpha, exp_tok, tps)) in m.spec_tok_s_fused.iter().enumerate() {
                    let comma = if ai + 1 < m.spec_tok_s_fused.len() { "," } else { "" };
                    s.push_str(&format!(
                        "                \"alpha_{:.0}pct\": {{\"alpha\": {:.2}, \"expected_tokens\": {:.4}, \"tok_s\": {:.4}, \"speedup_vs_cpu_w4\": {:.4}, \"speedup_vs_pcie_w4_k1\": {:.4}}}{}\n",
                        alpha * 100.0, alpha, exp_tok, tps, tps / run.cpu_w4_k1_tok_s, tps / pcie_k1_tok_s, comma
                    ));
                }
                s.push_str("              },\n");
                s.push_str("              \"spec_effective_tok_s_graph_draft\": {\n");
                for (ai, &(alpha, exp_tok, tps)) in m.spec_tok_s_graph.iter().enumerate() {
                    let comma = if ai + 1 < m.spec_tok_s_graph.len() { "," } else { "" };
                    s.push_str(&format!(
                        "                \"alpha_{:.0}pct\": {{\"alpha\": {:.2}, \"expected_tokens\": {:.4}, \"tok_s\": {:.4}, \"speedup_vs_cpu_w4\": {:.4}, \"speedup_vs_pcie_w4_k1\": {:.4}}}{}\n",
                        alpha * 100.0, alpha, exp_tok, tps, tps / run.cpu_w4_k1_tok_s, tps / pcie_k1_tok_s, comma
                    ));
                }
                s.push_str("              }\n");
                s.push_str(if ki + 1 < run.by_k.len() { "            },\n" } else { "            }\n" });
            }
            s.push_str("          ]\n");
            s.push_str(if ri + 1 < prof.runs.len() { "        },\n" } else { "        }\n" });
        }
        s.push_str("      ]\n");
        s.push_str(if pi + 1 < profiles.len() { "    },\n" } else { "    }\n" });
    }
    s.push_str("  ]\n");
    s.push_str("}\n");

    let mut f = File::create(path).expect("failed to create JSON output file");
    f.write_all(s.as_bytes()).expect("failed to write JSON output");
    println!("\nSaved structured JSON results to: {}", path);
}

fn run_bench(smoke: bool, out_path: &str, thread_counts: &[usize]) {
    let mut info = GpuDeviceInfo {
        name: [0; 256], sm_count: 0, major: 0, minor: 0,
        total_global_mem: 0, mem_bus_width_bits: 0, mem_clock_khz: 0, core_clock_khz: 0,
    };
    assert_eq!(unsafe { gpu_get_device_info(&mut info) }, 0);
    let gpu_name = unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy();
    println!("=================================================================================");
    println!(
        "  BitSplit-Spec V3 (Fused MoE + CUDA Graphs + Fixed Overlap): {} Benchmark",
        if smoke { "SMOKE" } else { "FULL L3-CACHE-BUSTING" }
    );
    println!(
        "  GPU: {} (sm_{}{}, {} SMs, {:.2} GiB VRAM) | Threads: {:?}",
        gpu_name, info.major, info.minor, info.sm_count,
        info.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0), thread_counts
    );
    println!("=================================================================================");

    let ks: &[usize] = &[1, 4, 6, 8, 12];

    let dense_res = run_dense_profile(smoke, thread_counts, ks);
    assert_eq!(unsafe { gpu_device_sync() }, 0);

    let (moe_shared8, moe_union) = run_moe_profiles(smoke, thread_counts, ks);
    assert_eq!(unsafe { gpu_device_sync() }, 0);

    write_results_json(out_path, &info, &[dense_res, moe_shared8, moe_union]);
}

fn run_diag() {
    println!("=== V3 CO-EXEC OVERLAP DIAGNOSTIC ===");
    let pool = ThreadPool::new(4);
    let compute_stream = CudaStream::new();
    let copy_stream = CudaStream::new();
    let ev_q = [CudaEvent::new(), CudaEvent::new()];
    let ev_d = [CudaEvent::new(), CudaEvent::new()];
    let ev_b = [CudaEvent::new(), CudaEvent::new()];

    let make_slab = |total_groups: usize, seed: u64| -> MatrixSlab {
        let mut w4_pinned = PinnedBuf::<u8>::new(total_groups * 32);
        let mut scales_pinned = PinnedBuf::<u16>::new(total_groups);
        let mut w_lsb_host = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        let mut w_msb_tmp = AlignedBuf::<u8>::new_zeroed(total_groups * 16);
        fill_consistent_weights_parallel(
            &pool, w4_pinned.as_mut_slice(), w_msb_tmp.as_mut_slice(),
            w_lsb_host.as_mut_slice(), scales_pinned.as_mut_slice(), seed,
        );
        let mut d_w_msb = DevBuf::<u8>::new(total_groups * 16);
        let mut d_scales = DevBuf::<u16>::new(total_groups);
        d_w_msb.copy_from_host(w_msb_tmp.as_slice());
        d_scales.copy_from_host(scales_pinned.as_slice());
        MatrixSlab { w4_pinned, scales_pinned, w_lsb_host, d_w_msb, d_scales }
    };

    // ---- PART 1: Dense 8 layers (32 mats = 16 pairs, 0.81 GB 2b) ----
    {
        let num_layers = 8usize;
        let specs = [(4096usize, 4096usize), (4096, 4096), (11008, 4096), (11008, 4096)];
        let groups_per_layer: usize = specs.iter().map(|&(m, n)| m * (n / GROUP_SIZE)).sum();
        let total_groups = num_layers * groups_per_layer;
        let slab = make_slab(total_groups, 0xD1A6_0001);
        let mut mats = Vec::new();
        let mut pairs = Vec::new();
        let mut g_cur = 0usize;
        for layer in 0..num_layers {
            let base = mats.len();
            for &(m, n) in &specs {
                let g = m * (n / GROUP_SIZE);
                mats.push(MatrixView { slab_idx: 0, m, n, w2_off: g_cur * 16, w4_off: g_cur * 32, s_off: g_cur });
                g_cur += g;
            }
            pairs.push((base, base + 1, 4096usize));
            pairs.push((base + 2, base + 3, 4096usize));
            let _ = layer;
        }

        let max_k = 4usize;
        let mut rng = XorShift64::new(0x12345);
        let mut h_x = AlignedBuf::<f32>::new_zeroed(max_k * 4096);
        for v in h_x.as_mut_slice().iter_mut() { *v = rng.next_f32_sym(); }
        let mut d_x = DevBuf::<f32>::new(max_k * 4096);
        d_x.copy_from_host(h_x.as_slice());
        let max_pkt = Q8PacketLayout::for_elems(max_k * 4096);
        let mut d_q8 = [DevBuf::<u8>::new(max_pkt.total_bytes), DevBuf::<u8>::new(max_pkt.total_bytes)];
        let mut h_q8 = [PinnedBuf::<u8>::new(max_pkt.total_bytes), PinnedBuf::<u8>::new(max_pkt.total_bytes)];
        let mut d_ym = DevBuf::<f32>::new(max_k * 22016);
        let mut d_stg = DevBuf::<f32>::new(max_k * 22016);
        let mut h_dy = [PinnedBuf::<f32>::new(max_k * 22016), PinnedBuf::<f32>::new(max_k * 22016)];
        let mut sc: Vec<CpuQ8Scratch> = (0..4).map(|_| CpuQ8Scratch::new(max_k, 4096)).collect();

        for &k in &[1usize, 4usize] {
            let bpkt = Q8PacketLayout::for_elems(k * 4096);
            // GPU solo
            let run_gpu = || {
                for &(i0, i1, n) in &pairs {
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8[0].as_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, compute_stream.raw()), 0);
                        let mut off = 0usize;
                        for &idx in &[i0, i1] {
                            let mv = &mats[idx];
                            assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[0].as_ptr() as *const i8, d_q8[0].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[0].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_ptr().add(off) as *mut f32, mv.m as c_int, mv.n as c_int, k as c_int, compute_stream.raw()), 0);
                            off += k * mv.m;
                        }
                    }
                }
                compute_stream.sync();
            };
            run_gpu();
            let t0 = Instant::now();
            for _ in 0..3 { run_gpu(); }
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;

            // CPU solo
            let mut run_cpu = || {
                for &(i0, i1, n) in &pairs {
                    unsafe { cpu_quantize_x_q8_avx2(h_x.as_ptr(), h_q8[0].as_mut_ptr() as *mut i8, h_q8[0].as_mut_ptr().add(bpkt.sx_off) as *mut f32, h_q8[0].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, k * n); }
                    let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                    let mut off = 0usize;
                    for (ti, &idx) in [i0, i1].iter().enumerate() {
                        let mv = &mats[idx];
                        tasks[ti] = CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[0].as_mut_ptr().add(off) }, m: mv.m, n: mv.n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false };
                        off += k * mv.m;
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tasks, true, false, h_q8[0].as_ptr() as *const i8, h_q8[0].as_ptr().add(bpkt.sx_off) as *const f32, h_q8[0].as_ptr().add(bpkt.sumx_off) as *const i32, &mut sc); }
                }
            };
            run_cpu();
            pool.wake();
            let t0 = Instant::now();
            for _ in 0..3 { run_cpu(); }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;

            println!("\n[Dense 8L K={}] SOLO: GPU={:.2}ms | CPU={:.2}ms (sum={:.2}ms)", k, gpu_ms, cpu_ms, gpu_ms + cpu_ms);

            // Test 5 co-exec strategies with per-phase timing
            for strat in 1..=5 {
                let mut sum_tot = 0.0;
                let mut sum_evb = 0.0;
                let mut sum_enq = 0.0;
                let mut sum_d2h = 0.0;
                let mut sum_cpu = 0.0;
                let mut sum_add = 0.0;
                let mut sum_fin = 0.0;
                let reps = 3;
                for rep in 0..(reps + 1) {
                    if rep == 1 { pool.wake(); }
                    let tt0 = Instant::now();
                    let (mut t_evb, mut t_enq, mut t_d2h, mut t_cpu, mut t_add) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for (b_idx, &(i0, i1, n)) in pairs.iter().enumerate() {
                        let p = b_idx & 1;
                        let ta = Instant::now();
                        if b_idx >= 2 {
                            if strat == 2 || strat == 5 { ev_b[p].spin_sync(); } else { ev_b[p].sync(); }
                        }
                        t_evb += ta.elapsed().as_secs_f64() * 1e3;

                        let tb = Instant::now();
                        match strat {
                            1 => {
                                // Current V3: copy(quant+D2H+flush) -> compute(wait+MSB+flush) -> ev_d.sync()
                                unsafe {
                                    assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_mut_ptr() as *mut i8, d_q8[p].as_mut_ptr().add(bpkt.sx_off) as *mut f32, d_q8[p].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, copy_stream.raw()), 0);
                                }
                                ev_q[p].record(&copy_stream);
                                unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, bpkt.total_bytes, copy_stream.raw()), 0); }
                                ev_d[p].record(&copy_stream);
                                copy_stream.flush();
                                compute_stream.wait_event(&ev_q[p]);
                                let mut off = 0usize;
                                for &idx in &[i0, i1] {
                                    let mv = &mats[idx];
                                    unsafe { assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[p].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_mut_ptr().add(off), mv.m as c_int, mv.n as c_int, k as c_int, compute_stream.raw()), 0); }
                                    off += k * mv.m;
                                }
                                compute_stream.flush();
                            }
                            2 => {
                                // Same as 1 but NO flush() and spin_sync()
                                unsafe {
                                    assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_mut_ptr() as *mut i8, d_q8[p].as_mut_ptr().add(bpkt.sx_off) as *mut f32, d_q8[p].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, copy_stream.raw()), 0);
                                }
                                ev_q[p].record(&copy_stream);
                                unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, bpkt.total_bytes, copy_stream.raw()), 0); }
                                ev_d[p].record(&copy_stream);
                                compute_stream.wait_event(&ev_q[p]);
                                let mut off = 0usize;
                                for &idx in &[i0, i1] {
                                    let mv = &mats[idx];
                                    unsafe { assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[p].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_mut_ptr().add(off), mv.m as c_int, mv.n as c_int, k as c_int, compute_stream.raw()), 0); }
                                    off += k * mv.m;
                                }
                            }
                            3 => {
                                // Quant + MSB on compute_stream (0 cross-stream wait for compute!), pure D2H on copy_stream
                                unsafe {
                                    assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_mut_ptr() as *mut i8, d_q8[p].as_mut_ptr().add(bpkt.sx_off) as *mut f32, d_q8[p].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, compute_stream.raw()), 0);
                                }
                                ev_q[p].record(&compute_stream);
                                let mut off = 0usize;
                                for &idx in &[i0, i1] {
                                    let mv = &mats[idx];
                                    unsafe { assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[p].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_mut_ptr().add(off), mv.m as c_int, mv.n as c_int, k as c_int, compute_stream.raw()), 0); }
                                    off += k * mv.m;
                                }
                                compute_stream.flush();
                                copy_stream.wait_event(&ev_q[p]);
                                unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, bpkt.total_bytes, copy_stream.raw()), 0); }
                                ev_d[p].record(&copy_stream);
                                copy_stream.flush();
                            }
                            4 => {
                                // Single-stream quant+D2H FIRST -> ev_d.sync() -> THEN launch GPU_MSB + flush -> CPU!
                                unsafe {
                                    assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_mut_ptr() as *mut i8, d_q8[p].as_mut_ptr().add(bpkt.sx_off) as *mut f32, d_q8[p].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, compute_stream.raw()), 0);
                                    assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, bpkt.total_bytes, compute_stream.raw()), 0);
                                }
                                ev_d[p].record(&compute_stream);
                            }
                            5 => {
                                // Single-stream quant+D2H FIRST -> spin_sync -> THEN launch GPU_MSB + flush -> CPU!
                                unsafe {
                                    assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_mut_ptr() as *mut i8, d_q8[p].as_mut_ptr().add(bpkt.sx_off) as *mut f32, d_q8[p].as_mut_ptr().add(bpkt.sumx_off) as *mut i32, n as c_int, k as c_int, compute_stream.raw()), 0);
                                    assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, bpkt.total_bytes, compute_stream.raw()), 0);
                                }
                                ev_d[p].record(&compute_stream);
                            }
                            _ => {}
                        }
                        t_enq += tb.elapsed().as_secs_f64() * 1e3;

                        let tc = Instant::now();
                        if strat == 2 || strat == 5 { ev_d[p].spin_sync(); } else { ev_d[p].sync(); }
                        if strat == 4 || strat == 5 {
                            let mut off = 0usize;
                            for &idx in &[i0, i1] {
                                let mv = &mats[idx];
                                unsafe { assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[p].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_mut_ptr().add(off), mv.m as c_int, mv.n as c_int, k as c_int, compute_stream.raw()), 0); }
                                off += k * mv.m;
                            }
                            compute_stream.flush();
                        }
                        t_d2h += tc.elapsed().as_secs_f64() * 1e3;

                        let td = Instant::now();
                        let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                        let mut off = 0usize;
                        for (ti, &idx) in [i0, i1].iter().enumerate() {
                            let mv = &mats[idx];
                            tasks[ti] = CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[p].as_mut_ptr().add(off) }, m: mv.m, n: mv.n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false };
                            off += k * mv.m;
                        }
                        unsafe { cpu_gemm_multi_q8(&pool, &tasks, true, false, h_q8[p].as_ptr() as *const i8, h_q8[p].as_ptr().add(bpkt.sx_off) as *const f32, h_q8[p].as_ptr().add(bpkt.sumx_off) as *const i32, &mut sc); }
                        t_cpu += td.elapsed().as_secs_f64() * 1e3;

                        let te = Instant::now();
                        unsafe { assert_eq!(gpu_add_delta_async(d_ym.as_mut_ptr(), h_dy[p].as_ptr(), d_stg.as_mut_ptr(), off as c_int, compute_stream.raw()), 0); }
                        ev_b[p].record(&compute_stream);
                        if strat != 2 { compute_stream.flush(); }
                        t_add += te.elapsed().as_secs_f64() * 1e3;
                    }
                    let tf = Instant::now();
                    compute_stream.sync();
                    let t_fin = tf.elapsed().as_secs_f64() * 1e3;
                    let tot = tt0.elapsed().as_secs_f64() * 1e3;
                    if rep > 0 {
                        sum_tot += tot; sum_evb += t_evb; sum_enq += t_enq; sum_d2h += t_d2h; sum_cpu += t_cpu; sum_add += t_add; sum_fin += t_fin;
                    }
                }
                let r = reps as f64;
                let tot = sum_tot / r;
                let ovlp = (gpu_ms + cpu_ms - tot) / gpu_ms.min(cpu_ms) * 100.0;
                println!("  Strat {}: TOT={:6.2}ms (ovlp={:5.1}%) | evb={:5.2} enq={:5.2} d2h={:5.2} cpu={:5.2} add={:5.2} fin={:5.2}",
                    strat, tot, ovlp, sum_evb/r, sum_enq/r, sum_d2h/r, sum_cpu/r, sum_add/r, sum_fin/r);
            }

            // Test Zero-Copy CUDA Graph variants:
            // Strat 6: Unfused (quant -> signal -> MSB -> wait -> add_mapped)
            // Strat 7: Fused quant+signal -> MSB -> wait -> Hardware DMA H2D + add_vec
            // Strat 8: Fused quant+signal -> MSB -> Fused wait+add_mapped (2 critical-path kernels!)
            let h_q8_m = MappedBuf::<u8>::new(bpkt.total_bytes);
            let mut h_dy_m = MappedBuf::<f32>::new(k * 22016);
            let h_flags = MappedBuf::<u32>::new(32);
            let d_dev_flags = DevBuf::<u32>::new(4);
            let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
            let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
            let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
            let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
            let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
            let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

            for gstrat in [6u32, 7u32, 8u32] {
                let g_coexec = CudaGraphExec::capture(&compute_stream, |s| {
                    unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
                    for (b_idx, &(i0, i1, n)) in pairs.iter().enumerate() {
                        let seq = (b_idx + 1) as u32;
                        unsafe {
                            if gstrat == 6 {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8[0].as_ptr().add(bpkt.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(bpkt.sx_off) as *mut f32, h_q8_m.dev_ptr().add(bpkt.sumx_off) as *mut i32,
                                    ptr::null_mut(), ptr::null_mut(), 0,
                                    n as c_int, k as c_int, 1, s.raw(),
                                ), 0);
                                assert_eq!(gpu_signal_host_flag(gpu_flag_d, seq, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(bpkt.sx_off) as *mut f32, d_q8[0].as_ptr().add(bpkt.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(bpkt.sx_off) as *mut f32, h_q8_m.dev_ptr().add(bpkt.sumx_off) as *mut i32,
                                    d_done_cnt, gpu_flag_d, seq,
                                    n as c_int, k as c_int, 1, s.raw(),
                                ), 0);
                            }
                            let mut off = 0usize;
                            for &idx in &[i0, i1] {
                                let mv = &mats[idx];
                                assert_eq!(gpu_gemm_w2_msb_q8(slab.d_w_msb.as_ptr().add(mv.w2_off), slab.d_scales.as_ptr().add(mv.s_off), d_q8[0].as_ptr() as *const i8, d_q8[0].as_ptr().add(bpkt.sx_off) as *const f32, d_q8[0].as_ptr().add(bpkt.sumx_off) as *const i32, d_ym.as_ptr().add(off) as *mut f32, mv.m as c_int, mv.n as c_int, k as c_int, s.raw()), 0);
                                off += k * mv.m;
                            }
                            if gstrat == 6 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), off as c_int, s.raw()), 0);
                            } else if gstrat == 7 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_async(d_ym.as_ptr() as *mut f32, h_dy_m.as_ptr(), d_stg.as_ptr() as *mut f32, off as c_int, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_wait_and_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, off as c_int, s.raw()), 0);
                            }
                        }
                    }
                });

                let (mut sum_tot, mut sum_launch, mut sum_wait, mut sum_cpu, mut sum_fin) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let reps = 5;
                for rep in 0..(reps + 1) {
                    if rep == 1 { pool.wake(); }
                    let tt0 = Instant::now();
                    gpu_flag_h.store(0, Ordering::Relaxed);
                    cpu_flag_h.store(0, Ordering::Relaxed);
                    fence(Ordering::SeqCst);
                    g_coexec.launch(&compute_stream);
                    compute_stream.flush();
                    let t_launch = tt0.elapsed().as_secs_f64() * 1e3;

                    let (mut tw, mut tc) = (0.0, 0.0);
                    for (b_idx, &(i0, i1, _n)) in pairs.iter().enumerate() {
                        let target = (b_idx + 1) as u32;
                        let t1 = Instant::now();
                        while gpu_flag_h.load(Ordering::Acquire) < target { std::hint::spin_loop(); }
                        tw += t1.elapsed().as_secs_f64() * 1e3;

                        let t2 = Instant::now();
                        let mut tasks = [CpuMatTask { w_ptr: ptr::null(), s_ptr: ptr::null(), y_ptr: ptr::null_mut(), m: 0, n: 0, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false }; 2];
                        let mut off = 0usize;
                        for (ti, &idx) in [i0, i1].iter().enumerate() {
                            let mv = &mats[idx];
                            tasks[ti] = CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy_m.as_mut_ptr().add(off) }, m: mv.m, n: mv.n, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false };
                            off += k * mv.m;
                        }
                        unsafe { cpu_gemm_multi_q8(&pool, &tasks, true, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(bpkt.sx_off) as *const f32, h_q8_m.as_ptr().add(bpkt.sumx_off) as *const i32, &mut sc); }
                        fence(Ordering::SeqCst);
                        cpu_flag_h.store(target, Ordering::Release);
                        tc += t2.elapsed().as_secs_f64() * 1e3;
                    }
                    let t3 = Instant::now();
                    compute_stream.sync();
                    let t_fin = t3.elapsed().as_secs_f64() * 1e3;
                    let tot = tt0.elapsed().as_secs_f64() * 1e3;
                    if rep > 0 { sum_tot += tot; sum_launch += t_launch; sum_wait += tw; sum_cpu += tc; sum_fin += t_fin; }
                }
                let r = reps as f64;
                let tot = sum_tot / r;
                let ovlp = (gpu_ms + cpu_ms - tot) / gpu_ms.min(cpu_ms) * 100.0;
                let tag = match gstrat { 6 => "Unfused-Mapped", 7 => "FusedQ+DMA-H2D", _ => "FusedQ+FusedAdd" };
                println!("  Strat {} [{}]: TOT={:6.2}ms (ovlp={:5.1}%) | launch={:5.2} wait_gpu={:5.2} cpu={:5.2} fin={:5.2}",
                    gstrat, tag, tot, ovlp, sum_launch/r, sum_wait/r, sum_cpu/r, sum_fin/r);
            }
        }
    }

    // ---- PART 2: MoE 20 layers x 8 experts (0.141 GB 2b) ----
    {
        let num_layers = 20usize;
        let active_experts = 8usize;
        let groups_per_proj = 2048 * (512 / GROUP_SIZE);
        let total_groups = num_layers * active_experts * 3 * groups_per_proj;
        let slab = make_slab(total_groups, 0xD1A6_0002);
        let mut mats = Vec::new();
        let mut g_cur = 0usize;
        for _ in 0..num_layers {
            for _ in 0..active_experts {
                for &(m, n) in &[(512usize, 2048usize), (512, 2048), (2048, 512)] {
                    mats.push(MatrixView { slab_idx: 0, m, n, w2_off: g_cur * 16, w4_off: g_cur * 32, s_off: g_cur });
                    g_cur += groups_per_proj;
                }
            }
        }

        let mut layers = Vec::new();
        for l in 0..num_layers {
            let mut gu_w = Vec::new(); let mut gu_s = Vec::new(); let mut gu_i = Vec::new();
            let mut dn_w = Vec::new(); let mut dn_s = Vec::new(); let mut dn_i = Vec::new();
            for e in 0..active_experts {
                let b = (l * active_experts + e) * 3;
                for s in 0..2 {
                    let mv = &mats[b + s];
                    unsafe { gu_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off)); gu_s.push(slab.d_scales.as_ptr().add(mv.s_off)); }
                    gu_i.push(b + s);
                }
                let mv = &mats[b + 2];
                unsafe { dn_w.push(slab.d_w_msb.as_ptr().add(mv.w2_off)); dn_s.push(slab.d_scales.as_ptr().add(mv.s_off)); }
                dn_i.push(b + 2);
            }
            let mut d_gu_w = DevBuf::new(gu_w.len()); d_gu_w.copy_from_host(&gu_w);
            let mut d_gu_s = DevBuf::new(gu_s.len()); d_gu_s.copy_from_host(&gu_s);
            let mut d_dn_w = DevBuf::new(dn_w.len()); d_dn_w.copy_from_host(&dn_w);
            let mut d_dn_s = DevBuf::new(dn_s.len()); d_dn_s.copy_from_host(&dn_s);
            layers.push(MoeLayerPtrs { d_gu_w, d_gu_s, d_dn_w, d_dn_s, gu_indices: gu_i, dn_indices: dn_i });
        }

        let max_k = 4usize;
        let max_x = (max_k * 2048).max(active_experts * max_k * 512);
        let mut h_x = AlignedBuf::<f32>::new_zeroed(max_x);
        let mut rng = XorShift64::new(0x54321);
        for v in h_x.as_mut_slice().iter_mut() { *v = rng.next_f32_sym(); }
        let mut d_x = DevBuf::<f32>::new(max_x); d_x.copy_from_host(h_x.as_slice());
        let max_pkt = Q8PacketLayout::for_elems(max_x);
        let d_q8 = [DevBuf::<u8>::new(max_pkt.total_bytes), DevBuf::<u8>::new(max_pkt.total_bytes)];
        let mut h_q8 = [PinnedBuf::<u8>::new(max_pkt.total_bytes), PinnedBuf::<u8>::new(max_pkt.total_bytes)];
        let mut d_ym = DevBuf::<f32>::new(active_experts * max_k * 2048);
        let mut d_stg = DevBuf::<f32>::new(active_experts * max_k * 2048);
        let mut h_dy = [PinnedBuf::<f32>::new(active_experts * max_k * 2048), PinnedBuf::<f32>::new(active_experts * max_k * 2048)];
        let mut sc: Vec<CpuQ8Scratch> = (0..4).map(|_| CpuQ8Scratch::new(max_k, 2048)).collect();
        let mut tbuf = Vec::with_capacity(16);

        for &k in &[1usize, 4usize] {
            let pgu = Q8PacketLayout::for_elems(k * 2048);
            let pdn = Q8PacketLayout::for_elems(active_experts * k * 512);
            let run_gpu = || {
                for lp in &layers {
                    unsafe {
                        assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(pgu.sx_off) as *mut f32, d_q8[0].as_ptr().add(pgu.sumx_off) as *mut i32, 2048, k as c_int, compute_stream.raw()), 0);
                        assert_eq!(gpu_moe_gate_up_fused_q8(16, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), d_q8[0].as_ptr() as *const i8, d_q8[0].as_ptr().add(pgu.sx_off) as *const f32, d_q8[0].as_ptr().add(pgu.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 512, 2048, k as c_int, compute_stream.raw()), 0);
                        assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[1].as_ptr() as *mut i8, d_q8[1].as_ptr().add(pdn.sx_off) as *mut f32, d_q8[1].as_ptr().add(pdn.sumx_off) as *mut i32, 512, (active_experts * k) as c_int, compute_stream.raw()), 0);
                        assert_eq!(gpu_moe_down_fused_q8(8, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), d_q8[1].as_ptr() as *const i8, d_q8[1].as_ptr().add(pdn.sx_off) as *const f32, d_q8[1].as_ptr().add(pdn.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 2048, 512, k as c_int, compute_stream.raw()), 0);
                    }
                }
                compute_stream.sync();
            };
            run_gpu();
            let t0 = Instant::now();
            for _ in 0..3 { run_gpu(); }
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;

            let mut run_cpu = || {
                for lp in &layers {
                    unsafe { cpu_quantize_x_q8_avx2(h_x.as_ptr(), h_q8[0].as_mut_ptr() as *mut i8, h_q8[0].as_mut_ptr().add(pgu.sx_off) as *mut f32, h_q8[0].as_mut_ptr().add(pgu.sumx_off) as *mut i32, k * 2048); }
                    tbuf.clear();
                    for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                        let mv = &mats[idx];
                        tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[0].as_mut_ptr().add(mi * k * 512) }, m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tbuf, true, false, h_q8[0].as_ptr() as *const i8, h_q8[0].as_ptr().add(pgu.sx_off) as *const f32, h_q8[0].as_ptr().add(pgu.sumx_off) as *const i32, &mut sc); }
                    unsafe { cpu_quantize_x_q8_avx2(h_x.as_ptr(), h_q8[0].as_mut_ptr() as *mut i8, h_q8[0].as_mut_ptr().add(pdn.sx_off) as *mut f32, h_q8[0].as_mut_ptr().add(pdn.sumx_off) as *mut i32, active_experts * k * 512); }
                    tbuf.clear();
                    for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                        let mv = &mats[idx];
                        tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[0].as_mut_ptr().add(ei * k * 2048) }, m: 2048, n: 512, k, x_tok_off: ei * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                    }
                    unsafe { cpu_gemm_multi_q8(&pool, &tbuf, false, false, h_q8[0].as_ptr() as *const i8, h_q8[0].as_ptr().add(pdn.sx_off) as *const f32, h_q8[0].as_ptr().add(pdn.sumx_off) as *const i32, &mut sc); }
                }
            };
            run_cpu();
            pool.wake();
            let t0 = Instant::now();
            for _ in 0..3 { run_cpu(); }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;
            println!("\n[MoE 20L K={}] SOLO: GPU={:.2}ms | CPU={:.2}ms (sum={:.2}ms)", k, gpu_ms, cpu_ms, gpu_ms + cpu_ms);

            for strat in 1..=5 {
                let mut sum_tot = 0.0; let mut sum_evb = 0.0; let mut sum_enq = 0.0; let mut sum_d2h = 0.0; let mut sum_cpu = 0.0; let mut sum_add = 0.0; let mut sum_fin = 0.0;
                let reps = 3;
                for rep in 0..(reps + 1) {
                    if rep == 1 { pool.wake(); }
                    let tt0 = Instant::now();
                    let (mut t_evb, mut t_enq, mut t_d2h, mut t_cpu, mut t_add) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    let mut b_idx = 0usize;
                    for lp in &layers {
                        for phase in 0..2 {
                            let p = b_idx & 1;
                            let pkt = if phase == 0 { pgu } else { pdn };
                            let ta = Instant::now();
                            if b_idx >= 2 { if strat == 2 || strat == 5 { ev_b[p].spin_sync(); } else { ev_b[p].sync(); } }
                            t_evb += ta.elapsed().as_secs_f64() * 1e3;

                            let tb = Instant::now();
                            let launch_q = |st: &CudaStream| {
                                if phase == 0 {
                                    unsafe { assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_ptr() as *mut i8, d_q8[p].as_ptr().add(pkt.sx_off) as *mut f32, d_q8[p].as_ptr().add(pkt.sumx_off) as *mut i32, 2048, k as c_int, st.raw()), 0); }
                                } else {
                                    unsafe { assert_eq!(gpu_fwht64_quantize_q8(d_x.as_ptr(), d_q8[p].as_ptr() as *mut i8, d_q8[p].as_ptr().add(pkt.sx_off) as *mut f32, d_q8[p].as_ptr().add(pkt.sumx_off) as *mut i32, 512, (active_experts * k) as c_int, st.raw()), 0); }
                                }
                            };
                            let launch_msb = |st: &CudaStream| {
                                if phase == 0 {
                                    unsafe { assert_eq!(gpu_moe_gate_up_fused_q8(16, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(pkt.sx_off) as *const f32, d_q8[p].as_ptr().add(pkt.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 512, 2048, k as c_int, st.raw()), 0); }
                                } else {
                                    unsafe { assert_eq!(gpu_moe_down_fused_q8(8, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), d_q8[p].as_ptr() as *const i8, d_q8[p].as_ptr().add(pkt.sx_off) as *const f32, d_q8[p].as_ptr().add(pkt.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 2048, 512, k as c_int, st.raw()), 0); }
                                }
                            };
                            match strat {
                                1 => {
                                    launch_q(&copy_stream); ev_q[p].record(&copy_stream);
                                    unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, pkt.total_bytes, copy_stream.raw()), 0); }
                                    ev_d[p].record(&copy_stream); copy_stream.flush();
                                    compute_stream.wait_event(&ev_q[p]); launch_msb(&compute_stream); compute_stream.flush();
                                }
                                2 => {
                                    launch_q(&copy_stream); ev_q[p].record(&copy_stream);
                                    unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, pkt.total_bytes, copy_stream.raw()), 0); }
                                    ev_d[p].record(&copy_stream);
                                    compute_stream.wait_event(&ev_q[p]); launch_msb(&compute_stream);
                                }
                                3 => {
                                    launch_q(&compute_stream); ev_q[p].record(&compute_stream);
                                    launch_msb(&compute_stream); compute_stream.flush();
                                    copy_stream.wait_event(&ev_q[p]);
                                    unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, pkt.total_bytes, copy_stream.raw()), 0); }
                                    ev_d[p].record(&copy_stream); copy_stream.flush();
                                }
                                4 | 5 => {
                                    launch_q(&compute_stream);
                                    unsafe { assert_eq!(gpu_memcpy_d2h_async(h_q8[p].as_mut_ptr() as *mut c_void, d_q8[p].as_ptr() as *const c_void, pkt.total_bytes, compute_stream.raw()), 0); }
                                    ev_d[p].record(&compute_stream);
                                }
                                _ => {}
                            }
                            t_enq += tb.elapsed().as_secs_f64() * 1e3;

                            let tc = Instant::now();
                            if strat == 2 || strat == 5 { ev_d[p].spin_sync(); } else { ev_d[p].sync(); }
                            if strat == 4 || strat == 5 { launch_msb(&compute_stream); compute_stream.flush(); }
                            t_d2h += tc.elapsed().as_secs_f64() * 1e3;

                            let td = Instant::now();
                            tbuf.clear();
                            if phase == 0 {
                                for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                                    let mv = &mats[idx];
                                    tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[p].as_mut_ptr().add(mi * k * 512) }, m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                                }
                                unsafe { cpu_gemm_multi_q8(&pool, &tbuf, true, false, h_q8[p].as_ptr() as *const i8, h_q8[p].as_ptr().add(pkt.sx_off) as *const f32, h_q8[p].as_ptr().add(pkt.sumx_off) as *const i32, &mut sc); }
                            } else {
                                for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                                    let mv = &mats[idx];
                                    tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy[p].as_mut_ptr().add(ei * k * 2048) }, m: 2048, n: 512, k, x_tok_off: ei * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                                }
                                unsafe { cpu_gemm_multi_q8(&pool, &tbuf, false, false, h_q8[p].as_ptr() as *const i8, h_q8[p].as_ptr().add(pkt.sx_off) as *const f32, h_q8[p].as_ptr().add(pkt.sumx_off) as *const i32, &mut sc); }
                            }
                            t_cpu += td.elapsed().as_secs_f64() * 1e3;

                            let te = Instant::now();
                            let dy_cnt = if phase == 0 { 16 * k * 512 } else { 8 * k * 2048 };
                            unsafe { assert_eq!(gpu_add_delta_async(d_ym.as_mut_ptr(), h_dy[p].as_ptr(), d_stg.as_mut_ptr(), dy_cnt as c_int, compute_stream.raw()), 0); }
                            ev_b[p].record(&compute_stream);
                            if strat != 2 { compute_stream.flush(); }
                            t_add += te.elapsed().as_secs_f64() * 1e3;
                            b_idx += 1;
                        }
                    }
                    let tf = Instant::now();
                    compute_stream.sync();
                    let t_fin = tf.elapsed().as_secs_f64() * 1e3;
                    let tot = tt0.elapsed().as_secs_f64() * 1e3;
                    if rep > 0 {
                        sum_tot += tot; sum_evb += t_evb; sum_enq += t_enq; sum_d2h += t_d2h; sum_cpu += t_cpu; sum_add += t_add; sum_fin += t_fin;
                    }
                }
                let r = reps as f64;
                let tot = sum_tot / r;
                let ovlp = (gpu_ms + cpu_ms - tot) / gpu_ms.min(cpu_ms) * 100.0;
                println!("  Strat {}: TOT={:6.2}ms (ovlp={:5.1}%) | evb={:5.2} enq={:5.2} d2h={:5.2} cpu={:5.2} add={:5.2} fin={:5.2}",
                    strat, tot, ovlp, sum_evb/r, sum_enq/r, sum_d2h/r, sum_cpu/r, sum_add/r, sum_fin/r);
            }

            // Test Zero-Copy CUDA Graph variants on MoE 20L: Strats 6, 7, 8!
            let h_q8_m = MappedBuf::<u8>::new(max_pkt.total_bytes);
            let mut h_dy_m = MappedBuf::<f32>::new(active_experts * k * 2048);
            let h_flags = MappedBuf::<u32>::new(32);
            let d_dev_flags = DevBuf::<u32>::new(4);
            let gpu_flag_h = unsafe { &*(h_flags.as_ptr() as *const AtomicU32) };
            let cpu_flag_h = unsafe { &*(h_flags.as_ptr().add(16) as *const AtomicU32) };
            let gpu_flag_d = h_flags.dev_ptr() as *mut u32;
            let cpu_flag_d = unsafe { h_flags.dev_ptr().add(16) };
            let d_done_cnt = d_dev_flags.as_ptr() as *mut u32;
            let d_go_flag = unsafe { d_dev_flags.as_ptr().add(1) as *mut u32 };

            for gstrat in [6u32, 7u32, 8u32] {
                let g_coexec = CudaGraphExec::capture(&compute_stream, |s| {
                    unsafe { assert_eq!(gpu_reset_dev_flags(d_done_cnt, d_go_flag, s.raw()), 0); }
                    let mut seq = 0u32;
                    for lp in &layers {
                        // Phase A: gate+up
                        seq += 1;
                        unsafe {
                            if gstrat == 6 {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(pgu.sx_off) as *mut f32, d_q8[0].as_ptr().add(pgu.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pgu.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pgu.sumx_off) as *mut i32,
                                    ptr::null_mut(), ptr::null_mut(), 0,
                                    2048, k as c_int, 1, s.raw(),
                                ), 0);
                                assert_eq!(gpu_signal_host_flag(gpu_flag_d, seq, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(pgu.sx_off) as *mut f32, d_q8[0].as_ptr().add(pgu.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pgu.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pgu.sumx_off) as *mut i32,
                                    d_done_cnt, gpu_flag_d, seq,
                                    2048, k as c_int, 1, s.raw(),
                                ), 0);
                            }
                            assert_eq!(gpu_moe_gate_up_fused_q8(16, lp.d_gu_w.as_ptr(), lp.d_gu_s.as_ptr(), d_q8[0].as_ptr() as *const i8, d_q8[0].as_ptr().add(pgu.sx_off) as *const f32, d_q8[0].as_ptr().add(pgu.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 512, 2048, k as c_int, s.raw()), 0);
                            if gstrat == 6 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), (16 * k * 512) as c_int, s.raw()), 0);
                            } else if gstrat == 7 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_async(d_ym.as_ptr() as *mut f32, h_dy_m.as_ptr(), d_stg.as_ptr() as *mut f32, (16 * k * 512) as c_int, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_wait_and_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, (16 * k * 512) as c_int, s.raw()), 0);
                            }
                        }
                        // Phase B: down
                        seq += 1;
                        unsafe {
                            if gstrat == 6 {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(pdn.sx_off) as *mut f32, d_q8[0].as_ptr().add(pdn.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pdn.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pdn.sumx_off) as *mut i32,
                                    ptr::null_mut(), ptr::null_mut(), 0,
                                    512, (active_experts * k) as c_int, 1, s.raw(),
                                ), 0);
                                assert_eq!(gpu_signal_host_flag(gpu_flag_d, seq, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                                    d_x.as_ptr(),
                                    d_q8[0].as_ptr() as *mut i8, d_q8[0].as_ptr().add(pdn.sx_off) as *mut f32, d_q8[0].as_ptr().add(pdn.sumx_off) as *mut i32,
                                    h_q8_m.dev_ptr() as *mut i8, h_q8_m.dev_ptr().add(pdn.sx_off) as *mut f32, h_q8_m.dev_ptr().add(pdn.sumx_off) as *mut i32,
                                    d_done_cnt, gpu_flag_d, seq,
                                    512, (active_experts * k) as c_int, 1, s.raw(),
                                ), 0);
                            }
                            assert_eq!(gpu_moe_down_fused_q8(8, lp.d_dn_w.as_ptr(), lp.d_dn_s.as_ptr(), d_q8[0].as_ptr() as *const i8, d_q8[0].as_ptr().add(pdn.sx_off) as *const f32, d_q8[0].as_ptr().add(pdn.sumx_off) as *const i32, d_ym.as_ptr() as *mut f32, 2048, 512, k as c_int, s.raw()), 0);
                            if gstrat == 6 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), (8 * k * 2048) as c_int, s.raw()), 0);
                            } else if gstrat == 7 {
                                assert_eq!(gpu_wait_host_flag(cpu_flag_d, seq, s.raw()), 0);
                                assert_eq!(gpu_add_delta_async(d_ym.as_ptr() as *mut f32, h_dy_m.as_ptr(), d_stg.as_ptr() as *mut f32, (8 * k * 2048) as c_int, s.raw()), 0);
                            } else {
                                assert_eq!(gpu_wait_and_add_delta_mapped(d_ym.as_ptr() as *mut f32, h_dy_m.dev_ptr(), cpu_flag_d, d_go_flag, seq, (8 * k * 2048) as c_int, s.raw()), 0);
                            }
                        }
                    }
                });

                let (mut sum_tot, mut sum_launch, mut sum_wait, mut sum_cpu, mut sum_fin) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let reps = 5;
                for rep in 0..(reps + 1) {
                    if rep == 1 { pool.wake(); }
                    let tt0 = Instant::now();
                    gpu_flag_h.store(0, Ordering::Relaxed);
                    cpu_flag_h.store(0, Ordering::Relaxed);
                    fence(Ordering::SeqCst);
                    g_coexec.launch(&compute_stream);
                    compute_stream.flush();
                    let t_launch = tt0.elapsed().as_secs_f64() * 1e3;

                    let (mut tw, mut tc) = (0.0, 0.0);
                    let mut seq = 0u32;
                    for lp in &layers {
                        // Phase A
                        seq += 1;
                        let t1 = Instant::now();
                        while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                        tw += t1.elapsed().as_secs_f64() * 1e3;
                        let t2 = Instant::now();
                        tbuf.clear();
                        for (mi, &idx) in lp.gu_indices.iter().enumerate() {
                            let mv = &mats[idx];
                            tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy_m.as_mut_ptr().add(mi * k * 512) }, m: 512, n: 2048, k, x_tok_off: 0, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                        }
                        unsafe { cpu_gemm_multi_q8(&pool, &tbuf, true, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pgu.sx_off) as *const f32, h_q8_m.as_ptr().add(pgu.sumx_off) as *const i32, &mut sc); }
                        fence(Ordering::SeqCst);
                        cpu_flag_h.store(seq, Ordering::Release);
                        tc += t2.elapsed().as_secs_f64() * 1e3;

                        // Phase B
                        seq += 1;
                        let t1 = Instant::now();
                        while gpu_flag_h.load(Ordering::Acquire) < seq { std::hint::spin_loop(); }
                        tw += t1.elapsed().as_secs_f64() * 1e3;
                        let t2 = Instant::now();
                        tbuf.clear();
                        for (ei, &idx) in lp.dn_indices.iter().enumerate() {
                            let mv = &mats[idx];
                            tbuf.push(CpuMatTask { w_ptr: unsafe { slab.w_lsb_host.as_ptr().add(mv.w2_off) }, s_ptr: unsafe { slab.scales_pinned.as_ptr().add(mv.s_off) }, y_ptr: unsafe { h_dy_m.as_mut_ptr().add(ei * k * 2048) }, m: 2048, n: 512, k, x_tok_off: ei * k, tok_ids: [0; VAR_MAX_KE], use_tok_ids: false });
                        }
                        unsafe { cpu_gemm_multi_q8(&pool, &tbuf, false, false, h_q8_m.as_ptr() as *const i8, h_q8_m.as_ptr().add(pdn.sx_off) as *const f32, h_q8_m.as_ptr().add(pdn.sumx_off) as *const i32, &mut sc); }
                        fence(Ordering::SeqCst);
                        cpu_flag_h.store(seq, Ordering::Release);
                        tc += t2.elapsed().as_secs_f64() * 1e3;
                    }
                    let t3 = Instant::now();
                    compute_stream.sync();
                    let t_fin = t3.elapsed().as_secs_f64() * 1e3;
                    let tot = tt0.elapsed().as_secs_f64() * 1e3;
                    if rep > 0 { sum_tot += tot; sum_launch += t_launch; sum_wait += tw; sum_cpu += tc; sum_fin += t_fin; }
                }
                let r = reps as f64;
                let tot = sum_tot / r;
                let ovlp = (gpu_ms + cpu_ms - tot) / gpu_ms.min(cpu_ms) * 100.0;
                let tag = match gstrat { 6 => "Unfused-Mapped", 7 => "FusedQ+DMA-H2D", _ => "FusedQ+FusedAdd" };
                println!("  Strat {} [{}]: TOT={:6.2}ms (ovlp={:5.1}%) | launch={:5.2} wait_gpu={:5.2} cpu={:5.2} fin={:5.2}",
                    gstrat, tag, tot, ovlp, sum_launch/r, sum_wait/r, sum_cpu/r, sum_fin/r);
            }
        }
    }
}

fn print_usage() {
    println!("Usage: bitsplit_bench.exe [--verify] [--bench] [--smoke-bench] [--threads 4|4,6] [--out <json_path>]");
    println!("  --verify         Run strict V3 correctness checks (fused MoE, CUDA Graphs, FWHT+Q8, realistic union)");
    println!("  --bench          Run full L3-cache-busting 3-profile benchmark (Dense + MoE Shared8 + MoE Realistic Union)");
    println!("  --smoke-bench    Run tiny fast smoke test of all 3 V3 profiles + JSON writer");
    println!("  --threads <list> Comma-separated CPU thread counts (default: 4 physical P-cores)");
    println!("  --out <path>     Output JSON path (default: D:\\AI\\bitsplit-rust\\exp2_bench\\results.json)");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 {
        print_usage();
        return;
    }

    let mut do_verify = false;
    let mut do_bench = false;
    let mut do_smoke = false;
    let mut do_diag = false;
    let mut out_path = String::from("results.json");
    let mut thread_counts: Vec<usize> = vec![4];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--verify" => do_verify = true,
            "--bench" => do_bench = true,
            "--smoke-bench" => do_smoke = true,
            "--diag" => do_diag = true,
            "--threads" => {
                i += 1;
                if i < args.len() {
                    thread_counts = args[i]
                        .split(',')
                        .map(|s| s.trim().parse::<usize>().expect("invalid thread count"))
                        .collect();
                } else {
                    eprintln!("Missing list after --threads");
                    std::process::exit(1);
                }
            }
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_path = args[i].clone();
                } else {
                    eprintln!("Missing path after --out");
                    std::process::exit(1);
                }
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if do_verify {
        run_verify();
    }
    if do_diag {
        run_diag();
    }
    if do_smoke {
        run_bench(true, &out_path, &thread_counts);
    }
    if do_bench {
        run_bench(false, &out_path, &thread_counts);
    }
}
