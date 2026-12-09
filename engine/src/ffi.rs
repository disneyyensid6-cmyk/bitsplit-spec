#![allow(dead_code)]
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::ptr;

#[link(name = "engine_cuda")]
extern "C" {
    pub fn gpu_init_info(
        name_buf: *mut c_char,
        name_len: c_int,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        sm_count: *mut c_int,
        total_mem: *mut u64,
        free_mem: *mut u64,
    ) -> c_int;
    pub fn gpu_mem_info(free_mem: *mut u64, total_mem: *mut u64) -> c_int;
    pub fn gpu_alloc(bytes: usize) -> *mut c_void;
    pub fn gpu_free(ptr: *mut c_void);
    pub fn gpu_memset_zero(ptr: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn gpu_alloc_pinned(bytes: usize) -> *mut c_void;
    pub fn gpu_free_pinned(ptr: *mut c_void);
    pub fn gpu_event_create() -> *mut c_void;
    pub fn gpu_event_destroy(ev: *mut c_void);
    pub fn gpu_event_record(ev: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn gpu_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> c_int;

    pub fn gpu_alloc_mapped(bytes: usize, dev_ptr_out: *mut *mut c_void) -> *mut c_void;
    pub fn gpu_free_mapped(ptr: *mut c_void);
    pub fn gpu_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn gpu_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn gpu_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn gpu_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn gpu_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;

    pub fn gpu_stream_create() -> *mut c_void;
    pub fn gpu_stream_destroy(stream: *mut c_void);
    pub fn gpu_stream_sync(stream: *mut c_void) -> c_int;
    pub fn gpu_stream_flush(stream: *mut c_void);

    pub fn gpu_graph_begin_capture(stream: *mut c_void) -> c_int;
    pub fn gpu_graph_end_capture(stream: *mut c_void) -> *mut c_void;
    pub fn gpu_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn gpu_graph_destroy(graph_exec: *mut c_void);

    pub fn gpu_reset_dev_flags(d_done_cnt: *mut u32, d_go_flag: *mut u32, stream: *mut c_void) -> c_int;
    pub fn gpu_wait_and_add_delta_mapped(
        y_out: *mut f32,
        h_dy_dev: *const f32,
        residual: *const f32,
        cpu_flag_dev: *const u32,
        d_go_flag: *mut u32,
        target_seq: u32,
        total_elems: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn gpu_wait_and_add_gate_up_swiglu_mapped(
        d_gate_msb: *const f32,
        d_up_msb: *const f32,
        h_dy_gate_dev: *const f32,
        h_dy_up_dev: *const f32,
        d_act_out: *mut f32,
        cpu_flag_dev: *const u32,
        d_go_flag: *mut u32,
        target_seq: u32,
        total_elems: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn gpu_add_delta_mapped(
        y_out: *mut f32,
        h_dy_dev: *const f32,
        residual: *const f32,
        total_elems: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_embed_lookup_q4(
        w4_data: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        d_token_ids: *const i32,
        out_f32: *mut f32,
        hidden: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_rmsnorm(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        hidden: c_int,
        k: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_swiglu(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        total_elems: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_add_inplace(dst: *mut f32, src: *const f32, total_elems: c_int, stream: *mut c_void) -> c_int;

    pub fn gpu_argmax_f32(
        logits: *const f32,
        d_out_ids: *mut i32,
        vocab_size: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_rope_and_kv_write(
        q: *mut f32,
        k_in: *const f32,
        v_in: *const f32,
        kv_k_cache: *mut c_void,
        kv_v_cache: *mut c_void,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        k: c_int,
        rope_theta: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gqa_attention(
        q: *const f32,
        kv_k_cache: *const c_void,
        kv_v_cache: *const c_void,
        out: *mut f32,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        d_pos: *const c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_quantize_x_q8(
        x_f32: *const f32,
        xq8: *mut i8,
        sx_out: *mut f32,
        sumx_out: *mut i32,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_fwht64_quantize_q8(
        x_f32: *const f32,
        d_xq8: *mut i8,
        d_sx: *mut f32,
        d_sumx: *mut i32,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_fwht64_quantize_q8_mapped(
        x_f32: *const f32,
        d_xq8: *mut i8,
        d_sx: *mut f32,
        d_sumx: *mut i32,
        h_xq8_dev: *mut i8,
        h_sx_dev: *mut f32,
        h_sumx_dev: *mut i32,
        d_done_cnt: *mut u32,
        h_gpu_flag_dev: *mut u32,
        seq_val: u32,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gemm_q4_q8(
        w4_data: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        xq8: *const i8,
        sx: *const f32,
        sumx: *const i32,
        bias: *const f32,
        residual: *const f32,
        y_out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gemm_w2_msb_q8(
        w2_msb: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        xq8: *const i8,
        sx: *const f32,
        sumx: *const i32,
        residual: *const f32,
        y_out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gemm_w2_full_q8(
        w2_msb: *const u8,
        w2_lsb: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        xq8: *const i8,
        sx: *const f32,
        sumx: *const i32,
        residual: *const f32,
        y_out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gemm_q4_q8_tc(
        w4_data: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        xq8: *const i8,
        sx: *const f32,
        sumx: *const i32,
        bias: *const f32,
        residual: *const f32,
        y_out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_gemm_w2_full_q8_tc(
        w2_msb: *const u8,
        w2_lsb: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        xq8: *const i8,
        sx: *const f32,
        sumx: *const i32,
        residual: *const f32,
        y_out: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn gpu_cublas_init() -> c_int;
    pub fn gpu_cublas_destroy() -> c_int;
    pub fn gpu_f32_to_fp16(src: *const f32, dst_fp16: *mut c_void, total_elems: c_int, stream: *mut c_void) -> c_int;
    pub fn gpu_fwht64_to_fp16(src: *const f32, dst_fp16: *mut c_void, n: c_int, k: c_int, stream: *mut c_void) -> c_int;
    pub fn gpu_swiglu_fwht64_to_fp16(
        gate: *const f32,
        up: *const f32,
        dst_fp16: *mut c_void,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn gpu_gemm_q4_fp16_cublas(
        w4_data: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        x_fp16: *const c_void,
        bias: *const f32,
        residual: *const f32,
        y_out: *mut f32,
        w_fp16_scratch: *mut c_void,
        w_fp16_max_elems: usize,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn gpu_gemm_w2_full_fp16_cublas(
        w2_msb: *const u8,
        w2_lsb: *const u8,
        scales_f16: *const u16,
        zeros_f16: *const u16,
        x_fp16: *const c_void,
        residual: *const f32,
        y_out: *mut f32,
        w_fp16_scratch: *mut c_void,
        w_fp16_max_elems: usize,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

pub struct DevBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> DevBuf<T> {
    pub fn new(len: usize) -> Self {
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let p = unsafe { gpu_alloc(bytes) } as *mut T;
        assert!(!p.is_null(), "gpu_alloc({} bytes) failed", bytes);
        Self { ptr: p, len }
    }
    pub fn as_ptr(&self) -> *const T { self.ptr }
    pub fn as_mut_ptr(&mut self) -> *mut T { self.ptr }
    pub fn len(&self) -> usize { self.len }
    pub fn byte_len(&self) -> usize { self.len * std::mem::size_of::<T>() }
    pub fn copy_from_host(&mut self, src: &[T]) {
        assert!(src.len() <= self.len);
        let bytes = src.len() * std::mem::size_of::<T>();
        if bytes > 0 {
            assert_eq!(unsafe { gpu_memcpy_h2d(self.ptr as *mut c_void, src.as_ptr() as *const c_void, bytes) }, 0);
        }
    }
    pub fn copy_to_host(&self, dst: &mut [T]) {
        assert!(dst.len() <= self.len);
        let bytes = dst.len() * std::mem::size_of::<T>();
        if bytes > 0 {
            assert_eq!(unsafe { gpu_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr as *const c_void, bytes) }, 0);
        }
    }
}

impl<T> Drop for DevBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { gpu_free(self.ptr as *mut c_void); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct MappedBuf<T> {
    host_ptr: *mut T,
    dev_ptr: *mut T,
    len: usize,
}

impl<T> MappedBuf<T> {
    pub fn new(len: usize) -> Self {
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let mut dp: *mut c_void = ptr::null_mut();
        let hp = unsafe { gpu_alloc_mapped(bytes, &mut dp) } as *mut T;
        assert!(!hp.is_null() && !dp.is_null(), "gpu_alloc_mapped({} bytes) failed", bytes);
        unsafe { ptr::write_bytes(hp as *mut u8, 0, bytes); }
        Self { host_ptr: hp, dev_ptr: dp as *mut T, len }
    }
    pub fn as_ptr(&self) -> *const T { self.host_ptr }
    pub fn as_mut_ptr(&mut self) -> *mut T { self.host_ptr }
    pub fn dev_ptr(&self) -> *mut T { self.dev_ptr }
    pub fn len(&self) -> usize { self.len }
}

impl<T> Drop for MappedBuf<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe { gpu_free_mapped(self.host_ptr as *mut c_void); }
            self.host_ptr = ptr::null_mut();
            self.dev_ptr = ptr::null_mut();
        }
    }
}

pub struct PinnedBytes {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for PinnedBytes {}
unsafe impl Sync for PinnedBytes {}

impl PinnedBytes {
    pub fn new_zeroed(len: usize) -> Self {
        let actual = len.max(64);
        let ptr = unsafe { gpu_alloc_pinned(actual) } as *mut u8;
        assert!(!ptr.is_null(), "gpu_alloc_pinned({} bytes) failed", actual);
        unsafe { ptr::write_bytes(ptr, 0, actual); }
        Self { ptr, len }
    }
    pub fn as_ptr(&self) -> *const u8 { self.ptr }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize { self.len }
}
impl Drop for PinnedBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { gpu_free_pinned(self.ptr as *mut c_void); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaEvent(*mut c_void);
impl CudaEvent {
    pub fn new() -> Self {
        let e = unsafe { gpu_event_create() };
        assert!(!e.is_null(), "gpu_event_create failed");
        Self(e)
    }
    pub fn record(&self, stream: &CudaStream) {
        assert_eq!(unsafe { gpu_event_record(self.0, stream.raw()) }, 0);
    }
    pub fn raw(&self) -> *mut c_void { self.0 }
}
impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { gpu_event_destroy(self.0); } }
    }
}

pub struct CudaStream(*mut c_void);
impl CudaStream {
    pub fn new() -> Self {
        let s = unsafe { gpu_stream_create() };
        assert!(!s.is_null());
        Self(s)
    }
    pub fn raw(&self) -> *mut c_void { self.0 }
    pub fn sync(&self) { assert_eq!(unsafe { gpu_stream_sync(self.0) }, 0); }
    pub fn flush(&self) { unsafe { gpu_stream_flush(self.0); } }
    pub fn wait_event(&self, ev: &CudaEvent) {
        assert_eq!(unsafe { gpu_stream_wait_event(self.0, ev.raw()) }, 0);
    }
}
impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { gpu_stream_destroy(self.0); } }
    }
}

pub struct CudaGraphExec(*mut c_void);
impl CudaGraphExec {
    pub fn capture<F: FnOnce(&CudaStream)>(stream: &CudaStream, f: F) -> Self {
        assert_eq!(unsafe { gpu_graph_begin_capture(stream.raw()) }, 0);
        f(stream);
        let exec = unsafe { gpu_graph_end_capture(stream.raw()) };
        assert!(!exec.is_null(), "gpu_graph_end_capture failed");
        Self(exec)
    }
    pub fn launch(&self, stream: &CudaStream) {
        assert_eq!(unsafe { gpu_graph_launch(self.0, stream.raw()) }, 0);
    }
}
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { gpu_graph_destroy(self.0); } }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Q8PacketLayout {
    pub q_bytes: usize,
    pub sx_off: usize,
    pub sumx_off: usize,
    pub total_bytes: usize,
}

impl Q8PacketLayout {
    pub fn for_elems(elems: usize) -> Self {
        let g = elems / 64;
        let q_bytes = (elems + 63) & !63;
        let sx_bytes = (g * 4 + 63) & !63;
        let sumx_bytes = (g * 4 + 63) & !63;
        Self {
            q_bytes,
            sx_off: q_bytes,
            sumx_off: q_bytes + sx_bytes,
            total_bytes: q_bytes + sx_bytes + sumx_bytes,
        }
    }
}
