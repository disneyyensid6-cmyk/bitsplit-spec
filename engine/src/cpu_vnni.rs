#![allow(dead_code)]
use std::alloc::{alloc, dealloc, Layout};
use std::arch::asm;
use std::arch::x86_64::*;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::bsplit::CpuEmbedQ4;

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadAffinityMask(h_thread: *mut std::ffi::c_void, dw_mask: usize) -> usize;
}

fn pin_current_thread(logical_cpu: usize) {
    unsafe {
        let h = GetCurrentThread();
        let _ = SetThreadAffinityMask(h, 1usize << (logical_cpu & 63));
    }
}

#[inline]
#[target_feature(enable = "f16c")]
pub unsafe fn f16_to_f32_hw(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16x4_to_f32x4_hw(s0: u16, s1: u16, s2: u16, s3: u16) -> __m128 {
    let packed: u64 = (s0 as u64) | ((s1 as u64) << 16) | ((s2 as u64) << 32) | ((s3 as u64) << 48);
    _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64))
}

#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn vpdpbusd(acc: __m256i, a_u8: __m256i, b_i8: __m256i) -> __m256i {
    let mut out = acc;
    asm!(
        "{{vex}} vpdpbusd {acc}, {a}, {b}",
        acc = inout(ymm_reg) out,
        a = in(ymm_reg) a_u8,
        b = in(ymm_reg) b_i8,
        options(pure, nomem, nostack)
    );
    out
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let s01 = _mm256_hadd_epi32(a0, a1);
    let s23 = _mm256_hadd_epi32(a2, a3);
    let s0123 = _mm256_hadd_epi32(s01, s23);
    _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum1_epi32(a: __m256i) -> i32 {
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[inline]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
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

/// 64-byte aligned scratch buffer for packed [G][K][64] X_q8 + [G][8] sx & xb (-1.5*sx*sumx)
struct AlignedScratch {
    xq_p: *mut i8,
    sx_p: *mut f32,
    xb_p: *mut f32,
    xq_layout: Layout,
    fl_layout: Layout,
    cap_g: usize,
    cap_k: usize,
}
unsafe impl Send for AlignedScratch {}
unsafe impl Sync for AlignedScratch {}

impl AlignedScratch {
    fn new(max_k: usize, max_n: usize) -> Self {
        let cap_g = (max_n >> 6).max(1);
        let cap_k = max_k.max(8);
        let xq_layout = Layout::from_size_align(cap_g * cap_k * 64, 64).unwrap();
        let fl_layout = Layout::from_size_align(cap_g * 8 * 4, 64).unwrap();
        let xq_p = unsafe { alloc(xq_layout) as *mut i8 };
        let sx_p = unsafe { alloc(fl_layout) as *mut f32 };
        let xb_p = unsafe { alloc(fl_layout) as *mut f32 };
        assert!(!xq_p.is_null() && !sx_p.is_null() && !xb_p.is_null());
        Self { xq_p, sx_p, xb_p, xq_layout, fl_layout, cap_g, cap_k }
    }

    /// Pack X_q8 [K, N] -> [G, K, 64] and precompute sx [G, 8] & xb = -1.5*sx*sumx [G, 8] ONCE per phase!
    unsafe fn pack(&mut self, xq8: *const i8, sx: *const f32, sumx: *const i32, k: usize, n: usize) {
        let g_count = n >> 6;
        debug_assert!(g_count <= self.cap_g && k <= self.cap_k);
        for g in 0..g_count {
            let dst_x = self.xq_p.add(g * k * 64);
            let dst_s = self.sx_p.add(g * 8);
            let dst_b = self.xb_p.add(g * 8);
            for kk in 0..k {
                let src = xq8.add((kk * g_count + g) * 64);
                ptr::copy_nonoverlapping(src, dst_x.add(kk * 64), 64);
                let s = *sx.add(kk * g_count + g);
                let sm = (*sumx.add(kk * g_count + g)) as f32;
                *dst_s.add(kk) = s;
                *dst_b.add(kk) = -1.5 * s * sm;
            }
            for kk in k..8 {
                *dst_s.add(kk) = 0.0;
                *dst_b.add(kk) = 0.0;
            }
        }
    }
}

impl Drop for AlignedScratch {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.xq_p as *mut u8, self.xq_layout);
            dealloc(self.sx_p as *mut u8, self.fl_layout);
            dealloc(self.xb_p as *mut u8, self.fl_layout);
        }
    }
}

/// K = 1: 4-row-tiled AVX-VNNI + 4-way hsum4_epi32 (hits 30+ GB/s DDR4!)
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn lsb_k1_rows(
    w_lsb: *const u8,
    scales: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_out: *mut f32,
    n: usize,
    r_start: usize,
    r_end: usize,
) {
    let g_count = n >> 6;
    let row_w = g_count << 4;
    let sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();

    let mut row = r_start;
    while row + 4 <= r_end {
        let mut f_acc4 = _mm_setzero_ps();
        let wb0 = w_lsb.add(row * row_w);
        let wb1 = w_lsb.add((row + 1) * row_w);
        let wb2 = w_lsb.add((row + 2) * row_w);
        let wb3 = w_lsb.add((row + 3) * row_w);
        let sb0 = scales.add(row * g_count);
        let sb1 = scales.add((row + 1) * g_count);
        let sb2 = scales.add((row + 2) * g_count);
        let sb3 = scales.add((row + 3) * g_count);

        for g in 0..g_count {
            let xg = xq_p.add(g << 6);
            let x0 = _mm256_load_si256(xg as *const __m256i);
            let x1 = _mm256_load_si256(xg.add(32) as *const __m256i);

            macro_rules! dot_row {
                ($wb:expr) => {{
                    let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128($wb.add(g << 4) as *const __m128i));
                    let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh0), mask03);
                    let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh1), mask03);
                    dpbusd(dpbusd(zero, w0, x0), w1, x1)
                }};
            }
            let a0 = dot_row!(wb0);
            let a1 = dot_row!(wb1);
            let a2 = dot_row!(wb2);
            let a3 = dot_row!(wb3);

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sw4 = f16x4_to_f32x4_hw(*sb0.add(g), *sb1.add(g), *sb2.add(g), *sb3.add(g));
            let term = _mm_fmadd_ps(dot4, _mm_set1_ps(*sx_p.add(g * 8)), _mm_set1_ps(*xb_p.add(g * 8)));
            f_acc4 = _mm_fmadd_ps(term, sw4, f_acc4);
        }
        _mm_storeu_ps(y_out.add(row), f_acc4);
        row += 4;
    }

    while row < r_end {
        let mut acc = 0.0f32;
        let wb = w_lsb.add(row * row_w);
        let sb = scales.add(row * g_count);
        for g in 0..g_count {
            let xg = xq_p.add(g << 6);
            let x0 = _mm256_load_si256(xg as *const __m256i);
            let x1 = _mm256_load_si256(xg.add(32) as *const __m256i);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(wb.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh0), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh1), mask03);
            let d = hsum1_epi32(dpbusd(dpbusd(zero, w0, x0), w1, x1)) as f32;
            let sw = f16_to_f32_hw(*sb.add(g));
            acc = sw.mul_add(d.mul_add(*sx_p.add(g * 8), *xb_p.add(g * 8)), acc);
        }
        *y_out.add(row) = acc;
        row += 1;
    }
}

/// K = 2: 2-row-tiled interleaved AVX-VNNI + 4-way hsum4_epi32
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn lsb_k2_rows(
    w_lsb: *const u8,
    scales: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_out: *mut f32,
    m: usize,
    n: usize,
    r_start: usize,
    r_end: usize,
) {
    let g_count = n >> 6;
    let row_w = g_count << 4;
    let sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();

    let mut row = r_start;
    while row + 2 <= r_end {
        let mut f_acc4 = _mm_setzero_ps();
        let wb0 = w_lsb.add(row * row_w);
        let wb1 = w_lsb.add((row + 1) * row_w);
        let sb0 = scales.add(row * g_count);
        let sb1 = scales.add((row + 1) * g_count);

        for g in 0..g_count {
            let xg = xq_p.add(g * 128);
            let x00 = _mm256_load_si256(xg as *const __m256i);
            let x01 = _mm256_load_si256(xg.add(32) as *const __m256i);
            let x10 = _mm256_load_si256(xg.add(64) as *const __m256i);
            let x11 = _mm256_load_si256(xg.add(96) as *const __m256i);

            let d0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(wb0.add(g << 4) as *const __m128i));
            let w00 = _mm256_and_si256(_mm256_srlv_epi32(d0, sh0), mask03);
            let w01 = _mm256_and_si256(_mm256_srlv_epi32(d0, sh1), mask03);
            let mut a0 = dpbusd(zero, w00, x00);
            let mut a1 = dpbusd(zero, w00, x10);
            a0 = dpbusd(a0, w01, x01);
            a1 = dpbusd(a1, w01, x11);

            let d1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(wb1.add(g << 4) as *const __m128i));
            let w10 = _mm256_and_si256(_mm256_srlv_epi32(d1, sh0), mask03);
            let w11 = _mm256_and_si256(_mm256_srlv_epi32(d1, sh1), mask03);
            let mut a2 = dpbusd(zero, w10, x00);
            let mut a3 = dpbusd(zero, w10, x10);
            a2 = dpbusd(a2, w11, x01);
            a3 = dpbusd(a3, w11, x11);

            let dot4 = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sx_g = _mm_load_ps(sx_p.add(g * 8));
            let xb_g = _mm_load_ps(xb_p.add(g * 8));
            let sx4 = _mm_movelh_ps(sx_g, sx_g);
            let xb4 = _mm_movelh_ps(xb_g, xb_g);
            let sw0 = f16_to_f32_hw(*sb0.add(g));
            let sw1 = f16_to_f32_hw(*sb1.add(g));
            let sw4 = _mm_setr_ps(sw0, sw0, sw1, sw1);
            f_acc4 = _mm_fmadd_ps(_mm_fmadd_ps(dot4, sx4, xb4), sw4, f_acc4);
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc4);
        *y_out.add(row) = tmp[0];
        *y_out.add(m + row) = tmp[1];
        *y_out.add(row + 1) = tmp[2];
        *y_out.add(m + row + 1) = tmp[3];
        row += 2;
    }
    while row < r_end {
        lsb_k3_or_k4_rows::<2>(w_lsb, scales, xq_p, sx_p, xb_p, y_out, m, n, row, row + 1);
        row += 1;
    }
}

/// K = 3 or K = 4: Sequential DDR4 row streaming + interleaved w0/w1 AVX-VNNI (matches exp2_bench 20.8 GB/s!)
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn lsb_k3_or_k4_rows<const K: usize>(
    w_lsb: *const u8,
    scales: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_out: *mut f32,
    m: usize,
    n: usize,
    r_start: usize,
    r_end: usize,
) {
    let g_count = n >> 6;
    let row_w = g_count << 4;
    let sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();

    for row in r_start..r_end {
        let mut f_acc = _mm_setzero_ps();
        let wb = w_lsb.add(row * row_w);
        let sb = scales.add(row * g_count);

        for g in 0..g_count {
            let xg = xq_p.add(g * K * 64);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(wb.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh0), mask03);

            let mut a0 = dpbusd(zero, w0, _mm256_load_si256(xg as *const __m256i));
            let mut a1 = dpbusd(zero, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
            let mut a2 = if K >= 3 { dpbusd(zero, w0, _mm256_load_si256(xg.add(128) as *const __m256i)) } else { zero };
            let mut a3 = if K >= 4 { dpbusd(zero, w0, _mm256_load_si256(xg.add(192) as *const __m256i)) } else { zero };

            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh1), mask03);
            a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
            a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
            if K >= 3 { a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i)); }
            if K >= 4 { a3 = dpbusd(a3, w1, _mm256_load_si256(xg.add(224) as *const __m256i)); }

            let dot = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let sw = _mm_set1_ps(f16_to_f32_hw(*sb.add(g)));
            let term = _mm_fmadd_ps(dot, _mm_load_ps(sx_p.add(g * 8)), _mm_load_ps(xb_p.add(g * 8)));
            f_acc = _mm_fmadd_ps(term, sw, f_acc);
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc);
        for k in 0..K {
            *y_out.add(k * m + row) = tmp[k];
        }
    }
}

/// K = 5..8: Sequential DDR4 row streaming + interleaved w0/w1 AVX-VNNI + fast K=5 scalar hsum1!
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn lsb_k5_to_k8_rows<const K: usize>(
    w_lsb: *const u8,
    scales: *const u16,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
    y_out: *mut f32,
    m: usize,
    n: usize,
    r_start: usize,
    r_end: usize,
) {
    let g_count = n >> 6;
    let row_w = g_count << 4;
    let sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);
    let mask03 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();

    for row in r_start..r_end {
        let mut f_acc_lo = _mm_setzero_ps();
        let mut f_acc_hi = _mm_setzero_ps();
        let mut f_acc4 = 0.0f32;
        let wb = w_lsb.add(row * row_w);
        let sb = scales.add(row * g_count);

        for g in 0..g_count {
            let xg = xq_p.add(g * K * 64);
            let dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(wb.add(g << 4) as *const __m128i));
            let w0 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh0), mask03);
            let w1 = _mm256_and_si256(_mm256_srlv_epi32(dup, sh1), mask03);
            let sw_s = f16_to_f32_hw(*sb.add(g));
            let sw = _mm_set1_ps(sw_s);

            let mut a0 = dpbusd(zero, w0, _mm256_load_si256(xg as *const __m256i));
            let mut a1 = dpbusd(zero, w0, _mm256_load_si256(xg.add(64) as *const __m256i));
            let mut a2 = dpbusd(zero, w0, _mm256_load_si256(xg.add(128) as *const __m256i));
            let mut a3 = dpbusd(zero, w0, _mm256_load_si256(xg.add(192) as *const __m256i));
            a0 = dpbusd(a0, w1, _mm256_load_si256(xg.add(32) as *const __m256i));
            a1 = dpbusd(a1, w1, _mm256_load_si256(xg.add(96) as *const __m256i));
            a2 = dpbusd(a2, w1, _mm256_load_si256(xg.add(160) as *const __m256i));
            a3 = dpbusd(a3, w1, _mm256_load_si256(xg.add(224) as *const __m256i));
            let dot_lo = _mm_cvtepi32_ps(hsum4_epi32(a0, a1, a2, a3));
            let term_lo = _mm_fmadd_ps(dot_lo, _mm_load_ps(sx_p.add(g * 8)), _mm_load_ps(xb_p.add(g * 8)));
            f_acc_lo = _mm_fmadd_ps(term_lo, sw, f_acc_lo);

            let mut b0 = dpbusd(zero, w0, _mm256_load_si256(xg.add(256) as *const __m256i));
            if K == 5 {
                b0 = dpbusd(b0, w1, _mm256_load_si256(xg.add(288) as *const __m256i));
                let d4 = hsum1_epi32(b0) as f32;
                f_acc4 = sw_s.mul_add(d4.mul_add(*sx_p.add(g * 8 + 4), *xb_p.add(g * 8 + 4)), f_acc4);
            } else {
                let mut b1 = if K >= 6 { dpbusd(zero, w0, _mm256_load_si256(xg.add(320) as *const __m256i)) } else { zero };
                let mut b2 = if K >= 7 { dpbusd(zero, w0, _mm256_load_si256(xg.add(384) as *const __m256i)) } else { zero };
                let mut b3 = if K >= 8 { dpbusd(zero, w0, _mm256_load_si256(xg.add(448) as *const __m256i)) } else { zero };
                b0 = dpbusd(b0, w1, _mm256_load_si256(xg.add(288) as *const __m256i));
                if K >= 6 { b1 = dpbusd(b1, w1, _mm256_load_si256(xg.add(352) as *const __m256i)); }
                if K >= 7 { b2 = dpbusd(b2, w1, _mm256_load_si256(xg.add(416) as *const __m256i)); }
                if K >= 8 { b3 = dpbusd(b3, w1, _mm256_load_si256(xg.add(480) as *const __m256i)); }
                let dot_hi = _mm_cvtepi32_ps(hsum4_epi32(b0, b1, b2, b3));
                let term_hi = _mm_fmadd_ps(dot_hi, _mm_load_ps(sx_p.add(g * 8 + 4)), _mm_load_ps(xb_p.add(g * 8 + 4)));
                f_acc_hi = _mm_fmadd_ps(term_hi, sw, f_acc_hi);
            }
        }
        let mut tmp = [0.0f32; 8];
        _mm_storeu_ps(tmp.as_mut_ptr(), f_acc_lo);
        if K == 5 {
            tmp[4] = f_acc4;
        } else {
            _mm_storeu_ps(tmp.as_mut_ptr().add(4), f_acc_hi);
        }
        for k in 0..K {
            *y_out.add(k * m + row) = tmp[k];
        }
    }
}

#[derive(Clone, Copy)]
pub struct CpuLsbTask {
    pub w_lsb: *const u8,
    pub scales: *const u16,
    pub y_out: *mut f32,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}
unsafe impl Send for CpuLsbTask {}
unsafe impl Sync for CpuLsbTask {}

struct JobState {
    tasks_ptr: *const CpuLsbTask,
    n_tasks: usize,
    xq_p: *const i8,
    sx_p: *const f32,
    xb_p: *const f32,
}
unsafe impl Send for JobState {}
unsafe impl Sync for JobState {}

struct PoolShared {
    n_threads: usize,
    gen: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    job: AtomicPtr<JobState>,
}

pub struct CpuPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    scratch: std::cell::UnsafeCell<AlignedScratch>,
}

impl CpuPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        let core_order = [0usize, 2, 4, 6, 1, 3, 5, 7];
        pin_current_thread(core_order[0]);

        let shared = Arc::new(PoolShared {
            n_threads: n,
            gen: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job: AtomicPtr::new(ptr::null_mut()),
        });

        let mut handles = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            let core_id = core_order[tid % core_order.len()];
            handles.push(thread::spawn(move || {
                pin_current_thread(core_id);
                let mut my_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let g = sh.gen.load(Ordering::Acquire);
                        if g != my_gen {
                            my_gen = g;
                            break;
                        }
                        if sh.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        spins += 1;
                        if spins < 200_000 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    }
                    if sh.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let jptr = sh.job.load(Ordering::Acquire);
                    if !jptr.is_null() {
                        unsafe { execute_slice(&*jptr, tid, sh.n_threads); }
                    }
                    sh.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            shared,
            handles,
            scratch: std::cell::UnsafeCell::new(AlignedScratch::new(8, 32768)),
        }
    }

    pub unsafe fn run_tasks(&self, tasks: &[CpuLsbTask], xq8: *const i8, sx: *const f32, sumx: *const i32) {
        if tasks.is_empty() { return; }
        let sc = &mut *self.scratch.get();
        sc.pack(xq8, sx, sumx, tasks[0].k, tasks[0].n);

        let job = JobState {
            tasks_ptr: tasks.as_ptr(),
            n_tasks: tasks.len(),
            xq_p: sc.xq_p,
            sx_p: sc.sx_p,
            xb_p: sc.xb_p,
        };
        if self.shared.n_threads == 1 {
            execute_slice(&job, 0, 1);
            return;
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.job.store(&job as *const JobState as *mut JobState, Ordering::Release);
        self.shared.gen.fetch_add(1, Ordering::Release);

        execute_slice(&job, 0, self.shared.n_threads);

        let expected = self.shared.n_threads - 1;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.gen.fetch_add(1, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

unsafe fn execute_slice(job: &JobState, tid: usize, n_threads: usize) {
    let tasks = std::slice::from_raw_parts(job.tasks_ptr, job.n_tasks);
    let total_rows: usize = tasks.iter().map(|t| t.m).sum();
    let r0 = (total_rows * tid) / n_threads;
    let r1 = (total_rows * (tid + 1)) / n_threads;
    if r0 >= r1 {
        return;
    }

    let mut base = 0usize;
    for t in tasks {
        let t_end = base + t.m;
        if t_end > r0 && base < r1 {
            let lo = r0.saturating_sub(base);
            let hi = r1.min(t_end) - base;
            match t.k {
                1 => lsb_k1_rows(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.n, lo, hi),
                2 => lsb_k2_rows(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                3 => lsb_k3_or_k4_rows::<3>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                4 => lsb_k3_or_k4_rows::<4>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                5 => lsb_k5_to_k8_rows::<5>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                6 => lsb_k5_to_k8_rows::<6>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                7 => lsb_k5_to_k8_rows::<7>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                8 => lsb_k5_to_k8_rows::<8>(t.w_lsb, t.scales, job.xq_p, job.sx_p, job.xb_p, t.y_out, t.m, t.n, lo, hi),
                other => panic!("Unsupported CPU LSB K={}", other),
            }
        }
        base = t_end;
    }
}

/// Optional CPU Q4 embedding lookup (for untied 14B saving 418 MiB VRAM!)
pub fn cpu_embed_lookup_q4(emb: &CpuEmbedQ4, token_ids: &[i32], out: &mut [f32]) {
    let g_count = emb.hidden / 64;
    let base = emb.buf.as_ptr();
    unsafe {
        let data_ptr = base.add(emb.data_off);
        let scales_ptr = base.add(emb.scales_off) as *const u16;
        let zeros_ptr = emb.zeros_off.map(|o| base.add(o) as *const u16);

        for (k, &tok) in token_ids.iter().enumerate() {
            let t = tok as usize;
            assert!(t < emb.vocab, "token_id {} >= vocab {}", t, emb.vocab);
            let dst = &mut out[k * emb.hidden..(k + 1) * emb.hidden];
            for g in 0..g_count {
                let rg = t * g_count + g;
                let s_g = f16_to_f32_hw(*scales_ptr.add(rg));
                let z_g = match zeros_ptr {
                    Some(zp) => f16_to_f32_hw(*zp.add(rg)),
                    None => -7.5 * s_g,
                };
                let wptr = data_ptr.add(rg * 32);
                for j in 0..32 {
                    let b = *wptr.add(j);
                    dst[g * 64 + j] = s_g * ((b & 0x0F) as f32) + z_g;
                    dst[g * 64 + j + 32] = s_g * ((b >> 4) as f32) + z_g;
                }
            }
        }
    }
}
