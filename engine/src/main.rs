mod bsplit;
mod cpu_vnni;
mod ffi;
mod tokenizer;

use std::ffi::c_void;
use std::io::{self, Write};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{fence, AtomicU32, Ordering};
use std::time::Instant;

use bsplit::{load_bsplit, LoadedModel};
use cpu_vnni::{cpu_embed_lookup_q4, CpuLsbTask, CpuPool};
use ffi::*;
use tokenizer::BpeTokenizer;

const MAX_BATCH: usize = 8;
const PREFILL_CHUNK: usize = 512;
const CUBLAS_THRESHOLD: usize = 128;
const CTRL_OUT_OFF: usize = 544;

struct RuntimeBuffers {
    max_ctx: usize,
    q_dim: usize,
    kv_dim: usize,
    kv_k: Vec<DevBuf<u16>>, // [n_layers][max_ctx * n_kv_heads * head_dim] FP16
    kv_v: Vec<DevBuf<u16>>,

    // Permanent decode buffers (sized strictly for MAX_BATCH=8 -> ~7 MiB total, fixed pointers for CUDA Graphs!)
    d_x: DevBuf<f32>,    // [MAX_BATCH * hidden]
    d_norm: DevBuf<f32>, // [MAX_BATCH * hidden]
    d_gate: DevBuf<f32>, // [MAX_BATCH * max(inter, q_dim+2*kv_dim)] — aliases d_q/d_k/d_v & d_act!
    d_up: DevBuf<f32>,   // [MAX_BATCH * max(inter, q_dim)] — aliases d_attn_out during Attn!
    d_logits: DevBuf<f32>, // [MAX_BATCH * vocab]
    d_q8_mlp: DevBuf<u8>,  // [MAX_BATCH * max_dim] Q8 packet

    h_q8_m: MappedBuf<u8>,
    h_dy_m: MappedBuf<f32>,
    h_embed_m: MappedBuf<f32>,

    // Control mapped buffer: [0]=pos, [16..528]=in_tok_ids (up to 512), [544..552]=out_argmax_ids
    h_ctrl_m: MappedBuf<i32>,
    // Sync flags: [0]=gpu_flag, [16]=cpu_flag
    h_flags_m: MappedBuf<u32>,
    d_dev_flags: DevBuf<u32>, // [0]=d_done_cnt, [1]=d_go_flag
}

/// On-demand Prefill Scratch allocated ONLY for the exact prompt chunk size (<= PREFILL_CHUNK)
/// and freed immediately after prefill so 100% of VRAM headroom is available during Decode!
struct PrefillScratch {
    cap: usize,
    q_dim: usize,
    kv_dim: usize,
    d_x: DevBuf<f32>,
    d_norm: DevBuf<f32>,
    d_gate: DevBuf<f32>,          // aliases d_q/d_k/d_v/d_act
    d_up: DevBuf<f32>,            // aliases d_attn_out
    d_q8_or_fp16: DevBuf<u8>,     // aliases Q8 packet (K<=128) or FP16 activations (K>128)
    d_lsb_stage: [DevBuf<u8>; 2], // 2-slot async PCIe DMA double-buffer
    d_w_fp16: Option<DevBuf<u16>>, // allocated ONLY when cap > CUBLAS_THRESHOLD!
}

impl PrefillScratch {
    fn new(m: &LoadedModel, cap: usize) -> Self {
        let h = &m.header;
        let hidden = h.hidden_size as usize;
        let inter = h.intermediate_size as usize;
        let q_dim = (h.n_heads * h.head_dim) as usize;
        let kv_dim = (h.n_kv_heads * h.head_dim) as usize;
        let max_dim = hidden.max(inter).max(q_dim);
        let pkt = Q8PacketLayout::for_elems(cap * max_dim);
        let q8_or_fp16_bytes = pkt.total_bytes.max(cap * max_dim * 2);
        let need_split_dma = m.n_gpu_full_layers < (h.n_layers as usize);
        let stage_bytes = if need_split_dma { m.max_proj_lsb_bytes.max(64) } else { 64 };
        let d_w_fp16 = if cap > CUBLAS_THRESHOLD {
            let elems = (inter * hidden).max(q_dim * hidden).min(17_694_720); // 33.75 MiB cap
            Some(DevBuf::new(elems))
        } else {
            None
        };
        Self {
            cap,
            q_dim,
            kv_dim,
            d_x: DevBuf::new(cap * hidden),
            d_norm: DevBuf::new(cap * hidden),
            d_gate: DevBuf::new(cap * inter.max(q_dim + 2 * kv_dim)),
            d_up: DevBuf::new(cap * inter.max(q_dim)),
            d_q8_or_fp16: DevBuf::new(q8_or_fp16_bytes),
            d_lsb_stage: [DevBuf::new(stage_bytes), DevBuf::new(stage_bytes)],
            d_w_fp16,
        }
    }

    #[inline] fn d_q_ptr(&self) -> *const f32 { self.d_gate.as_ptr() }
    #[inline] fn d_k_ptr(&self) -> *const f32 { unsafe { self.d_gate.as_ptr().add(self.cap * self.q_dim) } }
    #[inline] fn d_v_ptr(&self) -> *const f32 { unsafe { self.d_gate.as_ptr().add(self.cap * (self.q_dim + self.kv_dim)) } }
    #[inline] fn d_attn_out_ptr(&self) -> *const f32 { self.d_up.as_ptr() }
    #[inline] fn d_act_ptr(&self) -> *const f32 { self.d_gate.as_ptr() }
    #[inline] fn d_q8_ptr(&self) -> *const u8 { self.d_q8_or_fp16.as_ptr() }
    #[inline] fn d_x_fp16_ptr(&self) -> *const c_void { self.d_q8_or_fp16.as_ptr() as *const c_void }
}

impl RuntimeBuffers {
    fn new(m: &LoadedModel, max_ctx: usize) -> Self {
        let h = &m.header;
        let n_layers = h.n_layers as usize;
        let hidden = h.hidden_size as usize;
        let inter = h.intermediate_size as usize;
        let n_heads = h.n_heads as usize;
        let n_kv_heads = h.n_kv_heads as usize;
        let head_dim = h.head_dim as usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab = h.vocab_size as usize;

        let kv_elems = max_ctx * n_kv_heads * head_dim;
        let mut kv_k = Vec::with_capacity(n_layers);
        let mut kv_v = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            kv_k.push(DevBuf::<u16>::new(kv_elems));
            kv_v.push(DevBuf::<u16>::new(kv_elems));
        }

        let max_dim = hidden.max(inter).max(q_dim);
        let max_pkt_decode = Q8PacketLayout::for_elems(MAX_BATCH * max_dim);
        let max_dy = (2 * MAX_BATCH * inter).max(MAX_BATCH * hidden);

        Self {
            max_ctx,
            q_dim,
            kv_dim,
            kv_k,
            kv_v,
            d_x: DevBuf::new(MAX_BATCH * hidden),
            d_norm: DevBuf::new(MAX_BATCH * hidden),
            d_gate: DevBuf::new(MAX_BATCH * inter.max(q_dim + 2 * kv_dim)),
            d_up: DevBuf::new(MAX_BATCH * inter.max(q_dim)),
            d_logits: DevBuf::new(MAX_BATCH * vocab),
            d_q8_mlp: DevBuf::new(max_pkt_decode.total_bytes),
            h_q8_m: MappedBuf::new(max_pkt_decode.total_bytes),
            h_dy_m: MappedBuf::new(max_dy),
            h_embed_m: MappedBuf::new(PREFILL_CHUNK * hidden),
            h_ctrl_m: MappedBuf::new(640),
            h_flags_m: MappedBuf::new(32),
            d_dev_flags: DevBuf::new(4),
        }
    }

    #[inline] fn d_q_ptr(&self) -> *const f32 { self.d_gate.as_ptr() }
    #[inline] fn d_k_ptr(&self) -> *const f32 { unsafe { self.d_gate.as_ptr().add(MAX_BATCH * self.q_dim) } }
    #[inline] fn d_v_ptr(&self) -> *const f32 { unsafe { self.d_gate.as_ptr().add(MAX_BATCH * (self.q_dim + self.kv_dim)) } }
    #[inline] fn d_attn_out_ptr(&self) -> *const f32 { self.d_up.as_ptr() }
    #[inline] fn d_act_ptr(&self) -> *const f32 { self.d_gate.as_ptr() }
    #[inline] fn d_q8_attn_ptr(&self) -> *const u8 { self.d_q8_mlp.as_ptr() }

    fn ctrl_pos_dev(&self) -> *const c_int { self.h_ctrl_m.dev_ptr() as *const c_int }
    fn ctrl_in_toks_dev(&self) -> *const i32 { unsafe { self.h_ctrl_m.dev_ptr().add(16) } }
    fn ctrl_out_ids_dev(&self) -> *mut i32 { unsafe { self.h_ctrl_m.dev_ptr().add(CTRL_OUT_OFF) } }

    fn gpu_flag_h(&self) -> &AtomicU32 { unsafe { &*(self.h_flags_m.as_ptr() as *const AtomicU32) } }
    fn cpu_flag_h(&self) -> &AtomicU32 { unsafe { &*(self.h_flags_m.as_ptr().add(16) as *const AtomicU32) } }
    fn gpu_flag_d(&self) -> *mut u32 { self.h_flags_m.dev_ptr() }
    fn cpu_flag_d(&self) -> *const u32 { unsafe { self.h_flags_m.dev_ptr().add(16) } }
    fn d_done_cnt(&self) -> *mut u32 { self.d_dev_flags.as_ptr() as *mut u32 }
    fn d_go_flag(&self) -> *mut u32 { unsafe { self.d_dev_flags.as_ptr().add(1) as *mut u32 } }
}

/// Enqueue GPU-only Draft pass (K tokens, uses ONLY 2-bit W_MSB in VRAM + 4-bit Attention — ZERO CPU!)
fn enqueue_gpu_draft(m: &LoadedModel, b: &RuntimeBuffers, k: usize, s: &CudaStream) {
    let h = &m.header;
    let hidden = h.hidden_size as usize;
    let inter = h.intermediate_size as usize;
    let n_heads = h.n_heads as usize;
    let n_kv_heads = h.n_kv_heads as usize;
    let head_dim = h.head_dim as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab = h.vocab_size as usize;
    let ki = k as c_int;

    let pkt_h = Q8PacketLayout::for_elems(k * hidden);
    let pkt_q = Q8PacketLayout::for_elems(k * q_dim);
    let pkt_i = Q8PacketLayout::for_elems(k * inter);

    unsafe {
        if let Some(emb) = m.gpu_embed {
            assert_eq!(gpu_embed_lookup_q4(emb.data, emb.scales, emb.zeros, b.ctrl_in_toks_dev(), b.d_x.as_ptr() as *mut f32, hidden as c_int, ki, s.raw()), 0);
        } else {
            assert_eq!(gpu_memcpy_h2d_async(b.d_x.as_ptr() as *mut c_void, b.h_embed_m.as_ptr() as *const c_void, k * hidden * 4, s.raw()), 0);
        }

        for (l, lw) in m.layers.iter().enumerate() {
            // 1. Input RMSNorm + Attention Q/K/V (4-bit)
            assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), lw.d_input_ln, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
            assert_eq!(gpu_quantize_x_q8(b.d_norm.as_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);

            let xq = b.d_q8_attn_ptr() as *const i8;
            let sx = b.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32;
            let sm = b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32;

            assert_eq!(gpu_gemm_q4_q8(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xq, sx, sm, lw.attn_q.bias, ptr::null(), b.d_q_ptr() as *mut f32, q_dim as c_int, hidden as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xq, sx, sm, lw.attn_k.bias, ptr::null(), b.d_k_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xq, sx, sm, lw.attn_v.bias, ptr::null(), b.d_v_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);

            // 2. NeoX RoPE + FP16 KV Cache Write + Causal GQA Attention + O_proj (+ residual d_x)
            assert_eq!(gpu_rope_and_kv_write(b.d_q_ptr() as *mut f32, b.d_k_ptr(), b.d_v_ptr(), b.kv_k[l].as_ptr() as *mut c_void, b.kv_v[l].as_ptr() as *mut c_void, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, h.rope_theta, s.raw()), 0);
            assert_eq!(gpu_gqa_attention(b.d_q_ptr(), b.kv_k[l].as_ptr() as *const c_void, b.kv_v[l].as_ptr() as *const c_void, b.d_attn_out_ptr() as *mut f32, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, s.raw()), 0);

            assert_eq!(gpu_quantize_x_q8(b.d_attn_out_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_q.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_q.sumx_off) as *mut i32, q_dim as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, b.d_q8_attn_ptr() as *const i8, b.d_q8_attn_ptr().add(pkt_q.sx_off) as *const f32, b.d_q8_attn_ptr().add(pkt_q.sumx_off) as *const i32, lw.attn_o.bias, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, q_dim as c_int, ki, s.raw()), 0);

            // 3. Post-Attn RMSNorm + FWHT-64 + GPU-ONLY 2-bit W_MSB MLP!
            assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), lw.d_post_ln, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
            assert_eq!(gpu_fwht64_quantize_q8(b.d_norm.as_ptr(), b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);

            let mxq = b.d_q8_mlp.as_ptr() as *const i8;
            let msx = b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *const f32;
            let msm = b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *const i32;

            if lw.is_full_gpu() {
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_w_lsb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, mxq, msx, msm, ptr::null(), b.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_up.d_w_msb, lw.mlp_up.d_w_lsb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, mxq, msx, msm, ptr::null(), b.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_swiglu(b.d_gate.as_ptr(), b.d_up.as_ptr(), b.d_act_ptr() as *mut f32, (k * inter) as c_int, s.raw()), 0);

                assert_eq!(gpu_fwht64_quantize_q8(b.d_act_ptr(), b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *mut i32, inter as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_down.d_w_msb, lw.mlp_down.d_w_lsb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, b.d_q8_mlp.as_ptr() as *const i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *const f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *const i32, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
            } else {
                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, mxq, msx, msm, ptr::null(), b.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_up.d_w_msb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, mxq, msx, msm, ptr::null(), b.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_swiglu(b.d_gate.as_ptr(), b.d_up.as_ptr(), b.d_act_ptr() as *mut f32, (k * inter) as c_int, s.raw()), 0);

                assert_eq!(gpu_fwht64_quantize_q8(b.d_act_ptr(), b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *mut i32, inter as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_down.d_w_msb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, b.d_q8_mlp.as_ptr() as *const i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *const f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *const i32, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
            }
        }

        // 4. Final RMSNorm + LM Head + Argmax
        assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), m.d_final_norm, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
        assert_eq!(gpu_quantize_x_q8(b.d_norm.as_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);
        assert_eq!(gpu_gemm_q4_q8(m.lm_head.data, m.lm_head.scales, m.lm_head.zeros, b.d_q8_attn_ptr() as *const i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32, ptr::null(), ptr::null(), b.d_logits.as_ptr() as *mut f32, vocab as c_int, hidden as c_int, ki, s.raw()), 0);
        assert_eq!(gpu_argmax_f32(b.d_logits.as_ptr(), b.ctrl_out_ids_dev(), vocab as c_int, ki, s.raw()), 0);
    }
}

/// Enqueue FULL EXACT Zero-PCIe BitSplit Co-Exec GPU side (Strat 8: Zero-Copy Mapped Handshake!).
/// Capturable into ONE single CUDA Graph for all n_layers!
fn enqueue_gpu_coexec_full(m: &LoadedModel, b: &RuntimeBuffers, k: usize, s: &CudaStream) {
    let h = &m.header;
    let hidden = h.hidden_size as usize;
    let inter = h.intermediate_size as usize;
    let n_heads = h.n_heads as usize;
    let n_kv_heads = h.n_kv_heads as usize;
    let head_dim = h.head_dim as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab = h.vocab_size as usize;
    let ki = k as c_int;

    let pkt_h = Q8PacketLayout::for_elems(k * hidden);
    let pkt_q = Q8PacketLayout::for_elems(k * q_dim);
    let pkt_i = Q8PacketLayout::for_elems(k * inter);

    unsafe {
        assert_eq!(gpu_reset_dev_flags(b.d_done_cnt(), b.d_go_flag(), s.raw()), 0);

        if let Some(emb) = m.gpu_embed {
            assert_eq!(gpu_embed_lookup_q4(emb.data, emb.scales, emb.zeros, b.ctrl_in_toks_dev(), b.d_x.as_ptr() as *mut f32, hidden as c_int, ki, s.raw()), 0);
        } else {
            assert_eq!(gpu_memcpy_h2d_async(b.d_x.as_ptr() as *mut c_void, b.h_embed_m.as_ptr() as *const c_void, k * hidden * 4, s.raw()), 0);
        }

        let mut seq = 0u32;
        for (l, lw) in m.layers.iter().enumerate() {
            // 1. Attention (exact 4-bit on GPU)
            assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), lw.d_input_ln, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
            assert_eq!(gpu_quantize_x_q8(b.d_norm.as_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);

            let xq = b.d_q8_attn_ptr() as *const i8;
            let sx = b.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32;
            let sm = b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32;

            assert_eq!(gpu_gemm_q4_q8(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xq, sx, sm, lw.attn_q.bias, ptr::null(), b.d_q_ptr() as *mut f32, q_dim as c_int, hidden as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xq, sx, sm, lw.attn_k.bias, ptr::null(), b.d_k_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xq, sx, sm, lw.attn_v.bias, ptr::null(), b.d_v_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);

            assert_eq!(gpu_rope_and_kv_write(b.d_q_ptr() as *mut f32, b.d_k_ptr(), b.d_v_ptr(), b.kv_k[l].as_ptr() as *mut c_void, b.kv_v[l].as_ptr() as *mut c_void, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, h.rope_theta, s.raw()), 0);
            assert_eq!(gpu_gqa_attention(b.d_q_ptr(), b.kv_k[l].as_ptr() as *const c_void, b.kv_v[l].as_ptr() as *const c_void, b.d_attn_out_ptr() as *mut f32, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, s.raw()), 0);

            assert_eq!(gpu_quantize_x_q8(b.d_attn_out_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_q.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_q.sumx_off) as *mut i32, q_dim as c_int, ki, s.raw()), 0);
            assert_eq!(gpu_gemm_q4_q8(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, b.d_q8_attn_ptr() as *const i8, b.d_q8_attn_ptr().add(pkt_q.sx_off) as *const f32, b.d_q8_attn_ptr().add(pkt_q.sumx_off) as *const i32, lw.attn_o.bias, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, q_dim as c_int, ki, s.raw()), 0);

            // 2. Post-Attn RMSNorm + MLP (either Full-4b GPU Sandwich layer OR Zero-PCIe BitSplit Co-Exec!)
            assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), lw.d_post_ln, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
            if lw.is_full_gpu() {
                assert_eq!(gpu_fwht64_quantize_q8(b.d_norm.as_ptr(), b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);
                let mxq = b.d_q8_mlp.as_ptr() as *const i8;
                let msx = b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *const f32;
                let msm = b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *const i32;
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_w_lsb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, mxq, msx, msm, ptr::null(), b.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_up.d_w_msb, lw.mlp_up.d_w_lsb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, mxq, msx, msm, ptr::null(), b.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_swiglu(b.d_gate.as_ptr(), b.d_up.as_ptr(), b.d_act_ptr() as *mut f32, (k * inter) as c_int, s.raw()), 0);
                assert_eq!(gpu_fwht64_quantize_q8(b.d_act_ptr(), b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *mut i32, inter as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_full_q8(lw.mlp_down.d_w_msb, lw.mlp_down.d_w_lsb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, b.d_q8_mlp.as_ptr() as *const i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *const f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *const i32, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
            } else {
                seq += 1;
                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                    b.d_norm.as_ptr(),
                    b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *mut i32,
                    b.h_q8_m.dev_ptr() as *mut i8, b.h_q8_m.dev_ptr().add(pkt_h.sx_off) as *mut f32, b.h_q8_m.dev_ptr().add(pkt_h.sumx_off) as *mut i32,
                    b.d_done_cnt(), b.gpu_flag_d(), seq,
                    hidden as c_int, ki, s.raw(),
                ), 0);

                let mxq = b.d_q8_mlp.as_ptr() as *const i8;
                let msx = b.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *const f32;
                let msm = b.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *const i32;

                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, mxq, msx, msm, ptr::null(), b.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_up.d_w_msb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, mxq, msx, msm, ptr::null(), b.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);

                // Fused wait + Gate/Up LSB delta add + SwiGLU in-place into d_gate/d_act!
                assert_eq!(gpu_wait_and_add_gate_up_swiglu_mapped(
                    b.d_gate.as_ptr(), b.d_up.as_ptr(),
                    b.h_dy_m.dev_ptr(), b.h_dy_m.dev_ptr().add(k * inter),
                    b.d_act_ptr() as *mut f32,
                    b.cpu_flag_d(), b.d_go_flag(), seq, (k * inter) as c_int, s.raw(),
                ), 0);

                // 3. Phase B (Down Co-Exec: GPU W_MSB (+residual d_x) || CPU AVX-VNNI W_LSB!)
                seq += 1;
                assert_eq!(gpu_fwht64_quantize_q8_mapped(
                    b.d_act_ptr(),
                    b.d_q8_mlp.as_ptr() as *mut i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *mut f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *mut i32,
                    b.h_q8_m.dev_ptr() as *mut i8, b.h_q8_m.dev_ptr().add(pkt_i.sx_off) as *mut f32, b.h_q8_m.dev_ptr().add(pkt_i.sumx_off) as *mut i32,
                    b.d_done_cnt(), b.gpu_flag_d(), seq,
                    inter as c_int, ki, s.raw(),
                ), 0);

                assert_eq!(gpu_gemm_w2_msb_q8(lw.mlp_down.d_w_msb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, b.d_q8_mlp.as_ptr() as *const i8, b.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *const f32, b.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *const i32, b.d_x.as_ptr(), b.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
                assert_eq!(gpu_wait_and_add_delta_mapped(b.d_x.as_ptr() as *mut f32, b.h_dy_m.dev_ptr(), ptr::null(), b.cpu_flag_d(), b.d_go_flag(), seq, (k * hidden) as c_int, s.raw()), 0);
            }
        }

        // 4. Final RMSNorm + LM Head + Argmax
        assert_eq!(gpu_rmsnorm(b.d_x.as_ptr(), m.d_final_norm, b.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
        assert_eq!(gpu_quantize_x_q8(b.d_norm.as_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);
        assert_eq!(gpu_gemm_q4_q8(m.lm_head.data, m.lm_head.scales, m.lm_head.zeros, b.d_q8_attn_ptr() as *const i8, b.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32, b.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32, ptr::null(), ptr::null(), b.d_logits.as_ptr() as *mut f32, vocab as c_int, hidden as c_int, ki, s.raw()), 0);
        assert_eq!(gpu_argmax_f32(b.d_logits.as_ptr(), b.ctrl_out_ids_dev(), vocab as c_int, ki, s.raw()), 0);
    }
}

/// CPU side lockstep worker for FULL EXACT Zero-PCIe BitSplit Co-Exec (runs simultaneously with GPU!)
fn run_cpu_coexec_loop(m: &LoadedModel, b: &mut RuntimeBuffers, pool: &CpuPool, k: usize) {
    let hidden = m.header.hidden_size as usize;
    let inter = m.header.intermediate_size as usize;
    let pkt_h = Q8PacketLayout::for_elems(k * hidden);
    let pkt_i = Q8PacketLayout::for_elems(k * inter);

    let mut seq = 0u32;
    for lw in &m.layers {
        if lw.is_full_gpu() { continue; }
        // Phase A: Gate + Up LSB
        seq += 1;
        while b.gpu_flag_h().load(Ordering::Acquire) < seq {
            std::hint::spin_loop();
        }
        unsafe {
            let tasks = [
                CpuLsbTask {
                    w_lsb: lw.mlp_gate.h_w_lsb,
                    scales: lw.mlp_gate.h_scales,
                    y_out: b.h_dy_m.as_mut_ptr(),
                    m: inter,
                    n: hidden,
                    k,
                },
                CpuLsbTask {
                    w_lsb: lw.mlp_up.h_w_lsb,
                    scales: lw.mlp_up.h_scales,
                    y_out: b.h_dy_m.as_mut_ptr().add(k * inter),
                    m: inter,
                    n: hidden,
                    k,
                },
            ];
            pool.run_tasks(
                &tasks,
                b.h_q8_m.as_ptr() as *const i8,
                b.h_q8_m.as_ptr().add(pkt_h.sx_off) as *const f32,
                b.h_q8_m.as_ptr().add(pkt_h.sumx_off) as *const i32,
            );
        }
        fence(Ordering::SeqCst);
        b.cpu_flag_h().store(seq, Ordering::Release);

        // Phase B: Down LSB
        seq += 1;
        while b.gpu_flag_h().load(Ordering::Acquire) < seq {
            std::hint::spin_loop();
        }
        unsafe {
            let tasks = [CpuLsbTask {
                w_lsb: lw.mlp_down.h_w_lsb,
                scales: lw.mlp_down.h_scales,
                y_out: b.h_dy_m.as_mut_ptr(),
                m: hidden,
                n: inter,
                k,
            }];
            pool.run_tasks(
                &tasks,
                b.h_q8_m.as_ptr() as *const i8,
                b.h_q8_m.as_ptr().add(pkt_i.sx_off) as *const f32,
                b.h_q8_m.as_ptr().add(pkt_i.sumx_off) as *const i32,
            );
        }
        fence(Ordering::SeqCst);
        b.cpu_flag_h().store(seq, Ordering::Release);
    }
}

struct Engine {
    model: LoadedModel,
    bufs: RuntimeBuffers,
    stream: CudaStream,
    copy_stream: CudaStream,
    ev_copy_done: [CudaEvent; 2],
    ev_comp_done: [CudaEvent; 2],
    pool: CpuPool,
    use_graph: bool,
    use_tc_prefill: bool,
    draft_graph_k1: Option<CudaGraphExec>,
    coexec_graphs: Vec<Option<CudaGraphExec>>, // indexed by K (1..=MAX_BATCH)
}

impl Engine {
    fn new(model: LoadedModel, max_ctx: usize, n_threads: usize, use_graph: bool, use_tc_prefill: bool) -> Self {
        let bufs = RuntimeBuffers::new(&model, max_ctx);
        let stream = CudaStream::new();
        let copy_stream = CudaStream::new();
        let ev_copy_done = [CudaEvent::new(), CudaEvent::new()];
        let ev_comp_done = [CudaEvent::new(), CudaEvent::new()];
        let pool = CpuPool::new(n_threads);
        let mut coexec_graphs = Vec::with_capacity(MAX_BATCH + 1);
        for _ in 0..=MAX_BATCH {
            coexec_graphs.push(None);
        }
        Self {
            model,
            bufs,
            stream,
            copy_stream,
            ev_copy_done,
            ev_comp_done,
            pool,
            use_graph,
            use_tc_prefill,
            draft_graph_k1: None,
            coexec_graphs,
        }
    }

    fn prepare_inputs(&mut self, tokens: &[i32], pos: usize) {
        let k = tokens.len();
        assert!(k >= 1 && k <= PREFILL_CHUNK);
        assert!(pos + k <= self.bufs.max_ctx, "Context limit {} exceeded (pos={}, k={})", self.bufs.max_ctx, pos, k);
        unsafe {
            *self.bufs.h_ctrl_m.as_mut_ptr() = pos as i32;
            for (i, &tok) in tokens.iter().enumerate() {
                *self.bufs.h_ctrl_m.as_mut_ptr().add(16 + i) = tok;
            }
        }
        if let Some(ref emb) = self.model.cpu_embed {
            let hidden = self.model.header.hidden_size as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(self.bufs.h_embed_m.as_mut_ptr(), k * hidden) };
            cpu_embed_lookup_q4(emb, tokens, dst);
        }
    }

    fn read_out_ids(&self, k: usize) -> Vec<i32> {
        let mut out = Vec::with_capacity(k);
        unsafe {
            for i in 0..k {
                out.push(*self.bufs.h_ctrl_m.as_ptr().add(CTRL_OUT_OFF + i));
            }
        }
        out
    }

    fn step_gpu_draft_k1(&mut self, token: i32, pos: usize) -> i32 {
        self.prepare_inputs(&[token], pos);
        fence(Ordering::SeqCst);
        if self.use_graph {
            if self.draft_graph_k1.is_none() {
                let g = CudaGraphExec::capture(&self.stream, |s| enqueue_gpu_draft(&self.model, &self.bufs, 1, s));
                self.draft_graph_k1 = Some(g);
            }
            self.draft_graph_k1.as_ref().unwrap().launch(&self.stream);
        } else {
            enqueue_gpu_draft(&self.model, &self.bufs, 1, &self.stream);
        }
        self.stream.sync();
        unsafe { *self.bufs.h_ctrl_m.as_ptr().add(CTRL_OUT_OFF) }
    }

    fn step_full_coexec(&mut self, tokens: &[i32], pos: usize) -> Vec<i32> {
        let k = tokens.len();
        self.prepare_inputs(tokens, pos);
        self.bufs.gpu_flag_h().store(0, Ordering::Relaxed);
        self.bufs.cpu_flag_h().store(0, Ordering::Relaxed);
        fence(Ordering::SeqCst);

        if self.use_graph {
            if self.coexec_graphs[k].is_none() {
                let g = CudaGraphExec::capture(&self.stream, |s| enqueue_gpu_coexec_full(&self.model, &self.bufs, k, s));
                self.coexec_graphs[k] = Some(g);
            }
            self.coexec_graphs[k].as_ref().unwrap().launch(&self.stream);
        } else {
            enqueue_gpu_coexec_full(&self.model, &self.bufs, k, &self.stream);
        }
        self.stream.flush();

        run_cpu_coexec_loop(&self.model, &mut self.bufs, &self.pool, k);
        self.stream.sync();
        self.read_out_ids(k)
    }

    fn warmup_p0(&mut self) {
        // Boost GPU from idle P8 clock to full P0 boost clock before timing!
        for _ in 0..3 {
            let _ = self.step_gpu_draft_k1(0, 0);
        }
    }

    fn run_profile(&mut self) {
        self.warmup_p0();
        let h = self.model.header;
        let hidden = h.hidden_size as usize;
        let inter = h.intermediate_size as usize;
        let n_layers = h.n_layers as usize;
        let gpu_bytes = (self.model.gpu_sec1_uploaded_bytes + self.model.gpu_extra_lsb_bytes) as f64;
        let active_cpu_layers = n_layers - self.model.n_gpu_full_layers;
        let cpu_bytes = ((self.model.cpu_sec2_lsb.len() + self.model.cpu_mlp_scales.len()) as f64)
            * (active_cpu_layers as f64 / n_layers as f64);

        println!("\n=== [PROFILE] Hardware Component Breakdown (GPU={:.2} GB, CPU_LSB={:.2} GB) ===",
            gpu_bytes / 1e9, cpu_bytes / 1e9);

        // 1. GPU Draft K=1..5 standalone (no CPU!)
        for &k in &[1usize, 4, 5] {
            let toks = vec![100i32; k];
            self.prepare_inputs(&toks, 16);
            fence(Ordering::SeqCst);
            let g = CudaGraphExec::capture(&self.stream, |s| enqueue_gpu_draft(&self.model, &self.bufs, k, s));
            g.launch(&self.stream);
            self.stream.sync();
            let iters = 5;
            let t0 = Instant::now();
            for _ in 0..iters {
                g.launch(&self.stream);
                self.stream.sync();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  GPU Draft-Only  K={}: {:7.2} ms ({:6.1} tok/s batch) | eff GDDR6 = {:6.1} GB/s",
                k, ms, (k as f64) / (ms * 1e-3), (gpu_bytes / 1e9) / (ms * 1e-3));
        }

        // 1B. GPU Draft K=1 sub-component breakdown (Attn Q4 vs MLP W2_MSB vs LM Head Q4)
        {
            let q_dim = (h.n_heads * h.head_dim) as usize;
            let kv_dim = (h.n_kv_heads * h.head_dim) as usize;
            let vocab = h.vocab_size as usize;
            let pkt_h = Q8PacketLayout::for_elems(hidden);
            let pkt_q = Q8PacketLayout::for_elems(q_dim);
            let pkt_i = Q8PacketLayout::for_elems(inter);
            let iters = 5;

            let g_attn = CudaGraphExec::capture(&self.stream, |s| unsafe {
                let xq = self.bufs.d_q8_attn_ptr() as *const i8;
                let sx = self.bufs.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32;
                let sm = self.bufs.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32;
                let xq_o = self.bufs.d_q8_attn_ptr() as *const i8;
                let sx_o = self.bufs.d_q8_attn_ptr().add(pkt_q.sx_off) as *const f32;
                let sm_o = self.bufs.d_q8_attn_ptr().add(pkt_q.sumx_off) as *const i32;
                for lw in &self.model.layers {
                    gpu_gemm_q4_q8(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xq, sx, sm, lw.attn_q.bias, ptr::null(), self.bufs.d_q_ptr() as *mut f32, q_dim as c_int, hidden as c_int, 1, s.raw());
                    gpu_gemm_q4_q8(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xq, sx, sm, lw.attn_k.bias, ptr::null(), self.bufs.d_k_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, 1, s.raw());
                    gpu_gemm_q4_q8(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xq, sx, sm, lw.attn_v.bias, ptr::null(), self.bufs.d_v_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, 1, s.raw());
                    gpu_gemm_q4_q8(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, xq_o, sx_o, sm_o, lw.attn_o.bias, self.bufs.d_x.as_ptr(), self.bufs.d_x.as_ptr() as *mut f32, hidden as c_int, q_dim as c_int, 1, s.raw());
                }
            });
            let g_mlp = CudaGraphExec::capture(&self.stream, |s| unsafe {
                let xq = self.bufs.d_q8_mlp.as_ptr() as *const i8;
                let sx = self.bufs.d_q8_mlp.as_ptr().add(pkt_h.sx_off) as *const f32;
                let sm = self.bufs.d_q8_mlp.as_ptr().add(pkt_h.sumx_off) as *const i32;
                let sx_i = self.bufs.d_q8_mlp.as_ptr().add(pkt_i.sx_off) as *const f32;
                let sm_i = self.bufs.d_q8_mlp.as_ptr().add(pkt_i.sumx_off) as *const i32;
                for lw in &self.model.layers {
                    gpu_gemm_w2_msb_q8(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xq, sx, sm, ptr::null(), self.bufs.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, 1, s.raw());
                    gpu_gemm_w2_msb_q8(lw.mlp_up.d_w_msb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xq, sx, sm, ptr::null(), self.bufs.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, 1, s.raw());
                    gpu_gemm_w2_msb_q8(lw.mlp_down.d_w_msb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xq, sx_i, sm_i, self.bufs.d_x.as_ptr(), self.bufs.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, 1, s.raw());
                }
            });
            let g_lm = CudaGraphExec::capture(&self.stream, |s| unsafe {
                gpu_gemm_q4_q8(self.model.lm_head.data, self.model.lm_head.scales, self.model.lm_head.zeros, self.bufs.d_q8_attn_ptr() as *const i8, self.bufs.d_q8_attn_ptr().add(pkt_h.sx_off) as *const f32, self.bufs.d_q8_attn_ptr().add(pkt_h.sumx_off) as *const i32, ptr::null(), ptr::null(), self.bufs.d_logits.as_ptr() as *mut f32, vocab as c_int, hidden as c_int, 1, s.raw());
            });
            for (name, g, gb) in [
                ("Attn Q4 (48L)  ", &g_attn, (n_layers * (q_dim * hidden + 2 * kv_dim * hidden + hidden * q_dim)) as f64 * 0.5625 / 1e9),
                ("MLP W2_MSB(48L)", &g_mlp,  (n_layers * 3 * inter * hidden) as f64 * 0.3125 / 1e9),
                ("LM Head Q4     ", &g_lm,   (vocab * hidden) as f64 * 0.5625 / 1e9),
            ] {
                g.launch(&self.stream); self.stream.sync();
                let t0 = Instant::now();
                for _ in 0..iters { g.launch(&self.stream); self.stream.sync(); }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                println!("    -> {} K=1: {:6.2} ms | {:.2} GB -> {:5.1} GB/s GDDR6", name, ms, gb, gb / (ms * 1e-3));
            }
        }

        // 2. CPU W_LSB standalone K=1, 4, 5 (all layers, zero GPU sync!)
        for &k in &[1usize, 4, 5] {
            let pkt_h = Q8PacketLayout::for_elems(k * hidden);
            let pkt_i = Q8PacketLayout::for_elems(k * inter);
            let iters = 3;
            let t0 = Instant::now();
            for _ in 0..iters {
                for lw in &self.model.layers {
                    if lw.is_full_gpu() { continue; }
                    unsafe {
                        let tasks_a = [
                            CpuLsbTask { w_lsb: lw.mlp_gate.h_w_lsb, scales: lw.mlp_gate.h_scales, y_out: self.bufs.h_dy_m.as_mut_ptr(), m: inter, n: hidden, k },
                            CpuLsbTask { w_lsb: lw.mlp_up.h_w_lsb, scales: lw.mlp_up.h_scales, y_out: self.bufs.h_dy_m.as_mut_ptr().add(k * inter), m: inter, n: hidden, k },
                        ];
                        self.pool.run_tasks(&tasks_a, self.bufs.h_q8_m.as_ptr() as *const i8, self.bufs.h_q8_m.as_ptr().add(pkt_h.sx_off) as *const f32, self.bufs.h_q8_m.as_ptr().add(pkt_h.sumx_off) as *const i32);
                        let tasks_b = [
                            CpuLsbTask { w_lsb: lw.mlp_down.h_w_lsb, scales: lw.mlp_down.h_scales, y_out: self.bufs.h_dy_m.as_mut_ptr(), m: hidden, n: inter, k },
                        ];
                        self.pool.run_tasks(&tasks_b, self.bufs.h_q8_m.as_ptr() as *const i8, self.bufs.h_q8_m.as_ptr().add(pkt_i.sx_off) as *const f32, self.bufs.h_q8_m.as_ptr().add(pkt_i.sumx_off) as *const i32);
                    }
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  CPU W_LSB Only  K={}: {:7.2} ms | eff DDR4 = {:5.1} GB/s ({}/{} split layers)",
                k, ms, (cpu_bytes / 1e9) / (ms * 1e-3), active_cpu_layers, n_layers);
        }

        // 3. Full Zero-PCIe Co-Exec K=1, 4, 5 (Strat-8 CUDA Graph + CPU lockstep!)
        for &k in &[1usize, 4, 5] {
            let toks = vec![100i32; k];
            let _ = self.step_full_coexec(&toks, 16); // capture & warmup
            let iters = 3;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = self.step_full_coexec(&toks, 16);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  CO-EXEC Exact   K={}: {:7.2} ms ({:6.2} step/s | {:5.1} batch tok/s)",
                k, ms, 1e3 / ms, (k as f64) / (ms * 1e-3));
        }

        // 4. Hybrid Dual-Stream Prefill (K<=128: Zero-cuBLAS Turbo V3 INT8 MMA; K>128: STG.128 Dequant + cuBLAS FP16 TC; FlashAttn-2 MMA!)
        println!("  --- Hybrid Tensor Core Prefill (<=128: Turbo V3 INT8 MMA | >128: STG.128+cuBLAS FP16 TC | FlashAttn-2 MMA) ---");
        for &p_len in &[52usize, 80, 128, 256, 512] {
            if p_len >= self.bufs.max_ctx { continue; }
            let toks = vec![100i32; p_len];
            let _ = self.prefill(&toks); // warmup
            let iters = 3;
            let mut sum_ms = 0.0;
            for _ in 0..iters {
                let (_, ms) = self.prefill(&toks);
                sum_ms += ms;
            }
            let ms = sum_ms / iters as f64;
            println!("  TC Prefill   L={:4}: {:7.2} ms ({:7.1} tok/s)", p_len, ms, (p_len as f64) / (ms * 1e-3));
        }

        // 4B. Exact L=512 TC Prefill sub-component breakdown
        {
            let k = 512usize.min(self.bufs.max_ctx - 1);
            let ps = PrefillScratch::new(&self.model, k);
            let q_dim = (h.n_heads * h.head_dim) as usize;
            let kv_dim = (h.n_kv_heads * h.head_dim) as usize;
            let n_heads = h.n_heads as usize;
            let n_kv_heads = h.n_kv_heads as usize;
            let head_dim = h.head_dim as usize;
            let s = &self.stream;
            let w_scr = ps.d_w_fp16.as_ref().unwrap().as_ptr() as *mut c_void;
            let w_cap = ps.d_w_fp16.as_ref().unwrap().len();

            // Attn Q4 cuBLAS-FP16 (48L, STG.128 vectorized dequant!)
            let t0 = Instant::now();
            unsafe {
                let xf = ps.d_x_fp16_ptr();
                for lw in &self.model.layers {
                    gpu_gemm_q4_fp16_cublas(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xf, lw.attn_q.bias, ptr::null(), ps.d_q_ptr() as *mut f32, w_scr, w_cap, q_dim as c_int, hidden as c_int, k as c_int, s.raw());
                    gpu_gemm_q4_fp16_cublas(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xf, lw.attn_k.bias, ptr::null(), ps.d_k_ptr() as *mut f32, w_scr, w_cap, kv_dim as c_int, hidden as c_int, k as c_int, s.raw());
                    gpu_gemm_q4_fp16_cublas(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xf, lw.attn_v.bias, ptr::null(), ps.d_v_ptr() as *mut f32, w_scr, w_cap, kv_dim as c_int, hidden as c_int, k as c_int, s.raw());
                    gpu_gemm_q4_fp16_cublas(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, xf, lw.attn_o.bias, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, w_scr, w_cap, hidden as c_int, q_dim as c_int, k as c_int, s.raw());
                }
            }
            s.sync();
            let ms_attn = t0.elapsed().as_secs_f64() * 1e3;

            // MLP W2_FULL cuBLAS-FP16 (48L, STG.128 vectorized dequant, zero PCIe wait!)
            let t0 = Instant::now();
            unsafe {
                let xf = ps.d_x_fp16_ptr();
                for lw in &self.model.layers {
                    let lsb_g = if lw.is_full_gpu() { lw.mlp_gate.d_w_lsb } else { ps.d_lsb_stage[0].as_ptr() };
                    let lsb_u = if lw.is_full_gpu() { lw.mlp_up.d_w_lsb } else { ps.d_lsb_stage[0].as_ptr() };
                    let lsb_d = if lw.is_full_gpu() { lw.mlp_down.d_w_lsb } else { ps.d_lsb_stage[0].as_ptr() };
                    gpu_gemm_w2_full_fp16_cublas(lw.mlp_gate.d_w_msb, lsb_g, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xf, ptr::null(), ps.d_gate.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, k as c_int, s.raw());
                    gpu_gemm_w2_full_fp16_cublas(lw.mlp_up.d_w_msb, lsb_u, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xf, ptr::null(), ps.d_up.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, k as c_int, s.raw());
                    gpu_gemm_w2_full_fp16_cublas(lw.mlp_down.d_w_msb, lsb_d, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xf, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, w_scr, w_cap, hidden as c_int, inter as c_int, k as c_int, s.raw());
                }
            }
            s.sync();
            let ms_mlp = t0.elapsed().as_secs_f64() * 1e3;

            // GQA FlashAttention-2 MMA (48L, pos=0, K=512)
            unsafe { *self.bufs.h_ctrl_m.as_mut_ptr() = 0; }
            fence(Ordering::SeqCst);
            let t0 = Instant::now();
            unsafe {
                for l in 0..n_layers {
                    gpu_gqa_attention(ps.d_q_ptr(), self.bufs.kv_k[l].as_ptr() as *const c_void, self.bufs.kv_v[l].as_ptr() as *const c_void, ps.d_attn_out_ptr() as *mut f32, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, self.bufs.ctrl_pos_dev(), k as c_int, self.stream.raw());
                }
            }
            self.stream.sync();
            let ms_gqa = t0.elapsed().as_secs_f64() * 1e3;

            // PCIe H2D W_LSB only (all split layers)
            let t0 = Instant::now();
            let mut total_pcie = 0usize;
            unsafe {
                for lw in &self.model.layers {
                    if !lw.is_full_gpu() {
                        gpu_memcpy_h2d_async(ps.d_lsb_stage[0].as_ptr() as *mut c_void, lw.mlp_gate.h_w_lsb as *const c_void, lw.mlp_gate.lsb_nbytes, self.copy_stream.raw());
                        gpu_memcpy_h2d_async(ps.d_lsb_stage[1].as_ptr() as *mut c_void, lw.mlp_up.h_w_lsb as *const c_void, lw.mlp_up.lsb_nbytes, self.copy_stream.raw());
                        gpu_memcpy_h2d_async(ps.d_lsb_stage[0].as_ptr() as *mut c_void, lw.mlp_down.h_w_lsb as *const c_void, lw.mlp_down.lsb_nbytes, self.copy_stream.raw());
                        total_pcie += lw.mlp_gate.lsb_nbytes + lw.mlp_up.lsb_nbytes + lw.mlp_down.lsb_nbytes;
                    }
                }
            }
            self.copy_stream.sync();
            let ms_pcie = t0.elapsed().as_secs_f64() * 1e3;

            let attn_tmac = (n_layers * (q_dim * hidden + 2 * kv_dim * hidden + hidden * q_dim) * k) as f64 / 1e12;
            let mlp_tmac = (n_layers * 3 * inter * hidden * k) as f64 / 1e12;
            println!("    -> L={:3} Attn Q4 cuBLAS (48L)  : {:6.2} ms ({:.2} TMAC/s = {:.1} TFLOP/s)", k, ms_attn, attn_tmac / (ms_attn * 1e-3), 2.0 * attn_tmac / (ms_attn * 1e-3));
            println!("    -> L={:3} MLP W2_FULL cuBLAS    : {:6.2} ms ({:.2} TMAC/s = {:.1} TFLOP/s)", k, ms_mlp, mlp_tmac / (ms_mlp * 1e-3), 2.0 * mlp_tmac / (ms_mlp * 1e-3));
            println!("    -> L={:3} GQA FlashAttn-2 MMA   : {:6.2} ms", k, ms_gqa);
            println!("    -> L={:3} PCIe W_LSB H2D        : {:6.2} ms ({:.2} GB -> {:.1} GB/s)", k, ms_pcie, total_pcie as f64 / 1e9, (total_pcie as f64 / 1e9) / (ms_pcie * 1e-3));
        }
    }

    /// Dual-Stream Async PCIe 2-bit W_LSB DMA + Hybrid Tensor Core Prefill!
    /// - K <= 128: Zero-cuBLAS Turbo V3 INT8 mma.m8n8k16 (0 MiB cuBLAS VRAM, 0 FP16 weight write!)
    /// - K >  128: STG.128 Vectorized Dequant->FP16 + cuBLAS FP16->FP32 Tensor Cores!
    /// - Both use native Turing mma.m16n8k8 FlashAttention-2!
    fn step_prefill_tc(&mut self, ps: &PrefillScratch, tokens: &[i32], pos: usize, need_logits: bool) -> i32 {
        let k = tokens.len();
        assert!(k >= 1 && k <= ps.cap);
        self.prepare_inputs(tokens, pos);
        fence(Ordering::SeqCst);

        let h = self.model.header;
        let hidden = h.hidden_size as usize;
        let inter = h.intermediate_size as usize;
        let n_heads = h.n_heads as usize;
        let n_kv_heads = h.n_kv_heads as usize;
        let head_dim = h.head_dim as usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab = h.vocab_size as usize;
        let ki = k as c_int;
        let use_cublas = k > CUBLAS_THRESHOLD && ps.d_w_fp16.is_some();

        let pkt_h = Q8PacketLayout::for_elems(k * hidden);
        let pkt_q = Q8PacketLayout::for_elems(k * q_dim);
        let pkt_i = Q8PacketLayout::for_elems(k * inter);
        let pkt_h1 = Q8PacketLayout::for_elems(hidden);

        // Build ordered queue of split-layer (h_w_lsb, nbytes) transfers so copy_stream stays 1 projection ahead!
        let mut xfer_q: Vec<(*const u8, usize)> = Vec::with_capacity(self.model.layers.len() * 3);
        for lw in &self.model.layers {
            if !lw.is_full_gpu() {
                xfer_q.push((lw.mlp_gate.h_w_lsb, lw.mlp_gate.lsb_nbytes));
                xfer_q.push((lw.mlp_up.h_w_lsb, lw.mlp_up.lsb_nbytes));
                xfer_q.push((lw.mlp_down.h_w_lsb, lw.mlp_down.lsb_nbytes));
            }
        }
        let mut xfer_next = 0usize;
        let mut slot_used = [false; 2];

        let b = &self.bufs;
        let s = &self.stream;
        let cs = &self.copy_stream;

        macro_rules! prefetch_slot {
            ($sl:expr) => {
                if xfer_next < xfer_q.len() {
                    let (src_ptr, nbytes) = xfer_q[xfer_next];
                    xfer_next += 1;
                    if slot_used[$sl] {
                        cs.wait_event(&self.ev_comp_done[$sl]);
                    }
                    assert_eq!(
                        gpu_memcpy_h2d_async(
                            ps.d_lsb_stage[$sl].as_ptr() as *mut c_void,
                            src_ptr as *const c_void,
                            nbytes,
                            cs.raw(),
                        ),
                        0
                    );
                    self.ev_copy_done[$sl].record(cs);
                    slot_used[$sl] = true;
                }
            };
        }

        let mut cur_slot = 0usize;

        unsafe {
            // Kick off FIRST split projection DMA immediately (overlaps with embed + all front full-GPU layers + Attention!)
            prefetch_slot!(0);
            if let Some(emb) = self.model.gpu_embed {
                assert_eq!(gpu_embed_lookup_q4(emb.data, emb.scales, emb.zeros, b.ctrl_in_toks_dev(), ps.d_x.as_ptr() as *mut f32, hidden as c_int, ki, s.raw()), 0);
            } else {
                assert_eq!(gpu_memcpy_h2d_async(ps.d_x.as_ptr() as *mut c_void, b.h_embed_m.as_ptr() as *const c_void, k * hidden * 4, s.raw()), 0);
            }

            if use_cublas {
                let w_scr = ps.d_w_fp16.as_ref().unwrap().as_ptr() as *mut c_void;
                let w_cap = ps.d_w_fp16.as_ref().unwrap().len();
                let xf = ps.d_x_fp16_ptr();

                for (l, lw) in self.model.layers.iter().enumerate() {
                    // 1. Attention (STG.128 Q4->FP16 + cuBLAS FP16->FP32 TC + FlashAttention-2 MMA!)
                    assert_eq!(gpu_rmsnorm(ps.d_x.as_ptr(), lw.d_input_ln, ps.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
                    assert_eq!(gpu_f32_to_fp16(ps.d_norm.as_ptr(), ps.d_x_fp16_ptr() as *mut c_void, (k * hidden) as c_int, s.raw()), 0);

                    assert_eq!(gpu_gemm_q4_fp16_cublas(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xf, lw.attn_q.bias, ptr::null(), ps.d_q_ptr() as *mut f32, w_scr, w_cap, q_dim as c_int, hidden as c_int, ki, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_fp16_cublas(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xf, lw.attn_k.bias, ptr::null(), ps.d_k_ptr() as *mut f32, w_scr, w_cap, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_fp16_cublas(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xf, lw.attn_v.bias, ptr::null(), ps.d_v_ptr() as *mut f32, w_scr, w_cap, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);

                    assert_eq!(gpu_rope_and_kv_write(ps.d_q_ptr() as *mut f32, ps.d_k_ptr(), ps.d_v_ptr(), b.kv_k[l].as_ptr() as *mut c_void, b.kv_v[l].as_ptr() as *mut c_void, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, h.rope_theta, s.raw()), 0);
                    assert_eq!(gpu_gqa_attention(ps.d_q_ptr(), b.kv_k[l].as_ptr() as *const c_void, b.kv_v[l].as_ptr() as *const c_void, ps.d_attn_out_ptr() as *mut f32, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, s.raw()), 0);

                    assert_eq!(gpu_f32_to_fp16(ps.d_attn_out_ptr(), ps.d_x_fp16_ptr() as *mut c_void, (k * q_dim) as c_int, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_fp16_cublas(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, xf, lw.attn_o.bias, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, w_scr, w_cap, hidden as c_int, q_dim as c_int, ki, s.raw()), 0);

                    // 2. Post-Attn RMSNorm + FWHT-64->FP16 + MLP (STG.128 W2_FULL->FP16 + cuBLAS!)
                    assert_eq!(gpu_rmsnorm(ps.d_x.as_ptr(), lw.d_post_ln, ps.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
                    assert_eq!(gpu_fwht64_to_fp16(ps.d_norm.as_ptr(), ps.d_x_fp16_ptr() as *mut c_void, hidden as c_int, ki, s.raw()), 0);

                    if lw.is_full_gpu() {
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_w_lsb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xf, ptr::null(), ps.d_gate.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_up.d_w_msb, lw.mlp_up.d_w_lsb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xf, ptr::null(), ps.d_up.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_swiglu_fwht64_to_fp16(ps.d_gate.as_ptr(), ps.d_up.as_ptr(), ps.d_x_fp16_ptr() as *mut c_void, inter as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_down.d_w_msb, lw.mlp_down.d_w_lsb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xf, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, w_scr, w_cap, hidden as c_int, inter as c_int, ki, s.raw()), 0);
                    } else {
                        let sl_g = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_g]);
                        prefetch_slot!(sl_g ^ 1);
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_gate.d_w_msb, ps.d_lsb_stage[sl_g].as_ptr(), lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xf, ptr::null(), ps.d_gate.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_g].record(s);
                        cur_slot ^= 1;

                        let sl_u = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_u]);
                        prefetch_slot!(sl_u ^ 1);
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_up.d_w_msb, ps.d_lsb_stage[sl_u].as_ptr(), lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xf, ptr::null(), ps.d_up.as_ptr() as *mut f32, w_scr, w_cap, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_u].record(s);
                        cur_slot ^= 1;

                        assert_eq!(gpu_swiglu_fwht64_to_fp16(ps.d_gate.as_ptr(), ps.d_up.as_ptr(), ps.d_x_fp16_ptr() as *mut c_void, inter as c_int, ki, s.raw()), 0);

                        let sl_d = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_d]);
                        prefetch_slot!(sl_d ^ 1);
                        assert_eq!(gpu_gemm_w2_full_fp16_cublas(lw.mlp_down.d_w_msb, ps.d_lsb_stage[sl_d].as_ptr(), lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xf, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, w_scr, w_cap, hidden as c_int, inter as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_d].record(s);
                        cur_slot ^= 1;
                    }
                }
            } else {
                // Zero-cuBLAS Turbo V3 INT8 mma.m8n8k16 path (K <= 128: ZERO FP16 weight write, ZERO cuBLAS VRAM!)
                for (l, lw) in self.model.layers.iter().enumerate() {
                    assert_eq!(gpu_rmsnorm(ps.d_x.as_ptr(), lw.d_input_ln, ps.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
                    assert_eq!(gpu_quantize_x_q8(ps.d_norm.as_ptr(), ps.d_q8_ptr() as *mut i8, ps.d_q8_ptr().add(pkt_h.sx_off) as *mut f32, ps.d_q8_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);

                    let xq = ps.d_q8_ptr() as *const i8;
                    let sx = ps.d_q8_ptr().add(pkt_h.sx_off) as *const f32;
                    let sm = ps.d_q8_ptr().add(pkt_h.sumx_off) as *const i32;

                    assert_eq!(gpu_gemm_q4_q8_tc(lw.attn_q.data, lw.attn_q.scales, lw.attn_q.zeros, xq, sx, sm, lw.attn_q.bias, ptr::null(), ps.d_q_ptr() as *mut f32, q_dim as c_int, hidden as c_int, ki, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_q8_tc(lw.attn_k.data, lw.attn_k.scales, lw.attn_k.zeros, xq, sx, sm, lw.attn_k.bias, ptr::null(), ps.d_k_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_q8_tc(lw.attn_v.data, lw.attn_v.scales, lw.attn_v.zeros, xq, sx, sm, lw.attn_v.bias, ptr::null(), ps.d_v_ptr() as *mut f32, kv_dim as c_int, hidden as c_int, ki, s.raw()), 0);

                    assert_eq!(gpu_rope_and_kv_write(ps.d_q_ptr() as *mut f32, ps.d_k_ptr(), ps.d_v_ptr(), b.kv_k[l].as_ptr() as *mut c_void, b.kv_v[l].as_ptr() as *mut c_void, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, h.rope_theta, s.raw()), 0);
                    assert_eq!(gpu_gqa_attention(ps.d_q_ptr(), b.kv_k[l].as_ptr() as *const c_void, b.kv_v[l].as_ptr() as *const c_void, ps.d_attn_out_ptr() as *mut f32, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, b.ctrl_pos_dev(), ki, s.raw()), 0);

                    assert_eq!(gpu_quantize_x_q8(ps.d_attn_out_ptr(), ps.d_q8_ptr() as *mut i8, ps.d_q8_ptr().add(pkt_q.sx_off) as *mut f32, ps.d_q8_ptr().add(pkt_q.sumx_off) as *mut i32, q_dim as c_int, ki, s.raw()), 0);
                    assert_eq!(gpu_gemm_q4_q8_tc(lw.attn_o.data, lw.attn_o.scales, lw.attn_o.zeros, xq, ps.d_q8_ptr().add(pkt_q.sx_off) as *const f32, ps.d_q8_ptr().add(pkt_q.sumx_off) as *const i32, lw.attn_o.bias, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, hidden as c_int, q_dim as c_int, ki, s.raw()), 0);

                    assert_eq!(gpu_rmsnorm(ps.d_x.as_ptr(), lw.d_post_ln, ps.d_norm.as_ptr() as *mut f32, hidden as c_int, ki, h.rms_norm_eps, s.raw()), 0);
                    assert_eq!(gpu_fwht64_quantize_q8(ps.d_norm.as_ptr(), ps.d_q8_ptr() as *mut i8, ps.d_q8_ptr().add(pkt_h.sx_off) as *mut f32, ps.d_q8_ptr().add(pkt_h.sumx_off) as *mut i32, hidden as c_int, ki, s.raw()), 0);

                    if lw.is_full_gpu() {
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_gate.d_w_msb, lw.mlp_gate.d_w_lsb, lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xq, sx, sm, ptr::null(), ps.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_up.d_w_msb, lw.mlp_up.d_w_lsb, lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xq, sx, sm, ptr::null(), ps.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_swiglu(ps.d_gate.as_ptr(), ps.d_up.as_ptr(), ps.d_act_ptr() as *mut f32, (k * inter) as c_int, s.raw()), 0);
                        assert_eq!(gpu_fwht64_quantize_q8(ps.d_act_ptr(), ps.d_q8_ptr() as *mut i8, ps.d_q8_ptr().add(pkt_i.sx_off) as *mut f32, ps.d_q8_ptr().add(pkt_i.sumx_off) as *mut i32, inter as c_int, ki, s.raw()), 0);
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_down.d_w_msb, lw.mlp_down.d_w_lsb, lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xq, ps.d_q8_ptr().add(pkt_i.sx_off) as *const f32, ps.d_q8_ptr().add(pkt_i.sumx_off) as *const i32, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
                    } else {
                        let sl_g = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_g]);
                        prefetch_slot!(sl_g ^ 1);
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_gate.d_w_msb, ps.d_lsb_stage[sl_g].as_ptr(), lw.mlp_gate.d_scales, lw.mlp_gate.d_zeros, xq, sx, sm, ptr::null(), ps.d_gate.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_g].record(s);
                        cur_slot ^= 1;

                        let sl_u = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_u]);
                        prefetch_slot!(sl_u ^ 1);
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_up.d_w_msb, ps.d_lsb_stage[sl_u].as_ptr(), lw.mlp_up.d_scales, lw.mlp_up.d_zeros, xq, sx, sm, ptr::null(), ps.d_up.as_ptr() as *mut f32, inter as c_int, hidden as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_u].record(s);
                        cur_slot ^= 1;

                        assert_eq!(gpu_swiglu(ps.d_gate.as_ptr(), ps.d_up.as_ptr(), ps.d_act_ptr() as *mut f32, (k * inter) as c_int, s.raw()), 0);
                        assert_eq!(gpu_fwht64_quantize_q8(ps.d_act_ptr(), ps.d_q8_ptr() as *mut i8, ps.d_q8_ptr().add(pkt_i.sx_off) as *mut f32, ps.d_q8_ptr().add(pkt_i.sumx_off) as *mut i32, inter as c_int, ki, s.raw()), 0);

                        let sl_d = cur_slot;
                        s.wait_event(&self.ev_copy_done[sl_d]);
                        prefetch_slot!(sl_d ^ 1);
                        assert_eq!(gpu_gemm_w2_full_q8_tc(lw.mlp_down.d_w_msb, ps.d_lsb_stage[sl_d].as_ptr(), lw.mlp_down.d_scales, lw.mlp_down.d_zeros, xq, ps.d_q8_ptr().add(pkt_i.sx_off) as *const f32, ps.d_q8_ptr().add(pkt_i.sumx_off) as *const i32, ps.d_x.as_ptr(), ps.d_x.as_ptr() as *mut f32, hidden as c_int, inter as c_int, ki, s.raw()), 0);
                        self.ev_comp_done[sl_d].record(s);
                        cur_slot ^= 1;
                    }
                }
            }

            if need_logits {
                // Only compute Final RMSNorm + LM Head + Argmax on the SINGLE LAST token (k - 1)!
                let last_x = ps.d_x.as_ptr().add((k - 1) * hidden);
                assert_eq!(gpu_rmsnorm(last_x, self.model.d_final_norm, b.d_norm.as_ptr() as *mut f32, hidden as c_int, 1, h.rms_norm_eps, s.raw()), 0);
                assert_eq!(gpu_quantize_x_q8(b.d_norm.as_ptr(), b.d_q8_attn_ptr() as *mut i8, b.d_q8_attn_ptr().add(pkt_h1.sx_off) as *mut f32, b.d_q8_attn_ptr().add(pkt_h1.sumx_off) as *mut i32, hidden as c_int, 1, s.raw()), 0);
                assert_eq!(gpu_gemm_q4_q8(self.model.lm_head.data, self.model.lm_head.scales, self.model.lm_head.zeros, b.d_q8_attn_ptr() as *const i8, b.d_q8_attn_ptr().add(pkt_h1.sx_off) as *const f32, b.d_q8_attn_ptr().add(pkt_h1.sumx_off) as *const i32, ptr::null(), ptr::null(), b.d_logits.as_ptr() as *mut f32, vocab as c_int, hidden as c_int, 1, s.raw()), 0);
                assert_eq!(gpu_argmax_f32(b.d_logits.as_ptr(), b.ctrl_out_ids_dev(), vocab as c_int, 1, s.raw()), 0);
            }
        }

        s.sync();
        if need_logits {
            unsafe { *b.h_ctrl_m.as_ptr().add(CTRL_OUT_OFF) }
        } else {
            0
        }
    }

    fn prefill_coexec(&mut self, prompt_ids: &[i32]) -> (i32, f64) {
        let t0 = Instant::now();
        let mut pos = 0usize;
        let mut last_pred = 0i32;
        while pos < prompt_ids.len() {
            let chunk = (prompt_ids.len() - pos).min(MAX_BATCH);
            let preds = self.step_full_coexec(&prompt_ids[pos..pos + chunk], pos);
            last_pred = preds[chunk - 1];
            pos += chunk;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        (last_pred, ms)
    }

    fn prefill(&mut self, prompt_ids: &[i32]) -> (i32, f64) {
        if !self.use_tc_prefill || prompt_ids.len() <= MAX_BATCH {
            return self.prefill_coexec(prompt_ids);
        }
        let cap = prompt_ids.len().min(PREFILL_CHUNK);
        let ps = PrefillScratch::new(&self.model, cap);
        let t0 = Instant::now();
        let mut pos = 0usize;
        let mut last_pred = 0i32;
        while pos < prompt_ids.len() {
            let chunk = (prompt_ids.len() - pos).min(cap);
            let is_last = pos + chunk == prompt_ids.len();
            last_pred = self.step_prefill_tc(&ps, &prompt_ids[pos..pos + chunk], pos, is_last);
            pos += chunk;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        drop(ps);
        (last_pred, ms)
    }

    fn generate_k1(&mut self, prompt_ids: &[i32], max_tokens: usize, eos_id: i32, tok: Option<&BpeTokenizer>, stream_print: bool) -> GenStats {
        let (first_tok, prefill_ms) = self.prefill(prompt_ids);
        if prompt_ids.len() > CUBLAS_THRESHOLD { unsafe { gpu_cublas_destroy(); } }
        let mut pos = prompt_ids.len();
        let mut generated = Vec::with_capacity(max_tokens);
        let mut byte_buf = Vec::new();
        let mut printed_len = 0usize;

        let t_gen = Instant::now();
        let mut cur_tok = first_tok;
        if cur_tok != eos_id && max_tokens > 0 {
            generated.push(cur_tok);
            if stream_print {
                if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
            }
            while generated.len() < max_tokens {
                let next = self.step_full_coexec(&[cur_tok], pos)[0];
                pos += 1;
                if next == eos_id { break; }
                generated.push(next);
                cur_tok = next;
                if stream_print {
                    if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
                }
            }
        }
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        if stream_print { println!(); }
        GenStats {
            mode: "k1".to_string(),
            prompt_tokens: prompt_ids.len(),
            prefill_ms,
            gen_tokens: generated.len(),
            gen_ms,
            draft_ms: 0.0,
            verify_ms: gen_ms,
            verify_steps: generated.len().saturating_sub(1),
            draft_proposed: 0,
            draft_accepted: 0,
            tokens: generated,
        }
    }

    fn generate_draft_only(&mut self, prompt_ids: &[i32], max_tokens: usize, eos_id: i32, tok: Option<&BpeTokenizer>, stream_print: bool) -> GenStats {
        let (first_tok, prefill_ms) = self.prefill(prompt_ids);
        if prompt_ids.len() > CUBLAS_THRESHOLD { unsafe { gpu_cublas_destroy(); } }
        let mut pos = prompt_ids.len();
        let mut generated = Vec::with_capacity(max_tokens);
        let mut byte_buf = Vec::new();
        let mut printed_len = 0usize;

        let t_gen = Instant::now();
        let mut cur_tok = first_tok;
        if cur_tok != eos_id && max_tokens > 0 {
            generated.push(cur_tok);
            if stream_print {
                if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
            }
            while generated.len() < max_tokens {
                let next = self.step_gpu_draft_k1(cur_tok, pos);
                pos += 1;
                if next == eos_id { break; }
                generated.push(next);
                cur_tok = next;
                if stream_print {
                    if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
                }
            }
        }
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        if stream_print { println!(); }
        GenStats {
            mode: "draft-only".to_string(),
            prompt_tokens: prompt_ids.len(),
            prefill_ms,
            gen_tokens: generated.len(),
            gen_ms,
            draft_ms: gen_ms,
            verify_ms: 0.0,
            verify_steps: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            tokens: generated,
        }
    }

    fn generate_spec(&mut self, prompt_ids: &[i32], max_tokens: usize, draft_k: usize, eos_id: i32, tok: Option<&BpeTokenizer>, stream_print: bool) -> GenStats {
        assert!(draft_k >= 1 && draft_k < MAX_BATCH, "draft_k must be 1..={}", MAX_BATCH - 1);
        let (first_tok, prefill_ms) = self.prefill(prompt_ids);
        if prompt_ids.len() > CUBLAS_THRESHOLD { unsafe { gpu_cublas_destroy(); } }
        let mut pos = prompt_ids.len();
        let mut generated = Vec::with_capacity(max_tokens);
        let mut byte_buf = Vec::new();
        let mut printed_len = 0usize;

        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut verify_steps = 0usize;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;

        let t_gen = Instant::now();
        let mut cur_tok = first_tok;
        if cur_tok != eos_id && max_tokens > 0 {
            generated.push(cur_tok);
            if stream_print {
                if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
            }

            let mut draft_buf = [0i32; MAX_BATCH];
            while generated.len() < max_tokens {
                let rem = max_tokens - generated.len();
                let dk = draft_k.min(rem.saturating_sub(1));
                if dk == 0 {
                    let tv = Instant::now();
                    let next = self.step_full_coexec(&[cur_tok], pos)[0];
                    verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                    verify_steps += 1;
                    if next == eos_id { break; }
                    generated.push(next);
                    cur_tok = next;
                    if stream_print {
                        if let Some(tk) = tok { print_stream_tok(tk, cur_tok, &mut byte_buf, &mut printed_len); }
                    }
                    break;
                }

                // Step A: GPU-only 2-bit MSB Draft (0 DDR4 reads!)
                let td = Instant::now();
                draft_buf[0] = cur_tok;
                for d in 0..dk {
                    draft_buf[d + 1] = self.step_gpu_draft_k1(draft_buf[d], pos + d);
                }
                draft_ms += td.elapsed().as_secs_f64() * 1e3;

                // Step B: Parallel Zero-PCIe Co-Exec Verify on K_v = dk + 1 tokens!
                let tv = Instant::now();
                let target_ids = self.step_full_coexec(&draft_buf[0..dk + 1], pos);
                verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                verify_steps += 1;

                // Step C: Exact Greedy Acceptance & Commit
                let mut n_acc = 0usize;
                let mut hit_eos = false;
                let mut mismatched = false;
                for d in 0..dk {
                    let exact_tok = target_ids[d];
                    if exact_tok == draft_buf[d + 1] {
                        n_acc += 1;
                        if exact_tok == eos_id { hit_eos = true; break; }
                        generated.push(exact_tok);
                        if stream_print {
                            if let Some(tk) = tok { print_stream_tok(tk, exact_tok, &mut byte_buf, &mut printed_len); }
                        }
                        if generated.len() >= max_tokens { break; }
                    } else {
                        mismatched = true;
                        if exact_tok == eos_id { hit_eos = true; break; }
                        generated.push(exact_tok);
                        cur_tok = exact_tok;
                        pos += n_acc + 1;
                        if stream_print {
                            if let Some(tk) = tok { print_stream_tok(tk, exact_tok, &mut byte_buf, &mut printed_len); }
                        }
                        break;
                    }
                }
                draft_accepted += n_acc;
                draft_proposed += (n_acc + 1).min(dk);

                if hit_eos || generated.len() >= max_tokens {
                    break;
                }
                if !mismatched {
                    // All dk draft tokens matched -> emit bonus (dk+1)-th exact token!
                    let bonus = target_ids[dk];
                    if bonus == eos_id { break; }
                    generated.push(bonus);
                    cur_tok = bonus;
                    pos += dk + 1;
                    if stream_print {
                        if let Some(tk) = tok { print_stream_tok(tk, bonus, &mut byte_buf, &mut printed_len); }
                    }
                }
            }
        }
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        if stream_print { println!(); }
        GenStats {
            mode: format!("spec(K={})", draft_k),
            prompt_tokens: prompt_ids.len(),
            prefill_ms,
            gen_tokens: generated.len(),
            gen_ms,
            draft_ms,
            verify_ms,
            verify_steps,
            draft_proposed,
            draft_accepted,
            tokens: generated,
        }
    }
}

fn print_stream_tok(tok: &BpeTokenizer, id: i32, byte_buf: &mut Vec<u8>, printed_len: &mut usize) {
    byte_buf.extend_from_slice(&tok.decode_bytes(&[id]));
    if let Ok(s) = std::str::from_utf8(&byte_buf[*printed_len..]) {
        print!("{}", s);
        let _ = io::stdout().flush();
        *printed_len = byte_buf.len();
    }
}

struct GenStats {
    mode: String,
    prompt_tokens: usize,
    prefill_ms: f64,
    gen_tokens: usize,
    gen_ms: f64,
    draft_ms: f64,
    verify_ms: f64,
    verify_steps: usize,
    draft_proposed: usize,
    draft_accepted: usize,
    tokens: Vec<i32>,
}

impl GenStats {
    fn print_summary(&self) {
        let pp_tps = (self.prompt_tokens as f64) / (self.prefill_ms * 1e-3).max(1e-9);
        let gen_cnt = self.gen_tokens.saturating_sub(1).max(1);
        let gen_tps = (gen_cnt as f64) / (self.gen_ms * 1e-3).max(1e-9);
        println!("--- STATS [{}] ---", self.mode);
        println!("  Prefill : {:4} toks in {:7.2} ms ({:6.1} tok/s)", self.prompt_tokens, self.prefill_ms, pp_tps);
        println!("  Decode  : {:4} toks in {:7.2} ms ({:6.2} tok/s)", gen_cnt, self.gen_ms, gen_tps);
        if self.verify_steps > 0 && self.draft_proposed > 0 {
            let alpha = 100.0 * (self.draft_accepted as f64) / (self.draft_proposed as f64);
            let mean_tau = (gen_cnt as f64) / (self.verify_steps as f64);
            println!(
                "  Spec    : steps={} | accept={}/{} ({:.1}%) | mean_tok/step={:.2} | draft={:.1}ms ({:.2}ms/step) | verify={:.1}ms ({:.2}ms/step)",
                self.verify_steps, self.draft_accepted, self.draft_proposed, alpha, mean_tau,
                self.draft_ms, self.draft_ms / self.verify_steps as f64,
                self.verify_ms, self.verify_ms / self.verify_steps as f64
            );
        }
    }
}

fn print_help() {
    println!(
r#"Zero-PCIe BitSplit-Spec Live LLM Engine (Rust + CUDA + Intel AVX-VNNI)

USAGE:
  bitsplit_llm.exe --model <model.bsplit> [OPTIONS]

OPTIONS:
  --model <PATH>          Path to .bsplit v1 model file (required)
  --tokenizer <PATH>      Path to HuggingFace tokenizer.json (defaults to path in header)
  --prompt <TEXT>         User prompt text (wrapped in Qwen2.5 ChatML unless --raw is set)
  --prompt-ids <CSV>      Comma-separated raw token IDs (bypasses tokenizer)
  --raw                   Do not wrap --prompt in ChatML template
  --mode <MODE>           Generation mode: spec (default) | k1 | draft-only
  --draft-k <N>           Speculative draft length K in 1..7 (default: 3)
  --max-tokens <N>        Maximum tokens to generate (default: 128)
  --ctx <N>               KV-cache context window size (default: 4096)
  --threads <N>           CPU AVX-VNNI worker threads (default: 4, match physical P-cores)
  --cpu-embed             Keep Q4 token embedding table in host RAM (saves ~417 MiB VRAM on 14B)
  --gpu-lsb-layers <N>    Adaptive Sandwich: promote N outer layers' 2-bit W_LSB to VRAM (default: 0)
  --no-graph              Disable CUDA Graph capture for decode
  --no-tc-prefill         Force legacy Co-Exec prefill instead of Hybrid Tensor Core prefill
  --verify-exact          Run exact lossless check: K=1 Exact vs Spec(K) (asserts 100% identical tokens)
  --profile               Run hardware component micro-profiler (Draft, CPU LSB, Co-Exec, Prefill)
  --no-stream             Buffer output instead of streaming tokens
  -h, --help              Print this help message
"#
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut tok_path_override: Option<PathBuf> = None;
    let mut prompt = String::from("Explain in 4 sentences why local LLMs are bottlenecked by memory bandwidth.");
    let mut prompt_ids_str: Option<String> = None;
    let mut raw_prompt = false;
    let mut mode = String::from("spec");
    let mut draft_k = 3usize;
    let mut max_tokens = 128usize;
    let mut max_ctx = 4096usize;
    let mut n_threads = 4usize;
    let mut cpu_embed = false;
    let mut gpu_lsb_layers = 0usize;
    let mut use_graph = true;
    let mut use_tc_prefill = true;
    let mut verify_exact = false;
    let mut no_stream = false;
    let mut do_profile = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { print_help(); return; }
            "--model" => { i += 1; model_path = Some(PathBuf::from(&args[i])); }
            "--tokenizer" => { i += 1; tok_path_override = Some(PathBuf::from(&args[i])); }
            "--prompt" => { i += 1; prompt = args[i].clone(); }
            "--prompt-ids" => { i += 1; prompt_ids_str = Some(args[i].clone()); }
            "--raw" => { raw_prompt = true; }
            "--mode" => { i += 1; mode = args[i].clone(); }
            "--draft-k" => { i += 1; draft_k = args[i].parse().unwrap(); }
            "--max-tokens" => { i += 1; max_tokens = args[i].parse().unwrap(); }
            "--ctx" => { i += 1; max_ctx = args[i].parse().unwrap(); }
            "--threads" => { i += 1; n_threads = args[i].parse().unwrap(); }
            "--cpu-embed" => { cpu_embed = true; }
            "--gpu-lsb-layers" => { i += 1; gpu_lsb_layers = args[i].parse().unwrap(); }
            "--no-graph" => { use_graph = false; }
            "--no-tc-prefill" => { use_tc_prefill = false; }
            "--verify-exact" => { verify_exact = true; }
            "--no-stream" => { no_stream = true; }
            "--profile" => { do_profile = true; }
            other => { eprintln!("Unknown arg: {}\nRun with --help for usage.", other); std::process::exit(1); }
        }
        i += 1;
    }

    let model_path = match model_path {
        Some(p) => p,
        None => {
            eprintln!("Error: --model <path.bsplit> is required.\n");
            print_help();
            std::process::exit(1);
        }
    };

    // Init CUDA info
    let mut name_buf = [0i8; 256];
    let (mut cc_maj, mut cc_min, mut sm_cnt) = (0, 0, 0);
    let (mut tot_vram, mut free_vram) = (0u64, 0u64);
    assert_eq!(unsafe { gpu_init_info(name_buf.as_mut_ptr() as *mut c_char, 256, &mut cc_maj, &mut cc_min, &mut sm_cnt, &mut tot_vram, &mut free_vram) }, 0);
    let gpu_name = unsafe { std::ffi::CStr::from_ptr(name_buf.as_ptr() as *const c_char) }.to_string_lossy();
    println!("=========================================================================");
    println!("  Zero-PCIe BitSplit-Spec Live Engine (Rust + CUDA sm_{}{} + AVX-VNNI)", cc_maj, cc_min);
    println!("  GPU: {} ({} SMs, {:.2} GiB free / {:.2} GiB total)", gpu_name, sm_cnt, free_vram as f64 / (1024.0 * 1024.0 * 1024.0), tot_vram as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("=========================================================================");

    let t_load = Instant::now();
    let model = load_bsplit(&model_path, cpu_embed, gpu_lsb_layers);
    let load_sec = t_load.elapsed().as_secs_f64();
    let h = &model.header;
    println!(
        "Loaded {:?} in {:.2}s | L={} H={} I={} Q={}:KV={} hd={} V={} | mode={} clip={:.2} | GPU={:.1} MiB (+{:.1} MiB full-4b x{}L) | CPU_LSB={:.1} MiB + Scales={:.1} MiB | cpu_embed={}",
        model_path.file_name().unwrap(),
        load_sec,
        h.n_layers, h.hidden_size, h.intermediate_size, h.n_heads, h.n_kv_heads, h.head_dim, h.vocab_size,
        if h.quant_mode == 1 { "ASYM16_G64" } else { "SYM16_G64" },
        h.clip_ratio,
        model.gpu_sec1_uploaded_bytes as f64 / (1024.0 * 1024.0),
        model.gpu_extra_lsb_bytes as f64 / (1024.0 * 1024.0),
        model.n_gpu_full_layers,
        model.cpu_sec2_lsb.len() as f64 / (1024.0 * 1024.0),
        model.cpu_mlp_scales.len() as f64 / (1024.0 * 1024.0),
        model.cpu_embed.is_some(),
    );

    let tok_path = tok_path_override.unwrap_or_else(|| PathBuf::from(&model.tokenizer_path_meta));
    let tokenizer = if Path::new(&tok_path).exists() {
        Some(BpeTokenizer::from_file(&tok_path))
    } else {
        eprintln!("Warning: tokenizer not found at {:?}", tok_path);
        None
    };

    let prompt_ids: Vec<i32> = if let Some(ref s) = prompt_ids_str {
        s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<i32>().unwrap()).collect()
    } else {
        let tk = tokenizer.as_ref().expect("Tokenizer required when --prompt-ids is not given");
        let full_prompt = if raw_prompt {
            prompt.clone()
        } else {
            format!("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", prompt)
        };
        tk.encode(&full_prompt)
    };
    println!("Prompt tokens: {} | ctx={} | threads={} | cuda_graph={}", prompt_ids.len(), max_ctx, n_threads, use_graph);

    let eos_id = h.eos_token_id as i32;
    let mut engine = Engine::new(model, max_ctx, n_threads, use_graph, use_tc_prefill);

    let (mut f_after, mut t_after) = (0u64, 0u64);
    let _ = unsafe { gpu_mem_info(&mut f_after, &mut t_after) };
    println!(
        "VRAM after KV({}) alloc: {:.2} GiB used / {:.2} GiB total ({:.2} GiB free)",
        max_ctx,
        (t_after - f_after) as f64 / (1024.0 * 1024.0 * 1024.0),
        t_after as f64 / (1024.0 * 1024.0 * 1024.0),
        f_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    if do_profile {
        engine.run_profile();
        return;
    }

    engine.warmup_p0();

    if verify_exact {
        println!("\n=== [VERIFY-EXACT] Running TC-Prefill + K=1 Exact vs TC-Prefill + Spec(K={}) ===", draft_k);
        engine.use_tc_prefill = use_tc_prefill;
        let s_k1 = engine.generate_k1(&prompt_ids, max_tokens, eos_id, tokenizer.as_ref(), false);
        s_k1.print_summary();
        let s_sp = engine.generate_spec(&prompt_ids, max_tokens, draft_k, eos_id, tokenizer.as_ref(), !no_stream);
        s_sp.print_summary();
        let exact_match = s_k1.tokens == s_sp.tokens;
        println!(
            "EXACT LOSSLESS CHECK: {} ({}/{} tokens identical!)",
            if exact_match { "PASS 100.0%" } else { "MISMATCH!" },
            s_k1.tokens.iter().zip(s_sp.tokens.iter()).filter(|(a, b)| a == b).count(),
            s_k1.tokens.len().max(s_sp.tokens.len()),
        );
        if !exact_match {
            eprintln!("k1  : {:?}", &s_k1.tokens[..s_k1.tokens.len().min(20)]);
            eprintln!("spec: {:?}", &s_sp.tokens[..s_sp.tokens.len().min(20)]);
            std::process::exit(2);
        }
        return;
    }

    println!("\n=== OUTPUT ({}) ===", mode);
    let stats = match mode.as_str() {
        "k1" => engine.generate_k1(&prompt_ids, max_tokens, eos_id, tokenizer.as_ref(), !no_stream),
        "draft-only" => engine.generate_draft_only(&prompt_ids, max_tokens, eos_id, tokenizer.as_ref(), !no_stream),
        "spec" => engine.generate_spec(&prompt_ids, max_tokens, draft_k, eos_id, tokenizer.as_ref(), !no_stream),
        other => panic!("Unknown mode: {} (expected spec | k1 | draft-only)", other),
    };
    stats.print_summary();
}
