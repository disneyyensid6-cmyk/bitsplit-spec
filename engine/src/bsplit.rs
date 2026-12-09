#![allow(dead_code)]
use std::alloc::{alloc, dealloc, Layout};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr;

use crate::ffi::{gpu_memcpy_h2d, DevBuf, PinnedBytes};

pub const BSPLIT_MAGIC: [u8; 8] = *b"BSPLIT01";

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BsplitHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub header_size: u32,
    pub arch_id: u32,
    pub quant_mode: u32, // 0 = SYM16_G64, 1 = ASYM16_G64
    pub embed_dtype: u32,
    pub lm_head_dtype: u32,
    pub attn_dtype: u32,
    pub mlp_split_mode: u32,
    pub group_size: u32,
    pub fwht_block_size: u32,
    pub clip_ratio: f32,
    pub flags: u32, // bit0=tie_word_embeddings, bit1=has_qkv_bias, bit2=has_o_bias
    pub n_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub n_tensors: u32,
    pub reserved_u32: u32,
    pub dir_offset: u64,
    pub tokenizer_meta_offset: u64,
    pub tokenizer_meta_nbytes: u64,
    pub sec1_gpu_offset: u64,
    pub sec1_gpu_nbytes: u64,
    pub sec2_cpu_offset: u64,
    pub sec2_cpu_nbytes: u64,
    pub total_file_nbytes: u64,
    pub sec1_gpu_embed_nbytes: u64,
    pub mlp_scales_total_nbytes: u64,
    pub reserved_zero: [u8; 64],
}

const _: () = assert!(std::mem::size_of::<BsplitHeader>() == 256);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BsplitTensorEntry {
    pub layer_idx: u32,
    pub kind: u32,
    pub dtype: u32,
    pub section: u32,
    pub rows: u32,
    pub cols: u32,
    pub flags: u32,
    pub reserved: u32,
    pub file_offset: u64,
    pub section_offset: u64,
    pub nbytes: u64,
    pub padded_nbytes: u64,
}

const _: () = assert!(std::mem::size_of::<BsplitTensorEntry>() == 64);

pub mod kind {
    pub const EMBED_DATA: u32 = 1;
    pub const EMBED_SCALES: u32 = 2;
    pub const EMBED_ZEROS: u32 = 3;
    pub const LM_HEAD_DATA: u32 = 4;
    pub const LM_HEAD_SCALES: u32 = 5;
    pub const LM_HEAD_ZEROS: u32 = 6;
    pub const FINAL_NORM: u32 = 7;

    pub const INPUT_LAYERNORM: u32 = 10;
    pub const POST_ATTN_LAYERNORM: u32 = 11;

    pub const ATTN_Q_DATA: u32 = 20;
    pub const ATTN_Q_SCALES: u32 = 21;
    pub const ATTN_Q_ZEROS: u32 = 22;
    pub const ATTN_Q_BIAS: u32 = 23;
    pub const ATTN_K_DATA: u32 = 24;
    pub const ATTN_K_SCALES: u32 = 25;
    pub const ATTN_K_ZEROS: u32 = 26;
    pub const ATTN_K_BIAS: u32 = 27;
    pub const ATTN_V_DATA: u32 = 28;
    pub const ATTN_V_SCALES: u32 = 29;
    pub const ATTN_V_ZEROS: u32 = 30;
    pub const ATTN_V_BIAS: u32 = 31;
    pub const ATTN_O_DATA: u32 = 32;
    pub const ATTN_O_SCALES: u32 = 33;
    pub const ATTN_O_ZEROS: u32 = 34;
    pub const ATTN_O_BIAS: u32 = 35;

    pub const MLP_GATE_MSB: u32 = 40;
    pub const MLP_GATE_SCALES: u32 = 41;
    pub const MLP_GATE_ZEROS: u32 = 42;
    pub const MLP_GATE_LSB: u32 = 43;
    pub const MLP_UP_MSB: u32 = 44;
    pub const MLP_UP_SCALES: u32 = 45;
    pub const MLP_UP_ZEROS: u32 = 46;
    pub const MLP_UP_LSB: u32 = 47;
    pub const MLP_DOWN_MSB: u32 = 48;
    pub const MLP_DOWN_SCALES: u32 = 49;
    pub const MLP_DOWN_ZEROS: u32 = 50;
    pub const MLP_DOWN_LSB: u32 = 51;
}

/// 64-byte aligned heap buffer for DDR4 AVX-VNNI weights & scales
pub struct AlignedBytes {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

impl AlignedBytes {
    pub fn new_zeroed(len: usize) -> Self {
        let actual = len.max(64);
        let layout = Layout::from_size_align(actual, 64).expect("bad layout");
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "AlignedBytes alloc({} bytes) failed", actual);
        unsafe { ptr::write_bytes(ptr, 0, actual); }
        Self { ptr, len, layout }
    }
    pub fn as_ptr(&self) -> *const u8 { self.ptr }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize { self.len }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout); }
            self.ptr = ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
pub struct Q4GpuTensor {
    pub data: *const u8,
    pub scales: *const u16,
    pub zeros: *const u16, // null if SYM16
    pub bias: *const f32,  // null if no bias
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Copy)]
pub struct SplitMlpProj {
    pub d_w_msb: *const u8,
    pub d_w_lsb: *const u8, // non-null if promoted to full 4-bit GPU layer!
    pub d_scales: *const u16,
    pub d_zeros: *const u16, // null if SYM16
    pub h_w_lsb: *const u8,
    pub h_scales: *const u16,
    pub lsb_nbytes: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Copy)]
pub struct LayerWeights {
    pub d_input_ln: *const f32,
    pub d_post_ln: *const f32,
    pub attn_q: Q4GpuTensor,
    pub attn_k: Q4GpuTensor,
    pub attn_v: Q4GpuTensor,
    pub attn_o: Q4GpuTensor,
    pub mlp_gate: SplitMlpProj,
    pub mlp_up: SplitMlpProj,
    pub mlp_down: SplitMlpProj,
}

impl LayerWeights {
    #[inline]
    pub fn is_full_gpu(&self) -> bool {
        !self.mlp_gate.d_w_lsb.is_null()
    }
}

pub struct CpuEmbedQ4 {
    pub data_off: usize,
    pub scales_off: usize,
    pub zeros_off: Option<usize>,
    pub buf: AlignedBytes,
    pub vocab: usize,
    pub hidden: usize,
}

pub struct LoadedModel {
    pub header: BsplitHeader,
    pub tokenizer_path_meta: String,
    pub gpu_sec1: DevBuf<u8>,
    pub gpu_extra_lsb: Option<DevBuf<u8>>,
    pub cpu_sec2_lsb: PinnedBytes,
    pub cpu_mlp_scales: AlignedBytes,
    pub cpu_embed: Option<CpuEmbedQ4>,
    pub gpu_embed: Option<Q4GpuTensor>,
    pub lm_head: Q4GpuTensor,
    pub d_final_norm: *const f32,
    pub layers: Vec<LayerWeights>,
    pub gpu_sec1_uploaded_bytes: usize,
    pub gpu_extra_lsb_bytes: usize,
    pub n_gpu_full_layers: usize,
    pub max_proj_lsb_bytes: usize,
}

fn read_exact_chunks(f: &mut File, dst: &mut [u8]) -> std::io::Result<()> {
    let mut off = 0usize;
    while off < dst.len() {
        let chunk = (dst.len() - off).min(64 * 1024 * 1024);
        f.read_exact(&mut dst[off..off + chunk])?;
        off += chunk;
    }
    Ok(())
}

pub fn load_bsplit(path: &Path, cpu_embed_requested: bool, gpu_lsb_layers_req: usize) -> LoadedModel {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("Failed to open {:?}: {}", path, e));
    let mut hdr_bytes = [0u8; 256];
    f.read_exact(&mut hdr_bytes).expect("read BsplitHeader");
    let header: BsplitHeader = unsafe { ptr::read_unaligned(hdr_bytes.as_ptr() as *const BsplitHeader) };
    assert_eq!(header.magic, BSPLIT_MAGIC, "Invalid BSPLIT magic");
    assert_eq!(header.version, 1, "Unsupported BSPLIT version {}", header.version);
    assert_eq!(header.group_size, 64, "Only group_size=64 supported");
    assert_eq!(header.fwht_block_size, 64, "Only fwht_block_size=64 supported");

    // Read directory
    f.seek(SeekFrom::Start(header.dir_offset)).expect("seek dir");
    let n_tensors = header.n_tensors as usize;
    let mut dir_raw = vec![0u8; n_tensors * 64];
    f.read_exact(&mut dir_raw).expect("read dir");
    let mut entries = Vec::with_capacity(n_tensors);
    for i in 0..n_tensors {
        let e: BsplitTensorEntry = unsafe {
            ptr::read_unaligned(dir_raw.as_ptr().add(i * 64) as *const BsplitTensorEntry)
        };
        entries.push(e);
    }

    // Read tokenizer path metadata
    let mut tok_bytes = vec![0u8; header.tokenizer_meta_nbytes as usize];
    if !tok_bytes.is_empty() {
        f.seek(SeekFrom::Start(header.tokenizer_meta_offset)).expect("seek tok meta");
        f.read_exact(&mut tok_bytes).expect("read tok meta");
    }
    let tokenizer_path_meta = String::from_utf8_lossy(&tok_bytes).trim().to_string();

    let is_tied = (header.flags & 1) != 0;
    let use_cpu_embed = cpu_embed_requested && !is_tied && header.sec1_gpu_embed_nbytes > 0;
    let embed_prefix = if use_cpu_embed { header.sec1_gpu_embed_nbytes as usize } else { 0 };
    let gpu_bytes = (header.sec1_gpu_nbytes as usize) - embed_prefix;

    // 1. Optional CPU embed buffer (for untied 14B: saves 418 MiB VRAM!)
    let mut cpu_embed: Option<CpuEmbedQ4> = None;
    if use_cpu_embed {
        let mut emb_buf = AlignedBytes::new_zeroed(embed_prefix);
        f.seek(SeekFrom::Start(header.sec1_gpu_offset)).expect("seek embed");
        read_exact_chunks(&mut f, emb_buf.as_mut_slice()).expect("read embed to CPU");
        let ed = entries.iter().find(|e| e.layer_idx == u32::MAX && e.kind == kind::EMBED_DATA).expect("EMBED_DATA");
        let es = entries.iter().find(|e| e.layer_idx == u32::MAX && e.kind == kind::EMBED_SCALES).expect("EMBED_SCALES");
        let ez = entries.iter().find(|e| e.layer_idx == u32::MAX && e.kind == kind::EMBED_ZEROS);
        cpu_embed = Some(CpuEmbedQ4 {
            data_off: ed.section_offset as usize,
            scales_off: es.section_offset as usize,
            zeros_off: ez.map(|z| z.section_offset as usize),
            buf: emb_buf,
            vocab: header.vocab_size as usize,
            hidden: header.hidden_size as usize,
        });
    }

    // 2. Stream Section 1 from disk to GPU VRAM in 64 MiB chunks (low peak RAM!)
    let mut gpu_sec1 = DevBuf::<u8>::new(gpu_bytes);
    f.seek(SeekFrom::Start(header.sec1_gpu_offset + embed_prefix as u64)).expect("seek sec1");
    let chunk_cap = 64 * 1024 * 1024;
    let mut stage = vec![0u8; chunk_cap.min(gpu_bytes.max(1))];
    let mut uploaded = 0usize;
    while uploaded < gpu_bytes {
        let n = (gpu_bytes - uploaded).min(stage.len());
        f.read_exact(&mut stage[..n]).expect("read sec1 chunk");
        assert_eq!(
            unsafe { gpu_memcpy_h2d(gpu_sec1.as_mut_ptr().add(uploaded) as *mut _, stage.as_ptr() as *const _, n) },
            0
        );
        uploaded += n;
    }

    // 3. Load Section 2 (CPU DDR4 W_LSB) into page-locked pinned RAM (4096B-aligned for AVX-VNNI + 12.3 GB/s async PCIe prefill DMA!)
    let sec2_bytes = header.sec2_cpu_nbytes as usize;
    let mut cpu_sec2_lsb = PinnedBytes::new_zeroed(sec2_bytes);
    f.seek(SeekFrom::Start(header.sec2_cpu_offset)).expect("seek sec2");
    read_exact_chunks(&mut f, cpu_sec2_lsb.as_mut_slice()).expect("read sec2 W_LSB");

    // 4. Copy all MLP scales from file into contiguous 64B-aligned CPU RAM buffer
    let mut cpu_mlp_scales = AlignedBytes::new_zeroed(header.mlp_scales_total_nbytes as usize);
    let mut scale_cursor = 0usize;
    let mut cpu_scale_ptrs: std::collections::HashMap<(u32, u32), *const u16> = std::collections::HashMap::new();
    for e in &entries {
        if e.kind == kind::MLP_GATE_SCALES || e.kind == kind::MLP_UP_SCALES || e.kind == kind::MLP_DOWN_SCALES {
            let sz = e.padded_nbytes as usize;
            f.seek(SeekFrom::Start(e.file_offset)).expect("seek mlp scale");
            f.read_exact(&mut cpu_mlp_scales.as_mut_slice()[scale_cursor..scale_cursor + e.nbytes as usize]).expect("read mlp scale");
            let p = unsafe { cpu_mlp_scales.as_ptr().add(scale_cursor) as *const u16 };
            cpu_scale_ptrs.insert((e.layer_idx, e.kind), p);
            scale_cursor += sz;
        }
    }

    // Index entries by (layer_idx, kind)
    let mut map: std::collections::HashMap<(u32, u32), BsplitTensorEntry> = std::collections::HashMap::with_capacity(n_tensors);
    for e in entries {
        map.insert((e.layer_idx, e.kind), e);
    }

    let gpu_base = gpu_sec1.as_ptr();
    let cpu_base = cpu_sec2_lsb.as_ptr();

    let gpu_ptr = |layer: u32, k: u32| -> Option<(*const u8, BsplitTensorEntry)> {
        map.get(&(layer, k)).map(|&e| {
            assert_eq!(e.section, 1);
            let off = (e.section_offset as usize) - embed_prefix;
            (unsafe { gpu_base.add(off) }, e)
        })
    };
    let cpu_lsb_ptr = |layer: u32, k: u32| -> *const u8 {
        let e = map.get(&(layer, k)).unwrap_or_else(|| panic!("Missing CPU LSB ({},{})", layer, k));
        assert_eq!(e.section, 2);
        unsafe { cpu_base.add(e.section_offset as usize) }
    };

    let build_q4 = |layer: u32, kd: u32, ks: u32, kz: u32, kb: Option<u32>| -> Q4GpuTensor {
        let (dp, de) = gpu_ptr(layer, kd).unwrap_or_else(|| panic!("Missing Q4 data ({},{})", layer, kd));
        let (sp, _) = gpu_ptr(layer, ks).unwrap_or_else(|| panic!("Missing Q4 scales ({},{})", layer, ks));
        let zp = gpu_ptr(layer, kz).map(|(p, _)| p as *const u16).unwrap_or(ptr::null());
        let bp = kb.and_then(|k_b| gpu_ptr(layer, k_b)).map(|(p, _)| p as *const f32).unwrap_or(ptr::null());
        Q4GpuTensor {
            data: dp,
            scales: sp as *const u16,
            zeros: zp,
            bias: bp,
            rows: de.rows as usize,
            cols: de.cols as usize,
        }
    };

    let gpu_embed = if !use_cpu_embed {
        Some(build_q4(u32::MAX, kind::EMBED_DATA, kind::EMBED_SCALES, kind::EMBED_ZEROS, None))
    } else {
        None
    };

    let lm_head = if is_tied {
        gpu_embed.expect("Tied model requires GPU embed_tokens")
    } else {
        build_q4(u32::MAX, kind::LM_HEAD_DATA, kind::LM_HEAD_SCALES, kind::LM_HEAD_ZEROS, None)
    };

    let (d_final_norm_u8, _) = gpu_ptr(u32::MAX, kind::FINAL_NORM).expect("FINAL_NORM");

    let n_layers = header.n_layers as usize;
    let n_gpu_full = gpu_lsb_layers_req.min(n_layers);
    let n_front = n_gpu_full / 2;
    let n_back = n_gpu_full - n_front;
    let is_promoted = |l: usize| -> bool { l < n_front || l >= n_layers - n_back };

    // Optional Sandwich promotion: upload W_LSB of first n_front + last n_back layers into free VRAM!
    let mut extra_lsb_total = 0usize;
    let mut extra_lsb_offs: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
    for l in 0..n_layers {
        if is_promoted(l) {
            let lu = l as u32;
            for kl in [kind::MLP_GATE_LSB, kind::MLP_UP_LSB, kind::MLP_DOWN_LSB] {
                let e = map.get(&(lu, kl)).expect("promoted LSB entry");
                extra_lsb_offs.insert((lu, kl), extra_lsb_total);
                extra_lsb_total += e.padded_nbytes as usize;
            }
        }
    }
    let gpu_extra_lsb = if extra_lsb_total > 0 {
        let mut buf = DevBuf::<u8>::new(extra_lsb_total);
        for l in 0..n_layers {
            if is_promoted(l) {
                let lu = l as u32;
                for kl in [kind::MLP_GATE_LSB, kind::MLP_UP_LSB, kind::MLP_DOWN_LSB] {
                    let e = map.get(&(lu, kl)).unwrap();
                    let dst_off = extra_lsb_offs[&(lu, kl)];
                    let src_ptr = cpu_lsb_ptr(lu, kl);
                    assert_eq!(
                        unsafe { gpu_memcpy_h2d(buf.as_mut_ptr().add(dst_off) as *mut _, src_ptr as *const _, e.nbytes as usize) },
                        0
                    );
                }
            }
        }
        Some(buf)
    } else {
        None
    };

    let mut max_proj_lsb_bytes = 0usize;
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let lu = l as u32;
        let (in_ln, _) = gpu_ptr(lu, kind::INPUT_LAYERNORM).expect("INPUT_LAYERNORM");
        let (post_ln, _) = gpu_ptr(lu, kind::POST_ATTN_LAYERNORM).expect("POST_ATTN_LAYERNORM");

        let mut build_mlp = |km: u32, ks: u32, kz: u32, kl: u32| -> SplitMlpProj {
            let (mp, me) = gpu_ptr(lu, km).expect("MLP MSB");
            let (sp, _) = gpu_ptr(lu, ks).expect("MLP scales");
            let zp = gpu_ptr(lu, kz).map(|(p, _)| p as *const u16).unwrap_or(ptr::null());
            let le = map.get(&(lu, kl)).expect("MLP LSB entry");
            let lp = cpu_lsb_ptr(lu, kl);
            let hsp = *cpu_scale_ptrs.get(&(lu, ks)).expect("CPU MLP scales ptr");
            let lsb_nbytes = le.nbytes as usize;
            if lsb_nbytes > max_proj_lsb_bytes { max_proj_lsb_bytes = lsb_nbytes; }
            let d_lp = if let (Some(ref ex), Some(&off)) = (&gpu_extra_lsb, extra_lsb_offs.get(&(lu, kl))) {
                unsafe { ex.as_ptr().add(off) }
            } else {
                ptr::null()
            };
            SplitMlpProj {
                d_w_msb: mp,
                d_w_lsb: d_lp,
                d_scales: sp as *const u16,
                d_zeros: zp,
                h_w_lsb: lp,
                h_scales: hsp,
                lsb_nbytes,
                rows: me.rows as usize,
                cols: me.cols as usize,
            }
        };

        layers.push(LayerWeights {
            d_input_ln: in_ln as *const f32,
            d_post_ln: post_ln as *const f32,
            attn_q: build_q4(lu, kind::ATTN_Q_DATA, kind::ATTN_Q_SCALES, kind::ATTN_Q_ZEROS, Some(kind::ATTN_Q_BIAS)),
            attn_k: build_q4(lu, kind::ATTN_K_DATA, kind::ATTN_K_SCALES, kind::ATTN_K_ZEROS, Some(kind::ATTN_K_BIAS)),
            attn_v: build_q4(lu, kind::ATTN_V_DATA, kind::ATTN_V_SCALES, kind::ATTN_V_ZEROS, Some(kind::ATTN_V_BIAS)),
            attn_o: build_q4(lu, kind::ATTN_O_DATA, kind::ATTN_O_SCALES, kind::ATTN_O_ZEROS, Some(kind::ATTN_O_BIAS)),
            mlp_gate: build_mlp(kind::MLP_GATE_MSB, kind::MLP_GATE_SCALES, kind::MLP_GATE_ZEROS, kind::MLP_GATE_LSB),
            mlp_up: build_mlp(kind::MLP_UP_MSB, kind::MLP_UP_SCALES, kind::MLP_UP_ZEROS, kind::MLP_UP_LSB),
            mlp_down: build_mlp(kind::MLP_DOWN_MSB, kind::MLP_DOWN_SCALES, kind::MLP_DOWN_ZEROS, kind::MLP_DOWN_LSB),
        });
    }

    LoadedModel {
        header,
        tokenizer_path_meta,
        gpu_sec1,
        gpu_extra_lsb,
        cpu_sec2_lsb,
        cpu_mlp_scales,
        cpu_embed,
        gpu_embed,
        lm_head,
        d_final_norm: d_final_norm_u8 as *const f32,
        layers,
        gpu_sec1_uploaded_bytes: gpu_bytes,
        gpu_extra_lsb_bytes: extra_lsb_total,
        n_gpu_full_layers: n_gpu_full,
        max_proj_lsb_bytes,
    }
}
