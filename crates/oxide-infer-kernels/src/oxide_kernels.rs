//! Multi-architecture cuda-oxide kernels: every PTX artifact is committed
//! to the repo (`kernels/oxide-kernels/*.ptx`, one per target) and the
//! loader picks the artifact matching the device's compute capability,
//! with sm_80 as the JIT fallback for newer unknown silicon.

use anyhow::{Context as AnyhowContext, Result};
use std::sync::OnceLock;

use cuda_core::{Stream, launch_kernel_on_stream};
use std::ffi::c_void;

use crate::PtxModule;
use oxide_infer_core::GpuContext;

pub const OXIDE_KERNELS_PTX_SM80: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm80.ptx");
pub const OXIDE_KERNELS_PTX_SM90: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_90.ptx");
pub const OXIDE_KERNELS_PTX_SM100: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_100.ptx");
pub const OXIDE_KERNELS_PTX_SM103: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_103.ptx");
pub const OXIDE_KERNELS_PTX_SM110: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_110.ptx");
pub const OXIDE_KERNELS_PTX_SM120: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_120.ptx");
pub const OXIDE_KERNELS_PTX_SM121: &str =
    include_str!("../../../kernels/oxide-kernels/oxide_kernels_sm_121.ptx");

/// Detect the device's compute capability as `sm_XX` (e.g. `sm_86`,
/// `sm_90`) via `cuda_core`.
pub fn detect_sm(gpu: &GpuContext) -> String {
    static CACHED: OnceLock<String> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            let dev = gpu.device().clone();
            unsafe { cuda_core::get_device_sm_name(dev.cu_device()) }
                .unwrap_or_else(|_| "sm_80".to_string())
        })
        .clone()
}

/// Select the committed PTX artifact for `sm`. Unknown archs fall back to
/// sm_80 (which every later GPU can JIT-compile).
pub fn select_ptx(sm: &str) -> &'static str {
    match sm {
        "sm_90" | "sm_90a" => OXIDE_KERNELS_PTX_SM90,
        "sm_100" | "sm_100a" => OXIDE_KERNELS_PTX_SM100,
        "sm_103" | "sm_103a" => OXIDE_KERNELS_PTX_SM103,
        "sm_110" | "sm_110a" => OXIDE_KERNELS_PTX_SM110,
        "sm_120" | "sm_120a" => OXIDE_KERNELS_PTX_SM120,
        "sm_121" | "sm_121a" => OXIDE_KERNELS_PTX_SM121,
        _ => OXIDE_KERNELS_PTX_SM80,
    }
}

/// Loaded multi-arch kernel module for this process.
pub struct OxideKernels {
    module: PtxModule,
    arch: String,
}

impl OxideKernels {
    pub fn new(gpu: &GpuContext) -> Result<Self> {
        let arch = detect_sm(gpu);
        let module = PtxModule::load_from_ptx(gpu, select_ptx(&arch))
            .with_context(|| format!("oxide-kernels PTX load ({arch})"))?;
        Ok(Self { module, arch })
    }

    /// The PTX arch that was loaded (for logs / diagnostics).
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Underlying module; callers pull `Function` handles out of it.
    /// The module stays alive as long as `self` lives.
    pub fn module(&self) -> &PtxModule {
        &self.module
    }

    /// Raw-pointer launch of `batched_rms_norm_vec8_fp16`.
    /// Params lower as (ptr, len) per slice; grid (1, B, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_rms_norm(
        &self,
        stream: &Stream,
        out_ptr: u64, out_len: u64,
        input_ptr: u64, input_len: u64,
        weight_ptr: u64, weight_len: u64,
        eps: f32, h_size: u32, b_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_rms_norm_vec8_fp16")?;
        let mut out_ptr = out_ptr;
        let mut out_len = out_len;
        let mut input_ptr = input_ptr;
        let mut input_len = input_len;
        let mut weight_ptr = weight_ptr;
        let mut weight_len = weight_len;
        let mut eps = eps;
        let mut h_size = h_size;
        let mut b_size = b_size;
        let mut args: [*mut c_void; 9] = [
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_len as *mut _ as *mut c_void,
            &mut input_ptr as *mut _ as *mut c_void,
            &mut input_len as *mut _ as *mut c_void,
            &mut weight_ptr as *mut _ as *mut c_void,
            &mut weight_len as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut h_size as *mut _ as *mut c_void,
            &mut b_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (1, b_size, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `conv_state_prefill_fp16`.
    /// grid (hidden/256, rows, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_state_prefill(
        &self,
        stream: &Stream,
        pool_ptr: u64, pool_len: u64,
        carry_ptr: u64, carry_len: u64,
        origin_ptr: u64, origin_len: u64,
        pos_ptr: u64, pos_len: u64,
        bcx_ptr: u64, bcx_len: u64,
        hidden: u32, k_len: u32, rows: u32,
        row_stride: u32, bcx_row_bytes: u32, x_off_bytes: u32,
    ) -> Result<()> {
        let func = self.module().get_function("conv_state_prefill_fp16")?;
        let mut pool_ptr = pool_ptr;
        let mut pool_len = pool_len;
        let mut carry_ptr = carry_ptr;
        let mut carry_len = carry_len;
        let mut origin_ptr = origin_ptr;
        let mut origin_len = origin_len;
        let mut pos_ptr = pos_ptr;
        let mut pos_len = pos_len;
        let mut bcx_ptr = bcx_ptr;
        let mut bcx_len = bcx_len;
        let mut hidden = hidden;
        let mut k_len = k_len;
        let mut rows = rows;
        let mut row_stride = row_stride;
        let mut bcx_row_bytes = bcx_row_bytes;
        let mut x_off_bytes = x_off_bytes;
        let mut args: [*mut c_void; 16] = [
            &mut pool_ptr as *mut _ as *mut c_void,
            &mut pool_len as *mut _ as *mut c_void,
            &mut carry_ptr as *mut _ as *mut c_void,
            &mut carry_len as *mut _ as *mut c_void,
            &mut origin_ptr as *mut _ as *mut c_void,
            &mut origin_len as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut pos_len as *mut _ as *mut c_void,
            &mut bcx_ptr as *mut _ as *mut c_void,
            &mut bcx_len as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut k_len as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut row_stride as *mut _ as *mut c_void,
            &mut bcx_row_bytes as *mut _ as *mut c_void,
            &mut x_off_bytes as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (hidden / 256, rows, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_attn_pack_q_fp16`.
    /// grid (rows, 1, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_pack_q(
        &self,
        stream: &Stream,
        q_ptr: u64, q_len: u64,
        pack_ptr: u64, pack_len: u64,
        num_heads: u32, head_dim: u32, rows: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_attn_pack_q_fp16")?;
        let mut q_ptr = q_ptr;
        let mut q_len = q_len;
        let mut pack_ptr = pack_ptr;
        let mut pack_len = pack_len;
        let mut num_heads = num_heads;
        let mut head_dim = head_dim;
        let mut rows = rows;
        let mut args: [*mut c_void; 7] = [
            &mut q_ptr as *mut _ as *mut c_void,
            &mut q_len as *mut _ as *mut c_void,
            &mut pack_ptr as *mut _ as *mut c_void,
            &mut pack_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (rows, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_attn_softmax_mask_fp16`.
    /// grid (rows, heads, 1), block (128, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_softmax_mask(
        &self,
        stream: &Stream,
        scores_ptr: u64, scores_len: u64,
        p_ptr: u64, p_len: u64,
        sums_ptr: u64, sums_len: u64,
        seq_ptr: u64, seq_len: u64,
        rows: u32, heads: u32, keys: u32, t_lo: u32, window: u32, scale: f32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_attn_softmax_mask_fp16")?;
        let mut scores_ptr = scores_ptr;
        let mut scores_len = scores_len;
        let mut p_ptr = p_ptr;
        let mut p_len = p_len;
        let mut sums_ptr = sums_ptr;
        let mut sums_len = sums_len;
        let mut seq_ptr = seq_ptr;
        let mut seq_len = seq_len;
        let mut rows = rows;
        let mut keys = keys;
        let mut t_lo = t_lo;
        let mut window = window;
        let mut scale = scale;
        let mut args: [*mut c_void; 13] = [
            &mut scores_ptr as *mut _ as *mut c_void,
            &mut scores_len as *mut _ as *mut c_void,
            &mut p_ptr as *mut _ as *mut c_void,
            &mut p_len as *mut _ as *mut c_void,
            &mut sums_ptr as *mut _ as *mut c_void,
            &mut sums_len as *mut _ as *mut c_void,
            &mut seq_ptr as *mut _ as *mut c_void,
            &mut seq_len as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut keys as *mut _ as *mut c_void,
            &mut t_lo as *mut _ as *mut c_void,
            &mut window as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (rows, heads, 1), (128, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_attn_gate_scatter_fp16`.
    /// grid (heads, rows, 1), block (head_dim, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gate_scatter(
        &self,
        stream: &Stream,
        ctx_ptr: u64, ctx_len: u64,
        tmp_ptr: u64, tmp_len: u64,
        gate_ptr: u64, gate_len: u64,
        sums_ptr: u64, sums_len: u64,
        rows: u32, num_heads: u32, head_dim: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_attn_gate_scatter_fp16")?;
        let mut ctx_ptr = ctx_ptr;
        let mut ctx_len = ctx_len;
        let mut tmp_ptr = tmp_ptr;
        let mut tmp_len = tmp_len;
        let mut gate_ptr = gate_ptr;
        let mut gate_len = gate_len;
        let mut sums_ptr = sums_ptr;
        let mut sums_len = sums_len;
        let mut rows = rows;
        let mut num_heads = num_heads;
        let mut head_dim = head_dim;
        let mut args: [*mut c_void; 11] = [
            &mut ctx_ptr as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut tmp_ptr as *mut _ as *mut c_void,
            &mut tmp_len as *mut _ as *mut c_void,
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut gate_len as *mut _ as *mut c_void,
            &mut sums_ptr as *mut _ as *mut c_void,
            &mut sums_len as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_heads, rows, 1), (head_dim, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_fused_causal_conv1d_gating_ptr_fp16`.
    /// grid (hsize / 256, B, 1), block (256, 1, 1). hidden_size % 256 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_causal_conv_gating(
        &self,
        stream: &Stream,
        y_ptr: u64, y_len: u64,
        state_ptrs_ptr: u64, state_ptrs_len: u64,
        bcx_ptr: u64, bcx_len: u64,
        w_ptr: u64, w_len: u64,
        hidden_size: u32, k_len: u32, b_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_fused_causal_conv1d_gating_ptr_fp16")?;
        let mut y_ptr = y_ptr;
        let mut y_len = y_len;
        let mut state_ptrs_ptr = state_ptrs_ptr;
        let mut state_ptrs_len = state_ptrs_len;
        let mut bcx_ptr = bcx_ptr;
        let mut bcx_len = bcx_len;
        let mut w_ptr = w_ptr;
        let mut w_len = w_len;
        let mut hidden_size = hidden_size;
        let mut k_len = k_len;
        let mut b_size = b_size;
        let mut args: [*mut c_void; 11] = [
            &mut y_ptr as *mut _ as *mut c_void,
            &mut y_len as *mut _ as *mut c_void,
            &mut state_ptrs_ptr as *mut _ as *mut c_void,
            &mut state_ptrs_len as *mut _ as *mut c_void,
            &mut bcx_ptr as *mut _ as *mut c_void,
            &mut bcx_len as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut w_len as *mut _ as *mut c_void,
            &mut hidden_size as *mut _ as *mut c_void,
            &mut k_len as *mut _ as *mut c_void,
            &mut b_size as *mut _ as *mut c_void,
        ];
        // grid x = hidden_size/256, y = batch
        unsafe {
            launch_kernel_on_stream(&func, (hidden_size / 256, b_size, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_qk_rmsnorm_fp16`.
    /// grid (heads, B, 1), block (32, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_qk_rmsnorm(
        &self,
        stream: &Stream,
        x_ptr: u64, x_len: u64,
        w_ptr: u64, w_len: u64,
        eps: f32, num_heads: u32, head_dim: u32, batch_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_qk_rmsnorm_fp16")?;
        let mut x_ptr = x_ptr;
        let mut x_len = x_len;
        let mut w_ptr = w_ptr;
        let mut w_len = w_len;
        let mut eps = eps;
        let mut num_heads = num_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut args: [*mut c_void; 8] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut x_len as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut w_len as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_heads as u32, batch_size, 1), (32, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_sigmoid_gate_fp16`.
    /// grid (heads, B, 1), block (head_dim, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_sigmoid_gate(
        &self,
        stream: &Stream,
        ctx_ptr: u64, ctx_len: u64,
        gate_ptr: u64, gate_len: u64,
        num_heads: u32, head_dim: u32, batch_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_sigmoid_gate_fp16")?;
        let mut ctx_ptr = ctx_ptr;
        let mut ctx_len = ctx_len;
        let mut gate_ptr = gate_ptr;
        let mut gate_len = gate_len;
        let mut num_heads = num_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut args: [*mut c_void; 7] = [
            &mut ctx_ptr as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut gate_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_heads as u32, batch_size, 1), (head_dim, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_kv_copy_fp16`.
    /// grid (B, 1, 1), block (64, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_kv_copy(
        &self,
        stream: &Stream,
        dst_ptrs_ptr: u64, dst_ptrs_len: u64,
        src_ptr: u64, src_len: u64,
        pos_ids_ptr: u64, pos_ids_len: u64,
        kv_dim: u32, batch_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_kv_copy_fp16")?;
        let mut dst_ptrs_ptr = dst_ptrs_ptr;
        let mut dst_ptrs_len = dst_ptrs_len;
        let mut src_ptr = src_ptr;
        let mut src_len = src_len;
        let mut pos_ids_ptr = pos_ids_ptr;
        let mut pos_ids_len = pos_ids_len;
        let mut kv_dim = kv_dim;
        let mut batch_size = batch_size;
        let mut args: [*mut c_void; 8] = [
            &mut dst_ptrs_ptr as *mut _ as *mut c_void,
            &mut dst_ptrs_len as *mut _ as *mut c_void,
            &mut src_ptr as *mut _ as *mut c_void,
            &mut src_len as *mut _ as *mut c_void,
            &mut pos_ids_ptr as *mut _ as *mut c_void,
            &mut pos_ids_len as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (batch_size, 1, 1), (64, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_gqa_attention_online_fp16`.
    /// grid (kv_heads, B, 1), block (128, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gqa_attention_online(
        &self,
        stream: &Stream,
        ctx_ptr: u64, ctx_len: u64,
        q_ptr: u64, q_len: u64,
        k_ptrs_ptr: u64, k_ptrs_len: u64,
        v_ptrs_ptr: u64, v_ptrs_len: u64,
        seq_lens_ptr: u64, seq_lens_len: u64,
        num_q_heads: u32, num_kv_heads: u32, head_dim: u32,
        batch_size: u32, window: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_gqa_attention_online_fp16")?;
        let mut ctx_ptr = ctx_ptr;
        let mut ctx_len = ctx_len;
        let mut q_ptr = q_ptr;
        let mut q_len = q_len;
        let mut k_ptrs_ptr = k_ptrs_ptr;
        let mut k_ptrs_len = k_ptrs_len;
        let mut v_ptrs_ptr = v_ptrs_ptr;
        let mut v_ptrs_len = v_ptrs_len;
        let mut seq_lens_ptr = seq_lens_ptr;
        let mut seq_lens_len = seq_lens_len;
        let mut num_q_heads = num_q_heads;
        let mut num_kv_heads = num_kv_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut window = window;
        let mut args: [*mut c_void; 15] = [
            &mut ctx_ptr as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut q_len as *mut _ as *mut c_void,
            &mut k_ptrs_ptr as *mut _ as *mut c_void,
            &mut k_ptrs_len as *mut _ as *mut c_void,
            &mut v_ptrs_ptr as *mut _ as *mut c_void,
            &mut v_ptrs_len as *mut _ as *mut c_void,
            &mut seq_lens_ptr as *mut _ as *mut c_void,
            &mut seq_lens_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
            &mut window as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_kv_heads as u32, batch_size, 1), (128, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_gqa_attention_split4_fp16`.
    /// grid (kv_heads, B, nchunks), block (128, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gqa_attention_split4(
        &self,
        stream: &Stream,
        q_ptr: u64, q_len: u64,
        k_ptrs_ptr: u64, k_ptrs_len: u64,
        v_ptrs_ptr: u64, v_ptrs_len: u64,
        seq_lens_ptr: u64, seq_lens_len: u64,
        acc_ptr: u64, acc_len: u64,
        stats_ptr: u64, stats_len: u64,
        num_q_heads: u32, num_kv_heads: u32, head_dim: u32,
        batch_size: u32, window: u32, chunk_keys: u32, nchunks: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_gqa_attention_split4_fp16")?;
        let mut q_ptr = q_ptr;
        let mut q_len = q_len;
        let mut k_ptrs_ptr = k_ptrs_ptr;
        let mut k_ptrs_len = k_ptrs_len;
        let mut v_ptrs_ptr = v_ptrs_ptr;
        let mut v_ptrs_len = v_ptrs_len;
        let mut seq_lens_ptr = seq_lens_ptr;
        let mut seq_lens_len = seq_lens_len;
        let mut acc_ptr = acc_ptr;
        let mut acc_len = acc_len;
        let mut stats_ptr = stats_ptr;
        let mut stats_len = stats_len;
        let mut num_q_heads = num_q_heads;
        let mut num_kv_heads = num_kv_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut window = window;
        let mut chunk_keys = chunk_keys;
        let mut nchunks = nchunks;
        let mut args: [*mut c_void; 19] = [
            &mut q_ptr as *mut _ as *mut c_void,
            &mut q_len as *mut _ as *mut c_void,
            &mut k_ptrs_ptr as *mut _ as *mut c_void,
            &mut k_ptrs_len as *mut _ as *mut c_void,
            &mut v_ptrs_ptr as *mut _ as *mut c_void,
            &mut v_ptrs_len as *mut _ as *mut c_void,
            &mut seq_lens_ptr as *mut _ as *mut c_void,
            &mut seq_lens_len as *mut _ as *mut c_void,
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut acc_len as *mut _ as *mut c_void,
            &mut stats_ptr as *mut _ as *mut c_void,
            &mut stats_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
            &mut window as *mut _ as *mut c_void,
            &mut chunk_keys as *mut _ as *mut c_void,
            &mut nchunks as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_kv_heads as u32, batch_size, nchunks), (128, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_gqa_attention_split_fp16`.
    /// grid (kv_heads, B, nchunks), block (128, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gqa_attention_split(
        &self,
        stream: &Stream,
        q_ptr: u64, q_len: u64,
        k_ptrs_ptr: u64, k_ptrs_len: u64,
        v_ptrs_ptr: u64, v_ptrs_len: u64,
        seq_lens_ptr: u64, seq_lens_len: u64,
        acc_ptr: u64, acc_len: u64,
        stats_ptr: u64, stats_len: u64,
        num_q_heads: u32, num_kv_heads: u32, head_dim: u32,
        batch_size: u32, window: u32, chunk_keys: u32, nchunks: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_gqa_attention_split_fp16")?;
        let mut q_ptr = q_ptr;
        let mut q_len = q_len;
        let mut k_ptrs_ptr = k_ptrs_ptr;
        let mut k_ptrs_len = k_ptrs_len;
        let mut v_ptrs_ptr = v_ptrs_ptr;
        let mut v_ptrs_len = v_ptrs_len;
        let mut seq_lens_ptr = seq_lens_ptr;
        let mut seq_lens_len = seq_lens_len;
        let mut acc_ptr = acc_ptr;
        let mut acc_len = acc_len;
        let mut stats_ptr = stats_ptr;
        let mut stats_len = stats_len;
        let mut num_q_heads = num_q_heads;
        let mut num_kv_heads = num_kv_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut window = window;
        let mut chunk_keys = chunk_keys;
        let mut nchunks = nchunks;
        let mut args: [*mut c_void; 19] = [
            &mut q_ptr as *mut _ as *mut c_void,
            &mut q_len as *mut _ as *mut c_void,
            &mut k_ptrs_ptr as *mut _ as *mut c_void,
            &mut k_ptrs_len as *mut _ as *mut c_void,
            &mut v_ptrs_ptr as *mut _ as *mut c_void,
            &mut v_ptrs_len as *mut _ as *mut c_void,
            &mut seq_lens_ptr as *mut _ as *mut c_void,
            &mut seq_lens_len as *mut _ as *mut c_void,
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut acc_len as *mut _ as *mut c_void,
            &mut stats_ptr as *mut _ as *mut c_void,
            &mut stats_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
            &mut window as *mut _ as *mut c_void,
            &mut chunk_keys as *mut _ as *mut c_void,
            &mut nchunks as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_kv_heads as u32, batch_size, nchunks), (128, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_gqa_attn_combine_fp16`.
    /// grid (nq, B, 1), block (32, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gqa_attn_combine(
        &self,
        stream: &Stream,
        ctx_ptr: u64, ctx_len: u64,
        acc_ptr: u64, acc_len: u64,
        stats_ptr: u64, stats_len: u64,
        num_q_heads: u32, head_dim: u32, batch_size: u32, nchunks: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_gqa_attn_combine_fp16")?;
        let mut ctx_ptr = ctx_ptr;
        let mut ctx_len = ctx_len;
        let mut acc_ptr = acc_ptr;
        let mut acc_len = acc_len;
        let mut stats_ptr = stats_ptr;
        let mut stats_len = stats_len;
        let mut num_q_heads = num_q_heads;
        let mut head_dim = head_dim;
        let mut batch_size = batch_size;
        let mut nchunks = nchunks;
        let mut args: [*mut c_void; 10] = [
            &mut ctx_ptr as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut acc_len as *mut _ as *mut c_void,
            &mut stats_ptr as *mut _ as *mut c_void,
            &mut stats_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut batch_size as *mut _ as *mut c_void,
            &mut nchunks as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (num_q_heads as u32, batch_size, 1), (32, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_rope_fp16`.
    /// Params lower as (ptr, len) per slice; grid (grid_heads, B, 1), block (dim, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_rope(
        &self,
        stream: &Stream,
        x_ptr: u64, x_len: u64,
        cos_ptr: u64, cos_len: u64,
        sin_ptr: u64, sin_len: u64,
        pos_ptr: u64, pos_len: u64,
        num_heads: u32, head_dim: u32, b_size: u32, grid_heads: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_rope_fp16")?;
        let mut x_ptr = x_ptr;
        let mut x_len = x_len;
        let mut cos_ptr = cos_ptr;
        let mut cos_len = cos_len;
        let mut sin_ptr = sin_ptr;
        let mut sin_len = sin_len;
        let mut pos_ptr = pos_ptr;
        let mut pos_len = pos_len;
        let mut num_heads = num_heads;
        let mut head_dim = head_dim;
        let mut b_size = b_size;
        let mut args: [*mut c_void; 11] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut x_len as *mut _ as *mut c_void,
            &mut cos_ptr as *mut _ as *mut c_void,
            &mut cos_len as *mut _ as *mut c_void,
            &mut sin_ptr as *mut _ as *mut c_void,
            &mut sin_len as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut pos_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut b_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (grid_heads, b_size, 1), (head_dim, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_swiglu_separate_fp16`.
    /// out[i] = up[i] * silu(gate[i]); grid (ceil(n/256), 1, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_swiglu_separate(
        &self,
        stream: &Stream,
        act_ptr: u64, act_len: u64,
        gate_ptr: u64, gate_len: u64,
        up_ptr: u64, up_len: u64,
        n: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_swiglu_separate_fp16")?;
        let mut act_ptr = act_ptr;
        let mut act_len = act_len;
        let mut gate_ptr = gate_ptr;
        let mut gate_len = gate_len;
        let mut up_ptr = up_ptr;
        let mut up_len = up_len;
        let mut n = n;
        let mut args: [*mut c_void; 7] = [
            &mut act_ptr as *mut _ as *mut c_void,
            &mut act_len as *mut _ as *mut c_void,
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut gate_len as *mut _ as *mut c_void,
            &mut up_ptr as *mut _ as *mut c_void,
            &mut up_len as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (n.div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `batched_argmax_direct_f16`.
    /// grid (B, 1, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_argmax(
        &self,
        stream: &Stream,
        out_ptr: u64, out_len: u64,
        logits_ptr: u64, logits_len: u64,
        vocab_size: u32, b_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("batched_argmax_direct_f16")?;
        let mut out_ptr = out_ptr;
        let mut out_len = out_len;
        let mut logits_ptr = logits_ptr;
        let mut logits_len = logits_len;
        let mut vocab_size = vocab_size;
        let mut args: [*mut c_void; 5] = [
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_len as *mut _ as *mut c_void,
            &mut logits_ptr as *mut _ as *mut c_void,
            &mut logits_len as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (b_size, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `embedding_lookup_fp16`.
    /// out[b*dim + i] = f16(table[tokens[b]*dim + i]); grid (B, 1, 1), block (256, 1, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_lookup(
        &self,
        stream: &Stream,
        out_ptr: u64, out_len: u64,
        table_ptr: u64, table_len: u64,
        tokens_ptr: u64, tokens_len: u64,
        dim: u32, b_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("embedding_lookup_fp16")?;
        let mut out_ptr = out_ptr;
        let mut out_len = out_len;
        let mut table_ptr = table_ptr;
        let mut table_len = table_len;
        let mut tokens_ptr = tokens_ptr;
        let mut tokens_len = tokens_len;
        let mut dim = dim;
        let mut b_size = b_size;
        let mut args: [*mut c_void; 8] = [
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_len as *mut _ as *mut c_void,
            &mut table_ptr as *mut _ as *mut c_void,
            &mut table_len as *mut _ as *mut c_void,
            &mut tokens_ptr as *mut _ as *mut c_void,
            &mut tokens_len as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut b_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (b_size, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    /// Raw-pointer launch of `residual_add_fp16`: hidden += ffn_out (f32 add, f16 out).
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add(
        &self,
        stream: &Stream,
        hidden_ptr: u64, hidden_len: u64,
        ffn_ptr: u64, ffn_len: u64,
        h_size: u32, b_size: u32,
    ) -> Result<()> {
        let func = self.module().get_function("residual_add_fp16")?;
        let mut hidden_ptr = hidden_ptr;
        let mut hidden_len = hidden_len;
        let mut ffn_ptr = ffn_ptr;
        let mut ffn_len = ffn_len;
        let mut h_size = h_size;
        let mut b_size = b_size;
        let mut args: [*mut c_void; 6] = [
            &mut hidden_ptr as *mut _ as *mut c_void,
            &mut hidden_len as *mut _ as *mut c_void,
            &mut ffn_ptr as *mut _ as *mut c_void,
            &mut ffn_len as *mut _ as *mut c_void,
            &mut h_size as *mut _ as *mut c_void,
            &mut b_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel_on_stream(&func, (1, b_size, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }
}
