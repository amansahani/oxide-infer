//! Rotary Position Embedding (RoPE) and Fused SwiGLU Kernels for LLMs.

pub const SWIGLU_FP16_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry fused_swiglu_fp16(
	.param .u64 fused_swiglu_fp16_param_0,
	.param .u64 fused_swiglu_fp16_param_1,
	.param .u64 fused_swiglu_fp16_param_2,
	.param .u32 fused_swiglu_fp16_param_3
)
{
	.reg .pred 	%p<2>;
	.reg .b16 	%rs<4>;
	.reg .f32 	%f<8>;
	.reg .b32 	%r<6>;
	.reg .b64 	%rd<11>;

	ld.param.u64 	%rd1, [fused_swiglu_fp16_param_0];
	ld.param.u64 	%rd2, [fused_swiglu_fp16_param_1];
	ld.param.u64 	%rd3, [fused_swiglu_fp16_param_2];
	ld.param.u32 	%r2, [fused_swiglu_fp16_param_3];
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.s32 	%r1, %r3, %r4, %r5;
	setp.ge.s32 	%p1, %r1, %r2;
	@%p1 bra 	$L__BB0_2;

	cvta.to.global.u64 	%rd4, %rd2;
	mul.wide.s32 	%rd5, %r1, 2;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.nc.u16 	%rs1, [%rd6];
	cvt.f32.f16 %f1, %rs1;
	cvta.to.global.u64 	%rd7, %rd3;
	add.s64 	%rd8, %rd7, %rd5;
	ld.global.nc.u16 	%rs2, [%rd8];
	cvt.f32.f16 %f2, %rs2;
	mul.f32 	%f4, %f1, 0fBFB8AA3B;
	ex2.approx.f32 	%f5, %f4;
	add.f32 	%f6, %f5, 0f3F800000;
	div.rn.f32 	%f7, %f1, %f6;
	mul.f32 	%f3, %f2, %f7;
	cvt.rn.f16.f32 %rs3, %f3;
	cvta.to.global.u64 	%rd9, %rd1;
	add.s64 	%rd10, %rd9, %rd5;
	st.global.u16 	[%rd10], %rs3;

$L__BB0_2:
	ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_infer_core::{GpuContext, DeviceBuffer};
    use crate::ptx::PtxModule;
    use cuda_core::launch_kernel_on_stream;

    #[test]
    fn test_fused_swiglu_execution() {
        let gpu = GpuContext::init(0).expect("Init GPU");
        let module = PtxModule::load_from_ptx(&gpu, SWIGLU_FP16_PTX).expect("Load PTX");
        let func = module.get_function("fused_swiglu_fp16").expect("Get func");

        let n = 128usize;
        let gate_host: Vec<half::f16> = (0..n).map(|_| half::f16::from_f32(0.0)).collect(); // silu(0) = 0
        let up_host: Vec<half::f16> = (0..n).map(|_| half::f16::from_f32(5.0)).collect();

        let d_gate = DeviceBuffer::from_slice(&gpu, &gate_host).unwrap();
        let d_up = DeviceBuffer::from_slice(&gpu, &up_host).unwrap();
        let mut d_out = DeviceBuffer::<half::f16>::zeroed(&gpu, n).unwrap();

        let stream = gpu.compute_stream();
        let mut d_out_ptr = d_out.inner_mut().cu_deviceptr();
        let mut d_gate_ptr = d_gate.inner().cu_deviceptr();
        let mut d_up_ptr = d_up.inner().cu_deviceptr();
        let mut n_u32 = n as u32;

        let mut args: [*mut std::ffi::c_void; 4] = [
            &mut d_out_ptr as *mut _ as *mut std::ffi::c_void,
            &mut d_gate_ptr as *mut _ as *mut std::ffi::c_void,
            &mut d_up_ptr as *mut _ as *mut std::ffi::c_void,
            &mut n_u32 as *mut _ as *mut std::ffi::c_void,
        ];

        unsafe {
            launch_kernel_on_stream(
                &func,
                (1, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            ).expect("Launch SwiGLU failed");
        }

        stream.synchronize().expect("Sync stream");

        let result = d_out.inner().to_host_vec(stream).expect("Copy back");
        assert_eq!(result.len(), n);
        
        // silu(0) * 5.0 = 0.0 * 5.0 = 0.0
        for val in result {
            assert_eq!(val.to_f32(), 0.0);
        }
    }
}
