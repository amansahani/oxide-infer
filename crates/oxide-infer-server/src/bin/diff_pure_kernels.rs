//! Per-kernel differential test: cuda-oxide port vs the original PTX.
//!
//! Runs each migrated kernel twice on identical inputs - once from the
//! embedded PTX module, once from the multi-arch oxide-kernels artifact -
//! and compares outputs bitwise. This is the ground truth for "is the port
//! exact": end-to-end text comparison can hide or amplify a single-ULP
//! difference through argmax near-ties, but a direct kernel comparison
//! cannot.
//!
//! Run: cargo run --release --bin diff_pure_kernels

use anyhow::Result;
use half::f16;
use oxide_infer_core::{DeviceBuffer, GpuContext};
use oxide_infer_kernels::batched_attn::{
    BATCHED_ARGMAX_DIRECT_PTX, BATCHED_EMBED_LOOKUP_PTX, BATCHED_GQA_ATTENTION_ONLINE_PTX,
    BATCHED_KV_COPY_PTX, BATCHED_QK_RMSNORM_PTX, BATCHED_ROPE_PTX, BATCHED_SIGMOID_GATE_PTX,
};
use oxide_infer_kernels::oxide_kernels::OxideKernels;
use oxide_infer_kernels::PtxModule;
use oxide_infer_models::RESIDUAL_ADD_PTX;

const HIDDEN: usize = 2048;
const HD: usize = 128;
const NH: usize = 16;
const NKV: usize = 4;
const B: usize = 17;

fn rng_f16(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = ((s >> 33) as f32 / (1u64 << 31) as f32) * 4.0 - 2.0;
            f16::from_f32(f).to_bits()
        })
        .collect()
}

/// Compare two u16 buffers bitwise, reporting mismatches and the worst f16 delta.
fn report(name: &str, a: &[u16], b: &[u16]) -> bool {
    assert_eq!(a.len(), b.len(), "{name}: length mismatch");
    let mut bad = 0usize;
    let mut worst = 0.0f64;
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x != y {
            bad += 1;
            if first.is_none() {
                first = Some(i);
            }
            let d = (f16::from_bits(x).to_f64() - f16::from_bits(y).to_f64()).abs();
            worst = worst.max(d);
        }
    }
    if bad == 0 {
        println!("{name:28} BIT-EXACT ({} elems)", a.len());
        true
    } else {
        println!(
            "{name:28} DIFFERS {bad}/{} elems, worst |d| = {worst:.3e}, first @ {} (ptx {:#06x} vs pure {:#06x})",
            a.len(),
            first.unwrap(),
            a[first.unwrap()],
            b[first.unwrap()]
        );
        false
    }
}

/// Bitwise f32 comparison (exactness, not tolerance).
fn report_f32(name: &str, a: &[f32], b: &[f32]) -> bool {
    assert_eq!(a.len(), b.len(), "{name}: length mismatch");
    let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
    if bad == 0 {
        println!("{name:28} BIT-EXACT ({} elems)", a.len());
        true
    } else {
        println!("{name:28} DIFFERS {bad}/{} elems, worst |d| = {worst:.3e}", a.len());
        false
    }
}

fn main() -> Result<()> {
    let gpu = GpuContext::init(0)?;
    let stream = gpu.compute_stream().clone();
    let ok = OxideKernels::new(&gpu)?;
    println!("oxide-kernels arch: {}\n", ok.arch());

    let mut all = true;

    // ---------------- RMSNorm ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, RESIDUAL_ADD_PTX)?;
        let f = ptx.get_function("batched_rms_norm_vec8_fp16")?;
        let x = rng_f16(B * HIDDEN, 1);
        let w = rng_f16(HIDDEN, 2);
        let xd = DeviceBuffer::from_slice(&gpu, &x)?;
        let wd = DeviceBuffer::from_slice(&gpu, &w)?;
        let mut out1 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let mut out2 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let (mut o, mut xi, mut wp) = (out1.inner().cu_deviceptr(), xd.inner().cu_deviceptr(), wd.inner().cu_deviceptr());
        let (mut eps, mut h, mut bs) = (1e-5f32, HIDDEN as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 6] = [
            &mut o as *mut _ as *mut _, &mut xi as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
            &mut eps as *mut _ as *mut _, &mut h as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (1, bs, 1), (256, 1, 1), 0, &stream, &mut args)? };
        ok.batched_rms_norm(
            &stream, out2.inner().cu_deviceptr(), (B * HIDDEN) as u64,
            xd.inner().cu_deviceptr(), (B * HIDDEN) as u64,
            wd.inner().cu_deviceptr(), HIDDEN as u64, 1e-5, HIDDEN as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("batched_rms_norm", &out1.inner().to_host_vec(&stream)?, &out2.inner().to_host_vec(&stream)?);
    }

    // ---------------- residual add ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, RESIDUAL_ADD_PTX)?;
        let f = ptx.get_function("batched_residual_add_fp16")?;
        let a = rng_f16(B * HIDDEN, 3);
        let b = rng_f16(B * HIDDEN, 4);
        let ad = DeviceBuffer::from_slice(&gpu, &a)?;
        let bd = DeviceBuffer::from_slice(&gpu, &b)?;
        let ad2 = DeviceBuffer::from_slice(&gpu, &a)?;
        let bd2 = DeviceBuffer::from_slice(&gpu, &b)?;
        let (mut ap, mut bp) = (ad.inner().cu_deviceptr(), bd.inner().cu_deviceptr());
        let (mut h, mut bs) = (HIDDEN as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 4] = [
            &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _,
            &mut h as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (1, bs, 1), (256, 1, 1), 0, &stream, &mut args)? };
        ok.residual_add(
            &stream, ad2.inner().cu_deviceptr(), (B * HIDDEN) as u64,
            bd2.inner().cu_deviceptr(), (B * HIDDEN) as u64, HIDDEN as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("residual_add", &ad.inner().to_host_vec(&stream)?, &ad2.inner().to_host_vec(&stream)?);
    }

    // ---------------- RoPE ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_ROPE_PTX)?;
        let f = ptx.get_function("batched_rope_fp16")?;
        let x = rng_f16(B * NH * HD, 5);
        let cos = rng_f16(64 * HD, 6);
        let sin = rng_f16(64 * HD, 7);
        let pos: Vec<u32> = vec![3, 17];
        let cd = DeviceBuffer::from_slice(&gpu, &cos)?;
        let sd = DeviceBuffer::from_slice(&gpu, &sin)?;
        let pd = DeviceBuffer::from_slice(&gpu, &pos)?;
        // in-place kernel: two independent copies
        let mut xd = DeviceBuffer::from_slice(&gpu, &x)?;
        let mut xd2 = DeviceBuffer::from_slice(&gpu, &x)?;
        let (mut xp, mut cp, mut sp, mut pp) = (
            xd.inner_mut().cu_deviceptr(), cd.inner().cu_deviceptr(),
            sd.inner().cu_deviceptr(), pd.inner().cu_deviceptr(),
        );
        let (mut nh, mut hd, mut bs) = (NH as u32, HD as u32, B as u32);
        let mut argsv: [*mut std::ffi::c_void; 7] = [
            &mut xp as *mut _ as *mut _, &mut cp as *mut _ as *mut _, &mut sp as *mut _ as *mut _,
            &mut pp as *mut _ as *mut _, &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
            &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (nh, bs, 1), (hd, 1, 1), 0, &stream, &mut argsv)? };
        ok.batched_rope(
            &stream, xd2.inner_mut().cu_deviceptr(), (B * NH * HD) as u64,
            cd.inner().cu_deviceptr(), (64 * HD) as u64,
            sd.inner().cu_deviceptr(), (64 * HD) as u64,
            pd.inner().cu_deviceptr(), B as u64, NH as u32, HD as u32, B as u32, NH as u32,
        )?;
        stream.synchronize()?;
        all &= report("batched_rope", &xd.inner().to_host_vec(&stream)?, &xd2.inner().to_host_vec(&stream)?);
    }

    // ---------------- QK per-head RMSNorm ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_QK_RMSNORM_PTX)?;
        let f = ptx.get_function("batched_qk_rmsnorm_fp16")?;
        let x = rng_f16(B * NH * HD, 11);
        let w = rng_f16(HD, 12);
        let xd = DeviceBuffer::from_slice(&gpu, &x)?;
        let wd = DeviceBuffer::from_slice(&gpu, &w)?;
        let mut xd2 = DeviceBuffer::from_slice(&gpu, &x)?;
        let (mut xp, mut wp) = (xd.inner().cu_deviceptr(), wd.inner().cu_deviceptr());
        let (mut eps, mut nh, mut hd, mut bs) = (1e-5f32, NH as u32, HD as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 6] = [
            &mut xp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut eps as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (nh, bs, 1), (32, 1, 1), 0, &stream, &mut args)? };
        ok.batched_qk_rmsnorm(
            &stream, xd2.inner_mut().cu_deviceptr(), (B * NH * HD) as u64,
            wd.inner().cu_deviceptr(), HD as u64, 1e-5, NH as u32, HD as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("batched_qk_rmsnorm", &xd.inner().to_host_vec(&stream)?, &xd2.inner().to_host_vec(&stream)?);
    }

    // ---------------- sigmoid gate ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_SIGMOID_GATE_PTX)?;
        let f = ptx.get_function("batched_sigmoid_gate_fp16")?;
        let ctx = rng_f16(B * NH * HD, 13);
        let gate = rng_f16(B * NH, 14);
        let cd = DeviceBuffer::from_slice(&gpu, &ctx)?;
        let gd = DeviceBuffer::from_slice(&gpu, &gate)?;
        let mut cd2 = DeviceBuffer::from_slice(&gpu, &ctx)?;
        let mut gd2 = DeviceBuffer::from_slice(&gpu, &gate)?;
        let (mut cp, mut gp) = (cd.inner().cu_deviceptr(), gd.inner().cu_deviceptr());
        let (mut nh, mut hd, mut bs) = (NH as u32, HD as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 5] = [
            &mut cp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (nh, bs, 1), (hd, 1, 1), 0, &stream, &mut args)? };
        ok.batched_sigmoid_gate(
            &stream, cd2.inner_mut().cu_deviceptr(), (B * NH * HD) as u64,
            gd2.inner().cu_deviceptr(), (B * NH) as u64, NH as u32, HD as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("batched_sigmoid_gate", &cd.inner().to_host_vec(&stream)?, &cd2.inner().to_host_vec(&stream)?);
    }

    // ---------------- KV copy ----------------
    {
        const KV: usize = 512;
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_KV_COPY_PTX)?;
        let f = ptx.get_function("batched_kv_copy_fp16")?;
        let src = rng_f16(B * KV, 15);
        let pos: Vec<u32> = (0..B).map(|i| (4 + i * 3) as u32).collect();
        // two per-sequence caches
        let mut c0 = DeviceBuffer::<u16>::zeroed(&gpu, 64 * KV)?;
        let mut c1 = DeviceBuffer::<u16>::zeroed(&gpu, 64 * KV)?;
        let mut c0b = DeviceBuffer::<u16>::zeroed(&gpu, 64 * KV)?;
        let mut c1b = DeviceBuffer::<u16>::zeroed(&gpu, 64 * KV)?;
        let p0 = c0.inner_mut().cu_deviceptr();
        let p1 = c1.inner_mut().cu_deviceptr();
        let ptbl_host: Vec<u64> = (0..B).map(|i| if i % 2 == 0 { p0 } else { p1 }).collect();
        let ptbl = DeviceBuffer::from_slice(&gpu, &ptbl_host)?;
        let (q0, q1) = (c0b.inner_mut().cu_deviceptr(), c1b.inner_mut().cu_deviceptr());
        let ptbl2_host: Vec<u64> = (0..B).map(|i| if i % 2 == 0 { q0 } else { q1 }).collect();
        let ptbl2 = DeviceBuffer::from_slice(&gpu, &ptbl2_host)?;
        let sd = DeviceBuffer::from_slice(&gpu, &src)?;
        let pd = DeviceBuffer::from_slice(&gpu, &pos)?;
        let (mut dp, mut sp, mut pp) = (ptbl.inner().cu_deviceptr(), sd.inner().cu_deviceptr(), pd.inner().cu_deviceptr());
        let (mut kv, mut bs) = (KV as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 5] = [
            &mut dp as *mut _ as *mut _, &mut sp as *mut _ as *mut _,
            &mut pp as *mut _ as *mut _, &mut kv as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (bs, 1, 1), (64, 1, 1), 0, &stream, &mut args)? };
        ok.batched_kv_copy(
            &stream, ptbl2.inner().cu_deviceptr(), B as u64,
            sd.inner().cu_deviceptr(), (B * KV) as u64,
            pd.inner().cu_deviceptr(), B as u64, KV as u32, B as u32,
        )?;
        stream.synchronize()?;
        let mut all_ok = true;
        all_ok &= report("kv_copy cache0", &c0.inner().to_host_vec(&stream)?, &c0b.inner().to_host_vec(&stream)?);
        all_ok &= report("kv_copy cache1", &c1.inner().to_host_vec(&stream)?, &c1b.inner().to_host_vec(&stream)?);
        all &= all_ok;
    }

    // ---------------- argmax ----------------
    {
        const VOC: usize = 4096;
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_ARGMAX_DIRECT_PTX)?;
        let f = ptx.get_function("batched_argmax_direct_f16")?;
        let logits = rng_f16(B * VOC, 16);
        let ld = DeviceBuffer::from_slice(&gpu, &logits)?;
        let mut o1 = DeviceBuffer::<u32>::zeroed(&gpu, B)?;
        let mut o2 = DeviceBuffer::<u32>::zeroed(&gpu, B)?;
        let (mut op, mut lp) = (o1.inner().cu_deviceptr(), ld.inner().cu_deviceptr());
        let mut vs = VOC as u32;
        let mut args: [*mut std::ffi::c_void; 3] = [
            &mut op as *mut _ as *mut _, &mut lp as *mut _ as *mut _, &mut vs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (B as u32, 1, 1), (256, 1, 1), 0, &stream, &mut args)? };
        ok.batched_argmax(
            &stream, o2.inner().cu_deviceptr(), B as u64,
            ld.inner().cu_deviceptr(), (B * VOC) as u64, VOC as u32, B as u32,
        )?;
        stream.synchronize()?;
        let a = o1.inner().to_host_vec(&stream)?;
        let b = o2.inner().to_host_vec(&stream)?;
        println!("argmax ptx {a:?} pure {b:?} {}", if a == b { "BIT-EXACT" } else { "DIFFERS" });
        all &= a == b;
    }

    // ---------------- embedding lookup ----------------
    {
        const VOC: usize = 64;
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_EMBED_LOOKUP_PTX)?;
        let f = ptx.get_function("batched_embed_lookup_fp16")?;
        let table = rng_f16(VOC * HIDDEN, 17);
        let tokens: Vec<u32> = vec![5, 63];
        let td = DeviceBuffer::from_slice(&gpu, &table)?;
        let tokd = DeviceBuffer::from_slice(&gpu, &tokens)?;
        let mut o1 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let mut o2 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let (mut op, mut tp, mut kp) = (o1.inner().cu_deviceptr(), td.inner().cu_deviceptr(), tokd.inner().cu_deviceptr());
        let (mut h, mut bs) = (HIDDEN as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 5] = [
            &mut op as *mut _ as *mut _, &mut tp as *mut _ as *mut _, &mut kp as *mut _ as *mut _,
            &mut h as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (bs, 1, 1), (256, 1, 1), 0, &stream, &mut args)? };
        ok.embedding_lookup(
            &stream, o2.inner().cu_deviceptr(), (B * HIDDEN) as u64,
            td.inner().cu_deviceptr(), (VOC * HIDDEN) as u64,
            tokd.inner().cu_deviceptr(), B as u64, HIDDEN as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("embedding_lookup", &o1.inner().to_host_vec(&stream)?, &o2.inner().to_host_vec(&stream)?);
    }

    // ---------------- GQA online attention ----------------
    {
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_GQA_ATTENTION_ONLINE_PTX)?;
        let f = ptx.get_function("batched_gqa_attention_online_fp16")?;
        let q = rng_f16(B * NH * HD, 18);
        let slens: Vec<u32> = vec![30, 55];
        let kcache = rng_f16(64 * NKV * HD, 19);
        let vcache = rng_f16(64 * NKV * HD, 20);
        let qd = DeviceBuffer::from_slice(&gpu, &q)?;
        let kd = DeviceBuffer::from_slice(&gpu, &kcache)?;
        let vd = DeviceBuffer::from_slice(&gpu, &vcache)?;
        let sd = DeviceBuffer::from_slice(&gpu, &slens)?;
        let ktbl_host = vec![kd.inner().cu_deviceptr(); B];
        let vtbl_host = vec![vd.inner().cu_deviceptr(); B];
        let ktbl = DeviceBuffer::from_slice(&gpu, &ktbl_host)?;
        let vtbl = DeviceBuffer::from_slice(&gpu, &vtbl_host)?;
        let mut o1 = DeviceBuffer::<u16>::zeroed(&gpu, B * NH * HD)?;
        let mut o2 = DeviceBuffer::<u16>::zeroed(&gpu, B * NH * HD)?;
        let (mut op, mut qp, mut kp, mut vp, mut sp) = (
            o1.inner().cu_deviceptr(), qd.inner().cu_deviceptr(), ktbl.inner().cu_deviceptr(),
            vtbl.inner().cu_deviceptr(), sd.inner().cu_deviceptr(),
        );
        let (mut nh, mut nkv, mut hd, mut bs, mut win) = (NH as u32, NKV as u32, HD as u32, B as u32, 0u32);
        let mut args: [*mut std::ffi::c_void; 10] = [
            &mut op as *mut _ as *mut _, &mut qp as *mut _ as *mut _, &mut kp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _, &mut sp as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
            &mut bs as *mut _ as *mut _, &mut win as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (nkv, bs, 1), (hd, 1, 1), 0, &stream, &mut args)? };
        ok.batched_gqa_attention_online(
            &stream, o2.inner().cu_deviceptr(), (B * NH * HD) as u64,
            qd.inner().cu_deviceptr(), (B * NH * HD) as u64,
            ktbl.inner().cu_deviceptr(), B as u64, vtbl.inner().cu_deviceptr(), B as u64,
            sd.inner().cu_deviceptr(), B as u64, NH as u32, NKV as u32, HD as u32, B as u32, 0,
        )?;
        stream.synchronize()?;
        all &= report("gqa_attention_online", &o1.inner().to_host_vec(&stream)?, &o2.inner().to_host_vec(&stream)?);
    }

    // ---------------- split-K attention: split, split4, combine ----------------
    {
        use oxide_infer_kernels::batched_attn::{BATCHED_GQA_ATTENTION_SPLIT4_PTX, BATCHED_GQA_ATTENTION_SPLIT_PTX};
        let q = rng_f16(B * NH * HD, 21);
        let slens: Vec<u32> = vec![300, 257];
        let kcache = rng_f16(320 * NKV * HD, 22);
        let vcache = rng_f16(320 * NKV * HD, 23);
        let qd = DeviceBuffer::from_slice(&gpu, &q)?;
        let kd = DeviceBuffer::from_slice(&gpu, &kcache)?;
        let vd = DeviceBuffer::from_slice(&gpu, &vcache)?;
        let sd = DeviceBuffer::from_slice(&gpu, &slens)?;
        let ktbl_h = vec![kd.inner().cu_deviceptr(); B];
        let vtbl_h = vec![vd.inner().cu_deviceptr(); B];
        let ktbl = DeviceBuffer::from_slice(&gpu, &ktbl_h)?;
        let vtbl = DeviceBuffer::from_slice(&gpu, &vtbl_h)?;
        let chunk = 128u32;
        let nchunks = 3u32;
        let n_slots = B * nchunks as usize * NH;
        for (tag, use4) in [("split", false), ("split4", true)] {
            let ptx_src = if use4 { BATCHED_GQA_ATTENTION_SPLIT4_PTX } else { BATCHED_GQA_ATTENTION_SPLIT_PTX };
            let entry = if use4 { "batched_gqa_attention_split4_fp16" } else { "batched_gqa_attention_split_fp16" };
            let ptx = PtxModule::load_from_ptx(&gpu, ptx_src)?;
            let f = ptx.get_function(entry)?;
            let mut acc1 = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * HD)?;
            let mut st1 = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * 2)?;
            let mut acc2 = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * HD)?;
            let mut st2 = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * 2)?;
            let (mut qp, mut kp, mut vp, mut sp) = (
                qd.inner().cu_deviceptr(), ktbl.inner().cu_deviceptr(),
                vtbl.inner().cu_deviceptr(), sd.inner().cu_deviceptr(),
            );
            let (mut ap, mut stp) = (acc1.inner().cu_deviceptr(), st1.inner().cu_deviceptr());
            let (mut nq, mut nkv, mut hd, mut bs, mut win) = (NH as u32, NKV as u32, HD as u32, B as u32, 0u32);
            let (mut ck, mut nch) = (chunk, nchunks);
            let mut args: [*mut std::ffi::c_void; 13] = [
                &mut qp as *mut _ as *mut _, &mut kp as *mut _ as *mut _, &mut vp as *mut _ as *mut _,
                &mut sp as *mut _ as *mut _, &mut ap as *mut _ as *mut _, &mut stp as *mut _ as *mut _,
                &mut nq as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut bs as *mut _ as *mut _, &mut win as *mut _ as *mut _, &mut ck as *mut _ as *mut _,
                &mut nch as *mut _ as *mut _,
            ];
            unsafe { cuda_core::launch_kernel_on_stream(&f, (nkv, bs, nch), (hd, 1, 1), 0, &stream, &mut args)? };
            if use4 {
                ok.batched_gqa_attention_split4(
                    &stream, qd.inner().cu_deviceptr(), (B * NH * HD) as u64,
                    ktbl.inner().cu_deviceptr(), B as u64, vtbl.inner().cu_deviceptr(), B as u64,
                    sd.inner().cu_deviceptr(), B as u64,
                    acc2.inner().cu_deviceptr(), (n_slots * HD) as u64,
                    st2.inner().cu_deviceptr(), (n_slots * 2) as u64,
                    NH as u32, NKV as u32, HD as u32, B as u32, 0, chunk, nchunks,
                )?;
            } else {
                ok.batched_gqa_attention_split(
                    &stream, qd.inner().cu_deviceptr(), (B * NH * HD) as u64,
                    ktbl.inner().cu_deviceptr(), B as u64, vtbl.inner().cu_deviceptr(), B as u64,
                    sd.inner().cu_deviceptr(), B as u64,
                    acc2.inner().cu_deviceptr(), (n_slots * HD) as u64,
                    st2.inner().cu_deviceptr(), (n_slots * 2) as u64,
                    NH as u32, NKV as u32, HD as u32, B as u32, 0, chunk, nchunks,
                )?;
            }
            stream.synchronize()?;
            all &= report_f32(&format!("gqa_{tag}_acc"), &acc1.inner().to_host_vec(&stream)?, &acc2.inner().to_host_vec(&stream)?);
            all &= report_f32(&format!("gqa_{tag}_stats"), &st1.inner().to_host_vec(&stream)?, &st2.inner().to_host_vec(&stream)?);
        }

        // combine on the PTX split partials
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_GQA_ATTENTION_SPLIT_PTX)?;
        let f = ptx.get_function("batched_gqa_attn_combine_fp16")?;
        let mut acc = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * HD)?;
        let mut st = DeviceBuffer::<f32>::zeroed(&gpu, n_slots * 2)?;
        let mut ctx1 = DeviceBuffer::<u16>::zeroed(&gpu, B * NH * HD)?;
        let mut ctx2 = DeviceBuffer::<u16>::zeroed(&gpu, B * NH * HD)?;
        let (mut cp, mut ap, mut stp, mut nq, mut hd, mut bs, mut nch) = (
            ctx1.inner().cu_deviceptr(), acc.inner().cu_deviceptr(), st.inner().cu_deviceptr(),
            NH as u32, HD as u32, B as u32, nchunks,
        );
        let mut args_c: [*mut std::ffi::c_void; 7] = [
            &mut cp as *mut _ as *mut _, &mut ap as *mut _ as *mut _, &mut stp as *mut _ as *mut _,
            &mut nq as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut bs as *mut _ as *mut _,
            &mut nch as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (nq, bs, 1), (32, 1, 1), 0, &stream, &mut args_c)? };
        ok.batched_gqa_attn_combine(
            &stream, ctx2.inner().cu_deviceptr(), (B * NH * HD) as u64,
            acc.inner().cu_deviceptr(), (n_slots * HD) as u64,
            st.inner().cu_deviceptr(), (n_slots * 2) as u64,
            NH as u32, HD as u32, B as u32, nchunks,
        )?;
        stream.synchronize()?;
        all &= report("gqa_combine", &ctx1.inner().to_host_vec(&stream)?, &ctx2.inner().to_host_vec(&stream)?);
    }

    // ---------------- causal conv1d gating ----------------
    {
        use oxide_infer_kernels::batched_attn::BATCHED_CONV_PTR_PTX;
        let ptx = PtxModule::load_from_ptx(&gpu, BATCHED_CONV_PTR_PTX)?;
        let f = ptx.get_function("batched_fused_causal_conv1d_gating_ptr_fp16")?;
        const KLEN: usize = 7;
        let bcx = rng_f16(B * 3 * HIDDEN, 31);
        let cw = rng_f16(HIDDEN * KLEN, 32);
        let st_len = B * HIDDEN * (KLEN - 1);
        let mut st = DeviceBuffer::<u16>::zeroed(&gpu, st_len)?;
        let mut st2 = DeviceBuffer::<u16>::zeroed(&gpu, st_len)?;
        // identical initial state for both runs
        let st_host = rng_f16(st_len, 33);
        st.copy_from_slice(&gpu, &st_host)?;
        st2.copy_from_slice(&gpu, &st_host)?;
        // one disjoint state row per batch element (shared pointers would race)
        let stride = HIDDEN * (KLEN - 1);
        let base = st.inner().cu_deviceptr();
        let base2 = st2.inner().cu_deviceptr();
        let ptrs_h: Vec<u64> = (0..B).map(|i| base + (i * stride * 2) as u64).collect();
        let ptrs2_h: Vec<u64> = (0..B).map(|i| base2 + (i * stride * 2) as u64).collect();
        let ptrs = DeviceBuffer::from_slice(&gpu, &ptrs_h)?;
        let ptrs2 = DeviceBuffer::from_slice(&gpu, &ptrs2_h)?;
        let bx = DeviceBuffer::from_slice(&gpu, &bcx)?;
        let cwd = DeviceBuffer::from_slice(&gpu, &cw)?;
        let mut y1 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let mut y2 = DeviceBuffer::<u16>::zeroed(&gpu, B * HIDDEN)?;
        let (mut yp, mut pp, mut bp, mut wp) = (
            y1.inner().cu_deviceptr(), ptrs.inner().cu_deviceptr(),
            bx.inner().cu_deviceptr(), cwd.inner().cu_deviceptr(),
        );
        let (mut h, mut kl, mut bs) = (HIDDEN as u32, KLEN as u32, B as u32);
        let mut args: [*mut std::ffi::c_void; 7] = [
            &mut yp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut bp as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _, &mut h as *mut _ as *mut _, &mut kl as *mut _ as *mut _,
            &mut bs as *mut _ as *mut _,
        ];
        unsafe { cuda_core::launch_kernel_on_stream(&f, (16, bs, 1), (128, 1, 1), 0, &stream, &mut args)? };
        ok.batched_causal_conv_gating(
            &stream, y2.inner().cu_deviceptr(), (B * HIDDEN) as u64,
            ptrs2.inner().cu_deviceptr(), B as u64,
            bx.inner().cu_deviceptr(), (B * 3 * HIDDEN) as u64,
            cwd.inner().cu_deviceptr(), (HIDDEN * KLEN) as u64,
            HIDDEN as u32, KLEN as u32, B as u32,
        )?;
        stream.synchronize()?;
        all &= report("conv1d_gating", &y1.inner().to_host_vec(&stream)?, &y2.inner().to_host_vec(&stream)?);
    }

    println!("\n{}", if all { "ALL KERNELS BIT-EXACT" } else { "SOME KERNELS DIFFER" });
    Ok(())
}
