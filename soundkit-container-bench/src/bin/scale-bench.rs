#![forbid(unsafe_code)]

use soundkit_image_ops::yuv_scale::{ColorMatrix, ScaleFilter, Yuv420Planar16, YuvScalerPlan};
use std::env;
use std::hint::black_box;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: scale-bench <4k_yuv420p10le.raw> <threads> [iters]".to_string());
    }
    let path = &args[1];
    let threads: usize = args[2].parse().map_err(|_| "bad threads")?;
    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);

    let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let (w, h) = (3840usize, 2160usize);
    let (dw, dh) = (1920usize, 1080usize);
    let y_n = w * h;
    let uv_n = (w / 2) * (h / 2);
    if raw.len() != (y_n + uv_n * 2) * 2 {
        return Err(format!("unexpected raw size {}", raw.len()));
    }
    let mut samples = vec![0u16; y_n + uv_n * 2];
    for (dst, chunk) in samples.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    let (y, rest) = samples.split_at(y_n);
    let (u, v) = rest.split_at(uv_n);
    let src = Yuv420Planar16 {
        width: w,
        height: h,
        bit_depth: 10,
        y,
        y_stride: w,
        u,
        v,
        uv_stride: w / 2,
    };

    // 1. 4K10 -> 1080p BGRA Lanczos3 (verify 0 diffs vs scalar ref!)
    let plan_lanczos = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Lanczos3).map_err(|e| e.to_string())?;
    let mut ref_bgra = vec![0u8; dw * dh * 4];
    let mut out_bgra = vec![0u8; dw * dh * 4];
    plan_lanczos
        .scale_yuv420p16_to_bgra_reference(src, ColorMatrix::Bt2020Limited, &mut ref_bgra, dw * 4)
        .map_err(|e| e.to_string())?;
    plan_lanczos
        .scale_yuv420p16_to_bgra(src, ColorMatrix::Bt2020Limited, &mut out_bgra, dw * 4, threads)
        .map_err(|e| e.to_string())?;
    let diffs = out_bgra
        .iter()
        .zip(&ref_bgra)
        .filter(|(a, b)| a != b)
        .count();

    let mut runs = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        plan_lanczos
            .scale_yuv420p16_to_bgra(src, ColorMatrix::Bt2020Limited, &mut out_bgra, dw * 4, threads)
            .map_err(|e| e.to_string())?;
        black_box(&out_bgra);
        runs.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let ms_l = median(runs);
    println!(
        "SCALE ({threads:2}T) 4K10->1080p BGRA   Lanczos3: {ms_l:6.3} ms ({:6.1} fps) diffs_vs_ref={diffs} hash={:016x}",
        1000.0 / ms_l,
        fnv64(&out_bgra)
    );

    // 2. 4K10 -> 1080p P010LE Bicubic
    let plan_bicubic = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Bicubic).map_err(|e| e.to_string())?;
    let mut p010_y = vec![0u16; dw * dh];
    let mut p010_uv = vec![0u16; dw * (dh / 2)];
    plan_bicubic
        .scale_yuv420p16_to_p010(src, &mut p010_y, dw, &mut p010_uv, dw, threads)
        .map_err(|e| e.to_string())?;
    let mut runs = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        plan_bicubic
            .scale_yuv420p16_to_p010(src, &mut p010_y, dw, &mut p010_uv, dw, threads)
            .map_err(|e| e.to_string())?;
        black_box((&p010_y, &p010_uv));
        runs.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let ms_p = median(runs);
    println!(
        "SCALE ({threads:2}T) 4K10->1080p P010LE Bicubic : {ms_p:6.3} ms ({:6.1} fps)",
        1000.0 / ms_p
    );

    // 3. 4K10 -> 1080p NV12 Bilinear
    let plan_bilinear = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Bilinear).map_err(|e| e.to_string())?;
    let mut nv12_y = vec![0u8; dw * dh];
    let mut nv12_uv = vec![0u8; dw * (dh / 2)];
    plan_bilinear
        .scale_yuv420p16_to_nv12(src, &mut nv12_y, dw, &mut nv12_uv, dw, threads)
        .map_err(|e| e.to_string())?;
    let mut runs = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        plan_bilinear
            .scale_yuv420p16_to_nv12(src, &mut nv12_y, dw, &mut nv12_uv, dw, threads)
            .map_err(|e| e.to_string())?;
        black_box((&nv12_y, &nv12_uv));
        runs.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let ms_n = median(runs);
    println!(
        "SCALE ({threads:2}T) 4K10->1080p NV12   Bilinear: {ms_n:6.3} ms ({:6.1} fps)",
        1000.0 / ms_n
    );

    Ok(())
}
