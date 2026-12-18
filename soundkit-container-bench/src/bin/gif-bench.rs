#![forbid(unsafe_code)]

use soundkit_gif::{GifDecoder, GifIndex};
use std::env;
use std::hint::black_box;
use std::time::Instant;

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_file(path: &str, threads: usize, iters: usize) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;

    // Warmup + exact FNV-64 hash over every composited BGRA frame
    let mut decoder = GifDecoder::new();
    let idx0 = GifIndex::parse(&data).map_err(|e| e.to_string())?;
    let mut hash = 14695981039346656037u64;
    let mut frames = 0usize;
    let mut total_px = 0u64;
    decoder
        .decode_all_bgra_mt(&idx0, threads, |_, canvas| {
            hash = fnv1a_update(hash, canvas);
            frames += 1;
            total_px += (idx0.width as u64) * (idx0.height as u64);
        })
        .map_err(|e| e.to_string())?;

    let mut ms_runs = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let idx = GifIndex::parse(&data).map_err(|e| e.to_string())?;
        decoder
            .decode_all_bgra_mt(&idx, threads, |_, canvas| {
                black_box(canvas);
            })
            .map_err(|e| e.to_string())?;
        ms_runs.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let med_ms = median(ms_runs);
    let mpx_s = (total_px as f64) / (med_ms * 1000.0);
    let name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    println!(
        "GIF ({threads:2}T) {name:28} {frames:3}f  {med_ms:8.3} ms  ({mpx_s:7.1} MP/s)  hash={hash:016x}"
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        return Err("usage: gif-bench <threads> <iters> <file1.gif> [file2.gif ...]".to_string());
    }
    let threads: usize = args[1].parse().map_err(|_| "bad threads")?;
    let iters: usize = args[2].parse().map_err(|_| "bad iters")?;
    for path in &args[3..] {
        bench_file(path, threads, iters)?;
    }
    Ok(())
}
