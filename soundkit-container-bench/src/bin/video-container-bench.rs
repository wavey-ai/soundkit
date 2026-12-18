#![forbid(unsafe_code)]

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_webm::MatroskaFastIndex;
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::time::Instant;

fn median_ms(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn bench_mp4_probe(path: &str, iters: usize) -> Result<(), String> {
    // Warmup
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut f)?;
    let vs = idx.first_video_track().unwrap_or(0);
    let trk = &idx.tracks[vs];
    drop(f);

    let mut rounds = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            black_box(Mp4FastIndex::open(&mut file)?);
        }
        rounds.push(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
    }
    let ms = median_ms(rounds);
    println!(
        "MP4_PROBE {path}: {ms:.4} ms ({}x{} {} samples={})",
        trk.width,
        trk.height,
        trk.codec_fourcc_str(),
        trk.sample_count
    );
    Ok(())
}

fn bench_mp4_seek(path: &str, target_sec: f64, iters: usize) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut f)?;
    let vs = idx.first_video_track().unwrap_or(0);
    let hit = idx
        .seek_keyframe_seconds(vs, target_sec)
        .ok_or_else(|| "no MP4 keyframe found".to_string())?;

    let mut rounds = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(idx.seek_keyframe_seconds(vs, target_sec));
        }
        rounds.push(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
    }
    let ms = median_ms(rounds);
    println!(
        "MP4_SEEK  {path} @{target_sec}s: {ms:.5} ms (sample={} pts={} off={} sz={})",
        hit.sample_index, hit.presentation_time, hit.file_offset, hit.size
    );
    Ok(())
}

fn bench_mkv_probe(path: &str, iters: usize) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = MatroskaFastIndex::open(&mut f)?;
    let vt = idx
        .first_video_track()
        .ok_or_else(|| "no video track".to_string())?;
    let (w, h, cid, cues) = (vt.width, vt.height, vt.codec_id.clone(), idx.cues.len());
    drop(f);

    let mut rounds = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            black_box(MatroskaFastIndex::open(&mut file)?);
        }
        rounds.push(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
    }
    let ms = median_ms(rounds);
    println!("MKV_PROBE {path}: {ms:.4} ms ({w}x{h} {cid} cues={cues})");
    Ok(())
}

fn bench_mkv_seek(path: &str, target_sec: f64, iters: usize) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = MatroskaFastIndex::open(&mut f)?;
    let vt_num = idx
        .first_video_track()
        .ok_or_else(|| "no video track".to_string())?
        .track_number;
    let hit = idx.seek_backward_seconds(&mut f, vt_num, target_sec)?;

    let mut rounds = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(idx.seek_backward_seconds(&mut f, vt_num, target_sec)?);
        }
        rounds.push(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
    }
    let ms = median_ms(rounds);
    println!(
        "MKV_SEEK  {path} @{target_sec}s: {ms:.4} ms (pts={} kf={} off={} cues={})",
        hit.timestamp_ticks,
        hit.is_keyframe,
        hit.block_offset,
        idx.cues.len()
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err(
            "usage: video-container-bench <mp4-probe|mp4-seek|mkv-probe|mkv-seek> <path> [sec] [iters]"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "mp4-probe" => bench_mp4_probe(&args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50)),
        "mp4-seek" => bench_mp4_seek(
            &args[2],
            args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20.0),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5000),
        ),
        "mkv-probe" => bench_mkv_probe(&args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50)),
        "mkv-seek" => bench_mkv_seek(
            &args[2],
            args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20.0),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50),
        ),
        other => Err(format!("unknown mode {other}")),
    }
}
