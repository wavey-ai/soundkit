#![forbid(unsafe_code)]

//! End-to-end zero-unsafe pure-Rust 4K seek, preroll non-ref skip, decode,
//! and 1080p Lanczos3 BGRA thumbnail extraction benchmark.

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_image_ops::yuv_scale::{
    ColorMatrix, ScaleFilter, YuvChroma, YuvPlanar16, YuvScalerPlan,
};
use soundkit_video::{
    ChromaSampling, SeekFrameDisposition, SeekPrerollFilter, VideoCodec, VideoDecoder,
};
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_thumbnail_e2e(path: &str, codec: VideoCodec, threads: usize) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut file)?;
    let vs = idx.first_video_track().ok_or("no video track")?;
    let mid_sample = idx.tracks[vs].sample_count / 2;
    let loc = idx
        .sample_location(vs, mid_sample)
        .ok_or("missing mid sample")?;
    let mut pkt = vec![0u8; loc.size as usize];
    file.seek(SeekFrom::Start(loc.file_offset))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut pkt).map_err(|e| e.to_string())?;

    let mut dec = VideoDecoder::new(codec)?.with_threads(threads);
    let first = dec.decode(&pkt, None, None)?;
    let f0 = first.first().ok_or("no decoded frame")?;
    let (w, h) = (f0.width as usize, f0.height as usize);
    let (dw, dh) = (w / 2, h / 2);
    let plan = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Lanczos3).map_err(|e| e.to_string())?;
    let mut bgra = vec![0u8; dw * dh * 4];

    let mut runs = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        // Full cold open + O(log N) seek + read packet + decode + Lanczos3 4K->1080p BGRA!
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let index = Mp4FastIndex::open(&mut f)?;
        let loc = index
            .sample_location(vs, mid_sample)
            .ok_or("missing sample")?;
        let mut buf = vec![0u8; loc.size as usize];
        f.seek(SeekFrom::Start(loc.file_offset))
            .map_err(|e| e.to_string())?;
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        let frames = dec.decode(&buf, None, None)?;
        let fr = &frames[0];
        let to_u16 = |bytes: &[u8]| -> Vec<u16> {
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let y16 = to_u16(&fr.planes[0].data);
        let u16p = to_u16(&fr.planes[1].data);
        let v16p = to_u16(&fr.planes[2].data);
        let chroma = match fr.chroma_sampling {
            ChromaSampling::Cs420 | ChromaSampling::Monochrome => YuvChroma::Yuv420,
            ChromaSampling::Cs422 => YuvChroma::Yuv422,
            ChromaSampling::Cs444 => YuvChroma::Yuv444,
        };
        let src = YuvPlanar16 {
            width: fr.width as usize,
            height: fr.height as usize,
            bit_depth: fr.bit_depth,
            chroma,
            y: &y16,
            y_stride: fr.planes[0].stride as usize,
            u: &u16p,
            v: &v16p,
            uv_stride: fr.planes[1].stride as usize,
        };
        plan.scale_yuv_planar16_to_bgra(src, ColorMatrix::Bt709Limited, &mut bgra, dw * 4, threads)
            .map_err(|e| e.to_string())?;
        black_box(&bgra);
        runs.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    println!(
        "E2E-THUMB ({threads:2}T) {name:28} ({w}x{h}->{dw}x{dh} BGRA Lanczos3): {:6.2} ms",
        median(runs)
    );
    Ok(())
}

fn inspect_seek_preroll(path: &str, codec: VideoCodec) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut file)?;
    let vs = idx.first_video_track().ok_or("no video track")?;
    let track = &idx.tracks[vs];
    let kf_loc = idx
        .seek_keyframe_seconds(vs, 20.0)
        .ok_or("no keyframe at 20s")?;
    let kf = kf_loc.sample_index;
    // Simulate seeking 25 frames into the GOP (`kf .. kf + 25`)
    let target_sample = (kf + 25).min(track.sample_count);
    let mut filter = SeekPrerollFilter::new();
    let mut total = 0usize;
    let mut keys = 0usize;
    let mut refs = 0usize;
    let mut droppable = 0usize;

    for s in kf..target_sample {
        let Some(loc) = idx.sample_location(vs, s) else {
            break;
        };
        let mut raw = vec![0u8; loc.size as usize];
        file.seek(SeekFrom::Start(loc.file_offset))
            .map_err(|e| e.to_string())?;
        file.read_exact(&mut raw).map_err(|e| e.to_string())?;
        // Convert 4-byte length-prefixed MP4 NALs to Annex-B start codes for classifier
        let mut annex = Vec::with_capacity(raw.len());
        let mut p = 0usize;
        while p + 4 <= raw.len() {
            let nlen = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
            p += 4;
            if p + nlen > raw.len() {
                break;
            }
            annex.extend_from_slice(&[0, 0, 0, 1]);
            annex.extend_from_slice(&raw[p..p + nlen]);
            p += nlen;
        }
        match filter.classify(codec, &annex) {
            SeekFrameDisposition::KeyFrame => keys += 1,
            SeekFrameDisposition::Reference => refs += 1,
            SeekFrameDisposition::DroppableNonRef => droppable += 1,
        }
        total += 1;
    }
    let name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    let pct = if total > 0 {
        (droppable as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "SEEK-PREROLL {name:28} @20s (kf={kf}..target={target_sample}, {total}f): key={keys} ref={refs} skipped_nonref={droppable} ({pct:.1}% skipped)"
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: e2e-seek-bench <corpus_dir> <threads>".to_string());
    }
    let dir = &args[1];
    let threads: usize = args[2].parse().map_err(|_| "bad threads")?;

    bench_thumbnail_e2e(
        &format!("{dir}/real_4k_prores_422hq.mov"),
        VideoCodec::ProRes,
        threads,
    )?;
    bench_thumbnail_e2e(
        &format!("{dir}/real_4k_prores_4444.mov"),
        VideoCodec::ProRes,
        threads,
    )?;
    bench_thumbnail_e2e(
        &format!("{dir}/real_4k_dnxhr_hqx10.mov"),
        VideoCodec::DnxHd,
        threads,
    )?;
    inspect_seek_preroll(&format!("{dir}/jf_4k_avc_40m.mp4"), VideoCodec::H264)?;
    inspect_seek_preroll(&format!("{dir}/jf_4k_hevc_hdr10_40m.mp4"), VideoCodec::Hevc)?;
    Ok(())
}
