#![forbid(unsafe_code)]

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_dnx::{decode_frame_into as dnx_decode_into, decode_frame_mt as dnx_decode_mt, DnxFrame};
use soundkit_prores::{decode_frame_into, decode_frame_mt as prores_decode_mt, ProResFrame};
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::time::Instant;

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn hash_u16_plane(mut h: u64, samples: &[u16], width: usize, height: usize, stride: usize) -> u64 {
    for y in 0..height {
        let row = &samples[y * stride..y * stride + width];
        for &s in row {
            let le = s.to_le_bytes();
            h = fnv1a_update(h, &le);
        }
    }
    h
}

fn hash_prores_frame(mut h: u64, f: &ProResFrame) -> u64 {
    for p in &f.planes {
        h = hash_u16_plane(h, &p.samples, p.width as usize, p.height as usize, p.stride);
    }
    h
}

fn hash_dnx_frame(mut h: u64, f: &DnxFrame) -> u64 {
    for p in &f.planes {
        h = hash_u16_plane(h, &p.samples, p.width as usize, p.height as usize, p.stride);
    }
    h
}

fn load_mov_frames(path: &str, max_frames: usize) -> Result<Vec<Vec<u8>>, String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut file)?;
    let vs = idx
        .first_video_track()
        .ok_or_else(|| "no video track".to_string())?;
    let count = (idx.tracks[vs].sample_count as usize).min(max_frames);
    let mut frames = Vec::with_capacity(count);
    for i in 0..count {
        let loc = idx
            .sample_location(vs, i as u32)
            .ok_or_else(|| format!("missing sample {i}"))?;
        file.seek(SeekFrom::Start(loc.file_offset))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; loc.size as usize];
        file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        frames.push(buf);
    }
    Ok(frames)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn verify_against_raw(codec: &str, mov_path: &str, ref_raw_path: &str) -> Result<(), String> {
    let packets = load_mov_frames(mov_path, 1)?;
    let ref_bytes = std::fs::read(ref_raw_path).map_err(|e| e.to_string())?;
    let mut got_bytes = Vec::with_capacity(ref_bytes.len());
    match codec {
        "prores" => {
            let f = prores_decode_mt(&packets[0], 1).map_err(|e| e.to_string())?;
            for p in &f.planes {
                for y in 0..p.height as usize {
                    for &s in &p.samples[y * p.stride..y * p.stride + p.width as usize] {
                        got_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
        }
        "dnx" => {
            let f = dnx_decode_mt(&packets[0], 1).map_err(|e| e.to_string())?;
            for p in &f.planes {
                for y in 0..p.height as usize {
                    for &s in &p.samples[y * p.stride..y * p.stride + p.width as usize] {
                        got_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
        }
        other => return Err(format!("unknown codec {other}")),
    }
    if got_bytes.len() != ref_bytes.len() {
        return Err(format!("len mismatch: got {} vs ref {}", got_bytes.len(), ref_bytes.len()));
    }
    let total = got_bytes.len() / 2;
    let mut diffs = 0usize;
    let mut gt1 = 0usize;
    let mut max_diff = 0i32;
    let mut sq_err = 0.0f64;
    let mut first_mismatch: Option<(usize, u16, u16)> = None;
    let mut first_gt1: Option<(usize, u16, u16)> = None;
    for i in 0..total {
        let g = u16::from_le_bytes([got_bytes[i * 2], got_bytes[i * 2 + 1]]);
        let r = u16::from_le_bytes([ref_bytes[i * 2], ref_bytes[i * 2 + 1]]);
        let d = (i32::from(g) - i32::from(r)).abs();
        if d > 0 {
            diffs += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some((i, g, r));
            }
            if d > 1 {
                gt1 += 1;
                if first_gt1.is_none() {
                    first_gt1 = Some((i, g, r));
                }
            }
            if d > max_diff {
                max_diff = d;
            }
            sq_err += f64::from(d) * f64::from(d);
        }
    }
    let mse = sq_err / total as f64;
    println!(
        "VERIFY {codec} {mov_path}: samples={total} diffs={diffs} (>1: {gt1}) max_diff={max_diff} mse={mse:.6} first={first_mismatch:?} first_gt1={first_gt1:?}"
    );
    Ok(())
}

fn dump_raw(codec: &str, mov_path: &str, max_frames: usize, threads: usize) -> Result<(), String> {
    let packets = load_mov_frames(mov_path, max_frames)?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    let mut row_buf = Vec::new();
    match codec {
        "prores" => {
            let mut reusable = prores_decode_mt(&packets[0], threads).map_err(|e| e.to_string())?;
            for pkt in &packets {
                decode_frame_into(pkt, &mut reusable, threads).map_err(|e| e.to_string())?;
                for p in &reusable.planes {
                    let w = p.width as usize;
                    row_buf.clear();
                    row_buf.reserve(w * 2);
                    for y in 0..p.height as usize {
                        row_buf.clear();
                        for &s in &p.samples[y * p.stride..y * p.stride + w] {
                            row_buf.extend_from_slice(&s.to_le_bytes());
                        }
                        out.write_all(&row_buf).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        "dnx" => {
            for pkt in &packets {
                let f = dnx_decode_mt(pkt, threads).map_err(|e| e.to_string())?;
                for p in &f.planes {
                    let w = p.width as usize;
                    row_buf.clear();
                    row_buf.reserve(w * 2);
                    for y in 0..p.height as usize {
                        row_buf.clear();
                        for &s in &p.samples[y * p.stride..y * p.stride + w] {
                            row_buf.extend_from_slice(&s.to_le_bytes());
                        }
                        out.write_all(&row_buf).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        other => return Err(format!("unknown codec {other}")),
    }
    out.flush().map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() == 5 && args[1] == "verify" {
        return verify_against_raw(&args[2], &args[3], &args[4]);
    }
    if (args.len() == 5 || args.len() == 6) && args[1] == "dump-raw" {
        let max_frames: usize = args[4].parse().map_err(|_| "bad max_frames")?;
        let threads: usize = args
            .get(5)
            .map(|s| s.parse().map_err(|_| "bad threads"))
            .transpose()?
            .unwrap_or(1);
        return dump_raw(&args[2], &args[3], max_frames, threads);
    }
    if args.len() < 5 {
        return Err(
            "usage: mezzanine-bench <prores|dnx> <path.mov> <threads> <max_frames> | dump-raw <prores|dnx> <path.mov> <max_frames> [threads] | verify <prores|dnx> <path.mov> <ref.raw>".to_string(),
        );
    }
    let codec = &args[1];
    let path = &args[2];
    let threads: usize = args[3].parse().map_err(|_| "bad threads")?;
    let max_frames: usize = args[4].parse().map_err(|_| "bad max_frames")?;
    let packets = load_mov_frames(path, max_frames)?;

    let mut hash = 14695981039346656037u64;
    match codec.as_str() {
        "prores" => {
            // Warmup & hash first 16 frames (matches bench_linux_e2e.c!)
            let mut reusable = prores_decode_mt(&packets[0], threads).map_err(|e| e.to_string())?;
            for (i, pkt) in packets.iter().enumerate() {
                decode_frame_into(pkt, &mut reusable, threads).map_err(|e| e.to_string())?;
                if i < 16 {
                    hash = hash_prores_frame(hash, &reusable);
                }
            }
            let mut fps_vals = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                for pkt in &packets {
                    decode_frame_into(pkt, &mut reusable, threads).map_err(|e| e.to_string())?;
                    black_box(&reusable);
                }
                let dt = t0.elapsed().as_secs_f64();
                fps_vals.push(packets.len() as f64 / dt);
            }
            let fps = median(fps_vals);
            let f0 = prores_decode_mt(&packets[0], 1).map_err(|e| e.to_string())?;
            println!(
                "PRORES ({threads}T, {}f) {path}: {fps:.2} fps hash={hash:016x} ({}x{} {}b) first8={:?}",
                packets.len(),
                reusable.width,
                reusable.height,
                reusable.bit_depth,
                &f0.planes[0].samples[..8]
            );
        }
        "dnx" => {
            let mut reusable = dnx_decode_mt(&packets[0], threads).map_err(|e| e.to_string())?;
            for (i, pkt) in packets.iter().enumerate() {
                dnx_decode_into(pkt, &mut reusable, threads).map_err(|e| e.to_string())?;
                if i < 16 {
                    hash = hash_dnx_frame(hash, &reusable);
                }
            }
            let mut fps_vals = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                for pkt in &packets {
                    dnx_decode_into(pkt, &mut reusable, threads).map_err(|e| e.to_string())?;
                    black_box(&reusable);
                }
                let dt = t0.elapsed().as_secs_f64();
                fps_vals.push(packets.len() as f64 / dt);
            }
            let fps = median(fps_vals);
            let f0 = dnx_decode_mt(&packets[0], 1).map_err(|e| e.to_string())?;
            println!(
                "DNX    ({threads}T, {}f) {path}: {fps:.2} fps hash={hash:016x} ({}x{} {}b) first8={:?}",
                packets.len(),
                reusable.width,
                reusable.height,
                reusable.bit_depth,
                &f0.planes[0].samples[..8]
            );
        }
        other => return Err(format!("unknown codec {other}")),
    }
    Ok(())
}
