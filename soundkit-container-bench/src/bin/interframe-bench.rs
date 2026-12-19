#![forbid(unsafe_code)]

//! Pure-Rust inter-frame 4K video decode benchmark (H.264, HEVC, AV1) with
//! FNV-64 bit-exact pixel hash verification (computed outside timed rounds).

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_video::{
    length_prefixed_nals_to_annex_b, parse_av1_decoder_configuration,
    parse_avc_decoder_configuration, parse_hevc_decoder_configuration, VideoCodec, VideoDecoder,
    VideoFrame,
};
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::time::Instant;

fn fnv64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn hash_frame(mut h: u64, frame: &VideoFrame) -> u64 {
    for p in &frame.planes {
        h = fnv64_update(h, &p.data);
    }
    h
}

struct PreparedStream {
    codec: VideoCodec,
    config: Vec<u8>,
    packets: Vec<Vec<u8>>,
    annex_b_stream: Vec<u8>,
}

fn load_mp4_stream(path: &str, max_frames: usize) -> Result<PreparedStream, String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let idx = Mp4FastIndex::open(&mut file)?;
    let vs = idx.first_video_track().ok_or("no video track")?;
    let trk = &idx.tracks[vs];
    let fourcc = trk.codec_fourcc_str();
    let codec = VideoCodec::parse(&fourcc).ok_or_else(|| format!("unsupported fourcc {fourcc}"))?;

    let codec_cfg = idx.codec_config(vs).unwrap_or(&[]);
    let (config, nal_len_size) = match codec {
        VideoCodec::H264 => {
            let cfg = parse_avc_decoder_configuration(codec_cfg)?;
            (cfg.annex_b, Some(cfg.length_size))
        }
        VideoCodec::Hevc => {
            let cfg = parse_hevc_decoder_configuration(codec_cfg)?;
            (cfg.annex_b, Some(cfg.length_size))
        }
        VideoCodec::Av1 => {
            let cfg = parse_av1_decoder_configuration(codec_cfg).unwrap_or_default();
            (cfg, None)
        }
        _ => (Vec::new(), None),
    };

    let count = (trk.sample_count as usize).min(max_frames);
    let mut packets = Vec::with_capacity(count);
    let mut annex_b_stream = Vec::new();
    if codec == VideoCodec::H264 {
        annex_b_stream.extend_from_slice(&config);
    }
    for i in 0..count {
        let loc = idx
            .sample_location(vs, i as u32)
            .ok_or_else(|| format!("missing sample {i}"))?;
        file.seek(SeekFrom::Start(loc.file_offset))
            .map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; loc.size as usize];
        file.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let pkt = if let Some(ls) = nal_len_size {
            length_prefixed_nals_to_annex_b(&raw, ls)?
        } else {
            raw
        };
        if codec == VideoCodec::H264 {
            annex_b_stream.extend_from_slice(&pkt);
        }
        packets.push(pkt);
    }

    Ok(PreparedStream {
        codec,
        config,
        packets,
        annex_b_stream,
    })
}

fn run_once_with_decoder(
    dec: &mut VideoDecoder,
    stream: &PreparedStream,
    threads: usize,
    compute_hash: bool,
) -> Result<(usize, u64, f64), String> {
    dec.reset();
    let t0 = Instant::now();
    let mut hash = 14695981039346656037u64;
    let mut frames_out = 0usize;

    if stream.codec == VideoCodec::H264 && threads > 1 {
        let n = dec.decode_stream_with(&stream.annex_b_stream, |f| {
            if compute_hash {
                hash = hash_frame(hash, &f);
            }
            black_box(f);
        })?;
        frames_out = n;
    } else {
        if !stream.config.is_empty() {
            if stream.codec == VideoCodec::Av1 {
                dec.feed_av1_config_obus(&stream.config);
            }
            for f in dec.decode(&stream.config, None, None)? {
                if compute_hash {
                    hash = hash_frame(hash, &f);
                }
                frames_out += 1;
                black_box(f);
            }
        }

        for (i, pkt) in stream.packets.iter().enumerate() {
            for f in dec.decode(pkt, Some(i as i64), None)? {
                if compute_hash {
                    hash = hash_frame(hash, &f);
                }
                frames_out += 1;
                black_box(f);
            }
        }

        for f in dec.flush()? {
            if compute_hash {
                hash = hash_frame(hash, &f);
            }
            frames_out += 1;
            black_box(f);
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    Ok((frames_out, hash, dt))
}

fn write_frame_raw<W: Write>(out: &mut W, frame: &VideoFrame) -> Result<(), String> {
    let bpp = if frame.bit_depth > 8 { 2usize } else { 1usize };
    for p in &frame.planes {
        let row_bytes = p.width as usize * bpp;
        let expected_tight = row_bytes * p.height as usize;
        if p.data.len() == expected_tight {
            out.write_all(&p.data).map_err(|e| e.to_string())?;
        } else {
            let stride = p.stride as usize;
            let stride_bytes = if stride >= row_bytes {
                stride
            } else {
                stride * bpp
            };
            for y in 0..p.height as usize {
                let start = y * stride_bytes;
                out.write_all(&p.data[start..start + row_bytes])
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn dump_raw(path: &str, threads: usize, max_frames: usize) -> Result<(), String> {
    let stream = load_mp4_stream(path, max_frames)?;
    let mut dec = VideoDecoder::new(stream.codec)?.with_threads(threads);
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    let mut written = 0usize;

    if stream.codec == VideoCodec::H264 && threads > 1 {
        let mut write_err: Option<String> = None;
        dec.decode_stream_with(&stream.annex_b_stream, |f| {
            if write_err.is_none() && written < max_frames {
                if let Err(e) = write_frame_raw(&mut out, &f) {
                    write_err = Some(e);
                } else {
                    written += 1;
                }
            }
        })?;
        if let Some(e) = write_err {
            return Err(e);
        }
    } else {
        if !stream.config.is_empty() {
            if stream.codec == VideoCodec::Av1 {
                dec.feed_av1_config_obus(&stream.config);
            }
            for f in dec.decode(&stream.config, None, None)? {
                if written < max_frames {
                    write_frame_raw(&mut out, &f)?;
                    written += 1;
                }
            }
        }
        for (i, pkt) in stream.packets.iter().enumerate() {
            for f in dec.decode(pkt, Some(i as i64), None)? {
                if written < max_frames {
                    write_frame_raw(&mut out, &f)?;
                    written += 1;
                }
            }
        }
        for f in dec.flush()? {
            if written < max_frames {
                write_frame_raw(&mut out, &f)?;
                written += 1;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() == 5 && args[1] == "dump-raw" {
        let threads: usize = args[3].parse().map_err(|_| "bad threads")?;
        let max_frames: usize = args[4].parse().map_err(|_| "bad max_frames")?;
        return dump_raw(&args[2], threads, max_frames);
    }
    if args.len() < 4 {
        return Err(
            "usage: interframe-bench <path.mp4> <threads> <max_frames> [rounds] | dump-raw <path.mp4> <threads> <max_frames>".to_string(),
        );
    }
    let path = &args[1];
    let threads: usize = args[2].parse().map_err(|_| "bad threads")?;
    let max_frames: usize = args[3].parse().map_err(|_| "bad max_frames")?;
    let rounds: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);

    let stream = load_mp4_stream(path, max_frames)?;
    let mut dec = VideoDecoder::new(stream.codec)?.with_threads(threads);
    // Warmup + exact FNV-64 hash verification (excluded from timed rounds)
    let (frames_out, hash, _) = run_once_with_decoder(&mut dec, &stream, threads, true)?;

    let mut fps_runs = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let (n, _, dt) = run_once_with_decoder(&mut dec, &stream, threads, false)?;
        if n != frames_out {
            return Err(format!("frame count mismatch: {n} vs {frames_out}"));
        }
        fps_runs.push(n as f64 / dt);
    }
    fps_runs.sort_by(|a, b| a.total_cmp(b));
    let med_fps = fps_runs[fps_runs.len() / 2];
    let name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    println!(
        "INTERFRAME {:4} ({:2}T, {:3}f) {:30}: {:7.2} fps  ({:6.2} ms/f)  hash={:016x}",
        stream.codec.as_str(),
        threads,
        frames_out,
        name,
        med_fps,
        1000.0 / med_fps.max(1e-6),
        hash
    );
    Ok(())
}
