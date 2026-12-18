#![forbid(unsafe_code)]

//! Live hardware scrubbing benchmark (`soundkit-video-hw`) testing Apple Silicon
//! VideoToolbox (on macOS) or Windows D3D11VA (on Windows) combined with
//! `Mp4FastIndex` O(log N) seeks and `SeekPrerollFilter` non-ref dropping.

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_video_hw::{HwScrubSession, HwSessionConfig};
use std::env;
use std::fs::File;

#[cfg(target_os = "macos")]
use soundkit_video_hw::VideoToolboxBackend as ActiveHwBackend;
#[cfg(target_os = "windows")]
use soundkit_video_hw::D3D11VaBackend as ActiveHwBackend;

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: hw-scrub-bench <path.mp4> <target_sec> [iters]".to_string());
    }
    let path = &args[1];
    let target_sec: f64 = args[2].parse().map_err(|_| "bad target_sec")?;
    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (path, target_sec, iters);
        return Err("hw-scrub-bench requires macOS (VideoToolbox) or Windows (D3D11VA)".to_string());
    }

    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let index = Mp4FastIndex::open(&mut file)?;
        let vs = index.first_video_track().ok_or("no video track")?;
        let cfg = HwSessionConfig::from_mp4_track(&index, vs)?;
        let mut session = HwScrubSession::<ActiveHwBackend>::open(cfg)?;

        // Warmup + verify decoded surface dimensions
        let (surf0, stats0) = session.scrub_mp4_to_seconds(&index, vs, &mut file, target_sec)?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let (surf, st) = session.scrub_mp4_to_seconds(&index, vs, &mut file, target_sec)?;
            if surf.width != surf0.width || surf.height != surf0.height {
                return Err("surface dimensions changed across scrub iterations".to_string());
            }
            times.push(st.elapsed_ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med_ms = times[times.len() / 2];
        let name = std::path::Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        println!(
            "HW-SCRUB [{}] {:28} @{:.1}s: {:6.2} ms  ({}x{} {}b {:?}, gop={}f, skipped_nonref={}, gpu_sub={})",
            stats0.backend,
            name,
            target_sec,
            med_ms,
            surf0.width,
            surf0.height,
            surf0.bit_depth,
            surf0.format,
            stats0.gop_packets_total,
            stats0.packets_skipped_nonref,
            stats0.packets_submitted_gpu,
        );
        Ok(())
    }
}
