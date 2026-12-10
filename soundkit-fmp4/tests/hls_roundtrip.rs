use soundkit_fmp4::hls::{AudioRendition, HlsPackOptions, Mp4HlsPlan};
use std::fs::{self, File};
use std::path::PathBuf;
use std::process::Command;

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn verify_roundtrip(tag: &str, extra_video_args: &[&str]) {
    if !ffmpeg_available() {
        eprintln!("skipping ffmpeg HLS verification (ffmpeg not installed)");
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "soundkit-fmp4-hls-{tag}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(tmp_dir.join("video")).expect("create video dir");
    fs::create_dir_all(tmp_dir.join("audio")).expect("create audio dir");

    let src_mp4 = tmp_dir.join("source.mp4");
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=duration=6:size=640x360:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=6",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "50",
        "-keyint_min",
        "50",
        "-sc_threshold",
        "0",
    ]);
    cmd.args(extra_video_args);
    cmd.args(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]);
    cmd.arg(&src_mp4);

    let status = cmd.status().expect("run ffmpeg source generator");
    assert!(status.success(), "ffmpeg failed to create source mp4 for {tag}");

    let mut reader = File::open(&src_mp4).expect("open source mp4");
    let plan = Mp4HlsPlan::from_reader(
        &mut reader,
        HlsPackOptions {
            target_segment_secs: 2.0,
        },
    )
    .expect("plan from reader");

    assert_eq!(plan.video_width(), 640);
    assert_eq!(plan.video_height(), 360);
    assert!(plan.video_codec().starts_with("avc1."));
    assert_eq!(plan.audio_codec(), Some("mp4a.40.2"));
    assert_eq!(plan.video_segments().len(), 3, "expected 3x 2s keyframe segments");
    assert_eq!(plan.audio_segments().len(), 3, "expected 3 aligned audio segments");

    // Write CMAF init + media segments for video
    fs::write(tmp_dir.join("video/init.mp4"), plan.video_init_segment()).expect("write video init");
    for seg in plan.video_segments() {
        let payload = Mp4HlsPlan::read_segment_payload(&mut reader, seg).expect("read video spans");
        let m4s = plan
            .build_video_segment(seg.index as usize, &payload)
            .expect("build video m4s");
        let seg_path = tmp_dir.join(format!("video/seg_{:05}.m4s", seg.index));
        fs::write(&seg_path, m4s).expect("write video m4s");
    }
    fs::write(
        tmp_dir.join("video/index.m3u8"),
        plan.render_video_playlist("init.mp4", "seg_"),
    )
    .expect("write video playlist");

    // Write CMAF init + media segments for audio
    fs::write(
        tmp_dir.join("audio/init.mp4"),
        plan.audio_init_segment().expect("audio init"),
    )
    .expect("write audio init");
    for seg in plan.audio_segments() {
        let payload = Mp4HlsPlan::read_segment_payload(&mut reader, seg).expect("read audio spans");
        let m4s = plan
            .build_audio_segment(seg.index as usize, &payload)
            .expect("build audio m4s");
        let seg_path = tmp_dir.join(format!("audio/seg_{:05}.m4s", seg.index));
        fs::write(&seg_path, m4s).expect("write audio m4s");
    }
    fs::write(
        tmp_dir.join("audio/index.m3u8"),
        plan.render_audio_playlist("init.mp4", "seg_")
            .expect("audio playlist"),
    )
    .expect("write audio playlist");

    let master_path: PathBuf = tmp_dir.join("master.m3u8");
    let master_m3u8 = plan.render_master_playlist(
        "video/index.m3u8",
        &[AudioRendition {
            name: "Original".to_string(),
            uri: "audio/index.m3u8".to_string(),
            language: Some("en".to_string()),
            default: true,
            autoselect: true,
        }],
    );
    fs::write(&master_path, master_m3u8).expect("write master playlist");

    // 1. Validate master HLS playlist with ffprobe
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-allowed_extensions",
            "ALL",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&master_path)
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed on {tag}: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe_stdout = String::from_utf8_lossy(&probe.stdout);
    assert!(probe_stdout.contains("codec_name=h264"), "missing h264 stream: {probe_stdout}");
    assert!(probe_stdout.contains("codec_name=aac"), "missing aac stream: {probe_stdout}");
    assert!(probe_stdout.contains("width=640"), "wrong width: {probe_stdout}");
    assert!(probe_stdout.contains("height=360"), "wrong height: {probe_stdout}");

    // 2. Full decode of the generated fMP4 HLS stream through ffmpeg (catches any timestamp/trun/mdat errors!)
    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-allowed_extensions", "ALL", "-i"])
        .arg(&master_path)
        .args(["-f", "null", "-"])
        .output()
        .expect("run ffmpeg decode check");
    assert!(
        decode.status.success(),
        "ffmpeg full decode failed on {tag}: {}",
        String::from_utf8_lossy(&decode.stderr)
    );
    let stderr = String::from_utf8_lossy(&decode.stderr);
    assert!(
        stderr.trim().is_empty(),
        "ffmpeg emitted warnings/errors decoding {tag}: {stderr}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn roundtrip_broadcast_zero_bframes_hls_with_ffmpeg() {
    verify_roundtrip("zero-bframes", &["-bf", "0"]);
}

#[test]
fn roundtrip_bframes_ctts_hls_with_ffmpeg() {
    verify_roundtrip("with-bframes", &["-bf", "2"]);
}
