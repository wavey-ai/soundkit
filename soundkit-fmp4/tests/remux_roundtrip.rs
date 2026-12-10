use soundkit_fmp4::remux::{
    parse_wav_info, read_moov_box, Mp4AudioRemuxPlan, PcmSampleFormat, RemuxContainer,
    ReplacementAudio,
};
use std::fs::File;
use std::io::Cursor;
use std::process::Command;

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn remux_lossless_24bit_pcm_mov_roundtrip_ffmpeg() {
    if !has_ffmpeg() {
        eprintln!("skipping ffmpeg remux test: ffmpeg not installed");
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("sk-remux-pcm-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let src_mp4 = tmp_dir.join("src.mp4");
    let src_wav = tmp_dir.join("master24.wav");
    let out_mov = tmp_dir.join("out.mov");

    // 1. Generate a 2s 25fps H.264 video with B-frames + original AAC
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
        ])
        .arg(&src_mp4)
        .status()
        .expect("run ffmpeg src");
    assert!(st.success(), "ffmpeg src generation failed");

    // 2. Generate a 2s stereo 24-bit / 48 kHz mastered WAV (880 Hz)
    let st2 = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=2",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
        ])
        .arg(&src_wav)
        .status()
        .expect("run ffmpeg wav");
    assert!(st2.success(), "ffmpeg wav generation failed");

    let wav_bytes = std::fs::read(&src_wav).expect("read wav");
    let wav_info = parse_wav_info(&wav_bytes).expect("parse wav");
    assert_eq!(wav_info.format, PcmSampleFormat::Int24Le);
    assert_eq!(wav_info.sample_rate, 48000);
    assert_eq!(wav_info.channels, 2);
    assert_eq!(wav_info.total_frames, 96000);

    // 3. Remux with zero video re-encoding using soundkit-fmp4::remux
    let mut src_file = File::open(&src_mp4).expect("open src");
    let moov = read_moov_box(&mut src_file).expect("read moov");
    let plan = Mp4AudioRemuxPlan::from_moov(
        &moov,
        ReplacementAudio::Pcm {
            format: wav_info.format,
            sample_rate: wav_info.sample_rate,
            channels: wav_info.channels,
            total_frames: wav_info.total_frames,
        },
    )
    .expect("build remux plan");

    assert_eq!(plan.container(), RemuxContainer::Mov);
    assert_eq!(plan.video_width(), 640);
    assert_eq!(plan.video_height(), 360);
    assert_eq!(plan.video_sample_count(), 50);

    let pcm_slice = &wav_bytes[wav_info.data_offset..wav_info.data_offset + wav_info.data_bytes];
    let mut out_file = File::create(&out_mov).expect("create out mov");
    plan.write_remuxed(&mut src_file, pcm_slice, &mut out_file)
        .expect("write remuxed mov");
    drop(out_file);

    // 4. Verify with ffprobe: H.264 video (50 frames) + pcm_s24le audio (48000 Hz, 2 ch)
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels,nb_frames",
            "-of",
            "compact",
        ])
        .arg(&out_mov)
        .output()
        .expect("run ffprobe");
    assert!(probe.status.success(), "ffprobe failed");
    let probe_out = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probe_out.contains("codec_name=h264") && probe_out.contains("width=640") && probe_out.contains("height=360"),
        "unexpected video stream: {probe_out}"
    );
    assert!(
        probe_out.contains("codec_name=pcm_s24le")
            && probe_out.contains("sample_rate=48000")
            && probe_out.contains("channels=2"),
        "unexpected audio stream: {probe_out}"
    );

    // 5. Full bitstream decode verification with ffmpeg (0 errors!)
    let dec = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&out_mov)
        .args(["-f", "null", "-"])
        .output()
        .expect("run ffmpeg decode check");
    assert!(
        dec.status.success() && dec.stderr.is_empty(),
        "ffmpeg decode reported errors: {}",
        String::from_utf8_lossy(&dec.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn remux_aac_mp4_roundtrip_ffmpeg() {
    if !has_ffmpeg() {
        return;
    }
    let tmp_dir = std::env::temp_dir().join(format!("sk-remux-aac-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let src_mp4 = tmp_dir.join("src.mp4");
    let out_mp4 = tmp_dir.join("out.mp4");

    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ac",
            "2",
        ])
        .arg(&src_mp4)
        .status()
        .expect("run ffmpeg");
    assert!(st.success());

    // Build a valid minimal AAC-LC 48kHz stereo AudioSpecificConfig ([0x11, 0x90])
    // and feed 2 seconds of silent AAC raw frames (just to validate mp4a/esds container structure)
    let raw_bytes = std::fs::read(&src_mp4).expect("read src");
    let mut cur = Cursor::new(&raw_bytes);
    let moov = read_moov_box(&mut cur).expect("read moov");

    // Minimal valid AAC-LC stereo silent frame (FIL + END = 7 bytes: 0x21 0x10 0x04 0x60 0x8c 0x1c)
    let silent_aac_frame: [u8; 6] = [0x21, 0x10, 0x04, 0x60, 0x8c, 0x1c];
    let n_frames = 94usize; // ~2.0s at 1024/48000
    let mut payload = Vec::with_capacity(n_frames * silent_aac_frame.len());
    let mut sizes = Vec::with_capacity(n_frames);
    let mut durs = Vec::with_capacity(n_frames);
    for _ in 0..n_frames {
        payload.extend_from_slice(&silent_aac_frame);
        sizes.push(silent_aac_frame.len() as u32);
        durs.push(1024u32);
    }

    let plan = Mp4AudioRemuxPlan::from_moov(
        &moov,
        ReplacementAudio::Aac {
            sample_rate: 48000,
            channels: 2,
            audio_specific_config: vec![0x11, 0x90],
            sample_sizes: sizes,
            sample_durations: durs,
        },
    )
    .expect("build aac remux plan");

    assert_eq!(plan.container(), RemuxContainer::Mp4);

    let mut out_file = File::create(&out_mp4).expect("create out mp4");
    plan.write_remuxed(&mut cur, &payload, &mut out_file)
        .expect("write remuxed mp4");
    drop(out_file);

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "compact",
        ])
        .arg(&out_mp4)
        .output()
        .expect("run ffprobe");
    assert!(probe.status.success());
    let probe_out = String::from_utf8_lossy(&probe.stdout);
    assert!(
        probe_out.contains("codec_name=h264") && probe_out.contains("codec_name=aac"),
        "unexpected mp4 streams: {probe_out}"
    );

    let dec = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&out_mp4)
        .args(["-f", "null", "-"])
        .output()
        .expect("run ffmpeg decode");
    assert!(
        dec.status.success() && dec.stderr.is_empty(),
        "ffmpeg decode errors: {}",
        String::from_utf8_lossy(&dec.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
