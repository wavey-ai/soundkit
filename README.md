# soundkit

[![CI](https://github.com/wavey-ai/soundkit/actions/workflows/ci.yml/badge.svg)](https://github.com/wavey-ai/soundkit/actions/workflows/ci.yml)

A pure-Rust, streaming-first media engine for **audio, video, containers, images, and camera RAW** — compiling identically to **native ARM64, x86-64, and standalone WebAssembly** (`wasm32-unknown-unknown`) under MIT license, with `#![forbid(unsafe_code)]` across its owned media stack and zero required C/C++ codec dependencies.

---

## Why SoundKit: Pipelines & Streaming Innovation

Most media libraries treat streaming, random-access seeking, and browser WebAssembly as afterthoughts bolted onto file-oriented C libraries. SoundKit designs every container, decoder, and transform around four pipeline principles:

1. **True incremental streaming across all codecs (`DecodePipeline`)**
   Feed arbitrary byte chunks from network sockets, browser `ReadableStream`s, or disk into a ring-buffered worker thread and pull decoded PCM **before EOF** — across WAV/RF64, FLAC, MP3, AAC-LC, Opus (raw/Ogg/WebM), Vorbis, Speex, AIFF, AC-3, and speech codecs. Auto-detection buffers at most **64 KiB**, browser push chunks cap at **4 MiB**, and malformed lengths fail *before* allocation.
2. **Zero-copy ranged seeking & instant container opens (`Mp4FastIndex`, `MatroskaFastIndex`, `soundkit-stream`)**
   Instead of scanning or buffering multi-gigabyte media payloads, SoundKit parses only the `moov` box or `SeekHead`/`Cues` (falling back to interpolated EBML byte-offset bisection on cue-less MKVs) and resolves keyframe seeks in **`O(log N)`** time. Browser `File`/`Blob` adapters read only the requested byte ranges, so multi-gigabyte `mdat` and `data` extents never cross the WASM boundary. For stored audio, `soundkit-stream` v2 pairs Opus/FLAC frame streams with a sidecar byte-offset index for direct range-seek playback without persistent PCM copies.
3. **Seek-aware video pipelines & hardware scrubbing (`SeekPrerollFilter`, `FrameSurfacePool`, `soundkit-video-hw`)**
   During random-access seeks, `SeekPrerollFilter` classifies and drops non-reference B/trailing packets before decode across H.264, HEVC, VP9, AV1, and AV2, while `FrameSurfacePool` recycles frame surfaces in strict FIFO order. For interactive 4K/8K client playback, `soundkit-video-hw` pairs SoundKit's deterministic demuxing and seek preroll with direct Rust OS GPU backends (macOS VideoToolbox and pure-Rust COM Windows D3D11VA — zero C source files), while `soundkit-video` provides deterministic software decode on servers and WASM.
4. **One deterministic codebase for native & WebAssembly**
   The same Rust codec cores run on Linux servers, Apple Silicon, Windows, and browsers with identical priming, channel layout, timestamps, and bit-exact SHA-256 outputs — zero Emscripten, zero CMake, zero C memory-safety CVEs, and MIT static linking without LGPL relinking obligations.

---

## Quick Start

### 1. Streaming Audio Decode (`DecodePipeline`)

Push arbitrary chunks and drain decoded PCM incrementally before EOF:

```rust
use soundkit_decoder::{Bytes, DecodePipeline};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pipeline = DecodePipeline::spawn(); // autodetects WAV, FLAC, MP3, AAC, Ogg, WebM, AIFF, AC-3
    pipeline.send(Bytes::from(std::fs::read("audio.ogg")?))?;
    pipeline.send(Bytes::new())?; // EOF / flush

    while let Some(frame) = pipeline.try_recv() {
        let audio = frame?;
        println!(
            "{} Hz, {} ch, {} bits",
            audio.sampling_rate(),
            audio.channel_count(),
            audio.bits_per_sample()
        );
    }
    Ok(())
}
```

Explicit constructors cover headerless PCM (`spawn_raw_pcm`), telephony (`spawn_g711`, `spawn_g722`, `spawn_g726_with_rate`, `spawn_g729`, `spawn_gsm`, `spawn_amr_nb`, `spawn_speex`), and output format/resampling overrides (`spawn_with_options`).

### 2. Instant `moov`-Only MP4 Seek (`Mp4FastIndex`)

Open a multi-gigabyte 4K MP4 in microseconds without reading `mdat`, then locate the exact keyframe byte range:

```rust
use soundkit_audio_demux::Mp4FastIndex;
use std::fs::File;

let mut file = File::open("video_4k.mp4")?;
let index = Mp4FastIndex::open(&mut file)?;
let track = index.first_video_track().expect("video track");
let keyframe = index.seek_keyframe_seconds(track, 20.0).expect("sync sample");
println!("offset={} size={} pts={}", keyframe.file_offset, keyframe.size, keyframe.presentation_time);
```

Pair with `soundkit-video` (`VideoDecoder`, `SeekPrerollFilter`, `FrameSurfacePool`), `soundkit-prores`, `soundkit-dnx`, or `soundkit-image-ops::yuv_scale` (4K 10-bit HDR Lanczos3/PQ/HLG).

### 3. Standalone Pure-Rust WASM Image Codecs

`soundkit-raw` (Camera RAW), `soundkit-heif` (HEIC/HEIF), and `soundkit-avif` (AVIF encode/decode) build standalone WebAssembly packages using only Rust (`wasm32-unknown-unknown`), `wasm-bindgen`, and Node.js:

```sh
npm run build:images
npm run test:images
```

---

## Codec, Container & Image Support Matrix

All SoundKit-authored container, mezzanine, GIF, HDR scaling, AV2, HEVC, and H.264 crates enforce `#![forbid(unsafe_code)]`; `rusty_av1d` compiles as pure Rust with all C/assembly disabled (`--no-default-features`). Optional native C backends exist only where explicitly noted.

### Audio

| Format | Crate | Decode / Encode | Streaming | Pure Rust | Notes |
| --- | --- | --- | --- | --- | --- |
| Raw PCM & WAV / RF64 | `soundkit` | Decode & Encode | Yes | Yes | Incremental `WavStreamProcessor` + bounded `WavStreamEncoder` (RF64 > 4 GiB), `rubato` sinc resampling. |
| FLAC | `soundkit-flac` (`wavey-flac`) | Decode & Encode | Yes | Yes | Unified stream/packet codec; 100% bit-exact lossless; see [`soundkit-flac/README.md`](soundkit-flac/README.md). |
| Opus (raw / Ogg / WebM) | `soundkit-opus`, `soundkit-ogg-opus`, `soundkit-webm` | Decode & Encode | Yes | Yes (48 kHz CELT) | Full RFC 6716 interop for 48 kHz CELT; rejects SILK/hybrid cleanly. See [`soundkit-opus/README.md`](soundkit-opus/README.md). |
| AAC-LC (ADTS / MP4 / MKV) | `soundkit-aac` | Decode & Encode | Yes (ADTS) / Ranged (MP4) | Yes (mono/stereo AAC-LC) | Pure-Rust ISO/IEC 13818-7 / 14496-3 AAC-LC decode & encode (`AacLcEncoder` / `WasmAacEncoder`); optional native `fdk` fallback for HE-AAC/SBR/PS. See [`AAC_LC_PRODUCTION_STATUS.md`](AAC_LC_PRODUCTION_STATUS.md). |
| MP3 | `soundkit-mp3` | Decode (+ optional `mp3lame` encode) | Yes | Decode: Yes | Owned Layer III core with NEON/AVX2 synthesis (145.57 dB differential SNR vs. `minimp3`). |
| Vorbis (Ogg) | `soundkit-vorbis` | Decode | Yes | Yes | Zero-allocation steady-state packet decode + packed 1 KiB Huffman LUTs. |
| ALAC (MP4 / CAF) | `soundkit-alac` | Decode | Ranged seek | Yes | 100% byte-exact lossless 16/24-bit decode directly from ranged MP4/CAF packets. |
| AIFF / AIFF-C | `soundkit-aiff` | Decode | Yes | Yes | Incremental FORM parser (int/float PCM, A-law, u-law, IMA4). |
| AC-3 / MP2 (MPEG-TS) | `soundkit-ac3`, `soundkit-decoder` | Decode | Yes (AC-3) / EOF (TS) | Yes | Elementary AC-3 syncframes; Rust TS demux + Symphonia MP2. |
| Speech (G.711, G.722, G.726, GSM, Speex) | `soundkit-{g711,g722,g726,gsm,speex}` | Decode & Encode (G.711/G.722/GSM) | Yes | Yes | Allocation-free G.722 & `#![forbid(unsafe_code)]` GSM 06.10 / WAV-49 (bit-exact with `libgsm`). |
| Speech (AMR-NB, G.729) | `soundkit-amr`, `soundkit-g729` | Decode (& AMR encode) | Yes | No (native C FFI) | Explicit native speech paths (`opencore-amrnb`, `g729-sys`). |
| Stored Streams | `soundkit-stream`, `soundkit-stream-wasm` | Decode & Encode | Ranged seek | Yes | SoundKit v2 Opus/FLAC frame streams + sidecar byte-offset seek index. |

### Video, Containers & Images

| Format / Capability | Crate | Streaming / Seeking | Pure Rust | Notes |
| --- | --- | --- | --- | --- |
| MP4 / MOV / fMP4 / M4A / CAF / MPEG-TS / MXF | `soundkit-audio-demux` | Ranged `moov` seek / bounded chunks | `#![forbid(unsafe_code)]` | `Mp4FastIndex` `O(log N)` keyframe seek + `decode_mp4_keyframes_from_file`. |
| Matroska / WebM | `soundkit-webm` | Ranged `Cues` / cue-less bisection / chunked clusters | `#![forbid(unsafe_code)]` | `MatroskaFastIndex` interpolated byte-offset bisection on unindexed MKVs. |
| ProRes (422 Proxy–HQ, 4444/XQ) | `soundkit-prores` | Frame-parallel slice decode | `#![forbid(unsafe_code)]` | Zero external deps; 10/12-bit integer IDCT with **0 diffs (SHA-256 exact)** vs. FFmpeg 9.1. |
| DNxHD / DNxHR (HQX 10-bit, etc.) | `soundkit-dnx` | Frame-parallel row decode | `#![forbid(unsafe_code)]` | Zero external deps; **0 diffs (SHA-256 exact)** vs. FFmpeg 9.1. |
| H.264, HEVC (8/10-bit), VP9, AV1 | `soundkit-video` | Access-unit & Frame-MT decode | `#![forbid(unsafe_code)]` (HEVC/H.264/wrapper); pure Rust zero-C/asm AV1 | **100% multi-frame SHA-256 parity** vs. FFmpeg 9.1; includes `SeekPrerollFilter` & `FrameSurfacePool`. |
| AV2 (v1.0.0) | `soundkit-av2` | OBU / tile / seek preroll | `#![forbid(unsafe_code)]` | Zero-dep AOM AV2 v1.0.0 OBU/`av2C`/Sequence/Frame/Tile parser, 15-bit multisymbol EC, intra/transform kernels. |
| Hardware Scrubbing (macOS / Windows) | `soundkit-video-hw` | FIFO GPU ring + preroll skip | Rust OS backends (zero C files) | VideoToolbox (`2.43 ms` 4K10 HEVC, `4.40 ms` 4K H.264 on M4) + pure-Rust COM D3D11VA. |
| GIF | `soundkit-gif` | Parallel frame LZW decode | `#![forbid(unsafe_code)]` | Zero external deps; 16-byte cache-packed LZW; 100% bit-exact vs. Google Wuffs v0.4. |
| 8/10/12-bit HDR YUV Scaling & Tone-Mapping | `soundkit-image-ops` (`yuv_scale`) | 60 KiB L1D ring buffer, band-parallel | `#![forbid(unsafe_code)]` | Lanczos3 / Bicubic / Bilinear + PQ (ST 2084) & HLG → SDR BT.709 LUTs (`0` diffs vs. scalar Q14). |
| Camera RAW / HEIC / AVIF | [`soundkit-raw`](soundkit-raw/README.md), [`soundkit-heif`](soundkit-heif/README.md), [`soundkit-avif`](soundkit-avif/README.md) | Native & standalone WASM | Yes | 16-bit RAW (`rawler`), 8/10/12-bit HEIC (`rust_h265`), 8/10/12-bit AVIF encode/decode (`rav1e` + `rusty_av1d`). |

---

## Verified EC2 Performance vs. Upstream FFmpeg 9.1

All release binaries link zero C codec libraries (`ldd` on Linux shows only `libc.so.6` / `libgcc_s.so.1` / `libm.so.6`). Every ratio below compares **SoundKit directly against Upstream FFmpeg 9.1** (Clang 18, `--enable-libdav1d`, `-O3 -mcpu/march=native`) with in-memory packets, zero hashing inside timed loops, and **100% multi-frame SHA-256 bit-exact parity** (`>1.0×` = SoundKit faster, `<1.0×` = FFmpeg 9.1 / `libdav1d` faster).

### Dedicated Idle 16-vCPU AWS EC2 Linux (ARM64 Graviton4 & AMD64 EPYC 9R14)

All **6 / 6** 4K video outputs match `ffmpeg -f rawvideo - | sha256sum` bit-for-bit on both architectures, and **394 / 394** (ARM64) and **389 / 389** (AMD64) pure-Rust audio crate release tests pass:

| Workload (16-vCPU Dedicated Idle EC2) | ARM64 Graviton4 (`c8g.4xlarge`): FF9.1 → **SoundKit** | AMD64 EPYC 9R14 (`c7a.4xlarge`): FF9.1 → **SoundKit** |
| --- | --- | --- |
| 4K60 H.264 MP4 open/probe | `26.27 ms` → **`0.0046 ms`** (**5,710×**) | `28.77 ms` → **`0.0106 ms`** (**2,714×**) |
| Cue-less 4K60 HEVC MKV seek (`@20s`) | `8.38 ms` → **`0.1447 ms`** (**57.9×**) | `11.31 ms` → **`0.1249 ms`** (**90.6×**) |
| 4K ProRes 422 HQ 10-bit (1T / 16T) | `42.4` / `447.1 fps` → **`77.4`** / **`955.7 fps`** (**1.82× / 2.14×**) | `61.1` / `213.3 fps` → **`71.8`** / **`764.5 fps`** (**1.17× / 3.58×**) |
| 4K ProRes 4444 12-bit (1T / 16T) | `30.1` / `279.7 fps` → **`61.7`** / **`765.3 fps`** (**2.05× / 2.74×**) | `43.3` / `109.9 fps` → **`62.1`** / **`655.2 fps`** (**1.43× / 5.96×**) |
| 4K DNxHR HQX 10-bit (1T / 16T) | `33.6` / `422.2 fps` → **`47.0`** / **`618.3 fps`** (**1.40× / 1.46×**) | `52.1` / `343.6 fps` → `44.0` / **`521.9 fps`** (`0.84×` / **1.52×**) |
| 1080p 256-color GIF (24f, 1T / 16T) | `232.7 ms` (1T) → **`84.6`** / **`11.88 ms`** (**2.75× / 19.6×**, 4.19 GP/s) | `206.7 ms` (1T) → **`101.2`** / **`19.91 ms`** (**2.04× / 10.4×**, 2.50 GP/s) |
| 4K10 → 1080p BGRA Lanczos3 (1T / 16T) | `28.90 ms` (1T) → **`14.73`** / **`1.135 ms`** (**1.96× / 25.5×**, 881 fps) | `31.27 ms` (1T) → **`4.606`** / **`0.663 ms`** (**6.79× / 47.2×**, 1,508 fps) |
| 4K HEVC HDR10 10-bit (16T, 48f) | `206.9 fps` → `165.6 fps` (`0.80×`) | `103.9 fps` → **`126.7 fps`** (**1.22×**) |
| 4K AV1 8-bit (16T, 32f) | `511.5 fps` (`libdav1d`) → `205.2 fps` (`0.40×`) | `422.0 fps` (`libdav1d`) → `136.8 fps` (`0.32×`) |
| 4K H.264 High (16T, 120f) | `636.3 fps` → `159.3 fps` (`0.25×`) | `477.1 fps` → `122.1 fps` (`0.26×`) |
| Pure-Rust Audio Codecs (13 crates, 1T) | FLAC 5 ms: **`1.52 / 1.21 µs`**; Opus CELT: **`219× / 561×`** RT; MP3: **`5,792×`** RT | FLAC 5 ms: **`1.04 / 1.32 µs`**; Opus CELT: **`208× / 504×`** RT; MP3: **`7,389×`** RT |

### Latest Inter-Frame Kernel & Frame-MT Pass (64-vCPU AWS Graviton3 `m7g.16xlarge`)

Verified on high-complexity 4K Tears of Steel clips against Clang 18 Upstream FFmpeg 9.1 (`n9.1`, `--enable-libdav1d -O3 -mcpu=native`; 215/215 video/container/H.264 release unit tests passing; 100% SHA-256 parity; shared build host load `25–34 / 64 vCPUs`):

| 4K Tears of Steel Clip (`m7g.16xlarge`) | FFmpeg 9.1 (C + NEON / `libdav1d`) | SoundKit Pure Rust | Ratio vs. FF9.1 |
| --- | ---: | ---: | ---: |
| 4K AV1 8-bit (`tos_4k_av1.mp4`, 32f, 1T / 16T / 32T) | `54.51` / `192.95` / `237.08 fps` | `28.97` / `107.40` / `136.66 fps` | **`0.53×`** / **`0.56×`** / **`0.58×`** (zero C/asm) |
| 4K HEVC 10-bit (`tos_4k_hevc10.mp4`, 48f, 1T / 16T) | `22.82` / `173.74 fps` | `13.99` / `110.01 fps` | **`0.61×`** / **`0.63×`** (`#![forbid(unsafe_code)]`) |
| 4K H.264 High (`tos_4k_h264.mp4`, 60f / 2 GOPs, 1T / 16T / 32T) | `27.19` / `298.72` / `468.93 fps` | `11.57` / `86.16` / `97.68 fps` | **`0.43×`** / **`0.29×`** / **`0.21×`** (`#![forbid(unsafe_code)]`) |

**Honest takeaway:** Safe, zero-`unsafe` Rust with cache-conscious layouts and LLVM auto-vectorization beats legacy C + partial assembly across containers, mezzanine codecs (ProRes/DNxHR), GIF, HDR scaling, audio codecs, and AMD64 10-bit HEVC. Hand-written inter-frame assembly (`libdav1d`, ARM64 `ff_hevc`, `ff_h264`) still leads on raw CPU decode by ~1.6–3.4× — which is why `soundkit-video-hw` pairs SoundKit's Rust demux/seek/preroll engine with native GPU decode for interactive 4K/8K playback.

---

## Documentation

- **Architecture & Media Pipeline:** [`docs/media-pipeline.md`](docs/media-pipeline.md)
- **Performance Deep-Dive & Methodology:** [`docs/SAFE_RUST_MEDIA_PERFORMANCE.md`](docs/SAFE_RUST_MEDIA_PERFORMANCE.md)
- **Video Stack Engineering Log & Licensing (MIT vs. LGPL-2.1+):** [`docs/VIDEO_STACK_ENGINEERING_LOG_2026-12.md`](docs/VIDEO_STACK_ENGINEERING_LOG_2026-12.md)
- **Codec Deep-Dives:** [`soundkit-flac/README.md`](soundkit-flac/README.md) · [`soundkit-opus/README.md`](soundkit-opus/README.md) · [`AAC_LC_PRODUCTION_STATUS.md`](AAC_LC_PRODUCTION_STATUS.md) · [`soundkit-raw/README.md`](soundkit-raw/README.md) · [`soundkit-heif/README.md`](soundkit-heif/README.md) · [`soundkit-avif/README.md`](soundkit-avif/README.md)
- **Conformance:** Run `make codec-fate-test` — see [`docs/FFMPEG_FATE_CODEC_SUITE.md`](docs/FFMPEG_FATE_CODEC_SUITE.md).

## License

SoundKit crates are licensed under **MIT** (preserving upstream notices alongside vendored pure-Rust cores). Optional native C feature gates (`mp3lame`, `fdk-aac`, OpenCORE AMR-NB, `g729-sys`, Rubber Band) remain off in pure-Rust/WASM builds and carry their respective upstream licenses when explicitly enabled.
