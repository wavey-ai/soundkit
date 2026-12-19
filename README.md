# soundkit

[![CI](https://github.com/wavey-ai/soundkit/actions/workflows/ci.yml/badge.svg)](https://github.com/wavey-ai/soundkit/actions/workflows/ci.yml)

Media tooling for deterministic audio extraction, video and camera RAW decoding,
AVIF encoding, PCM conversion, resampling, and browser-safe streaming.

## At A Glance

| Area | Crates / APIs | Notes |
| --- | --- | --- |
| PCM utilities | `soundkit::audio_bytes`, `soundkit::raw_pcm` | Sample-width conversion, endian conversion, interleave/deinterleave, headerless PCM streams. |
| WAV / RF64 | `soundkit::wav` | Incremental PCM parser and bounded `WavStreamEncoder`; `generate_wav_buffer` remains a convenience wrapper. |
| Resampling | `soundkit::downsample_audio` | `rubato` sinc resampling. |
| Codecs | `soundkit-*` codec crates | SoundKit-authored codec cores first, with explicit native fallbacks only for profiles not yet owned. |
| Decode pipeline | `soundkit-decoder` | Ring-buffered worker thread, `access-unit` autodetection, explicit telephony paths, optional output conversion. |
| Media demux | `soundkit-audio-demux`, `soundkit-webm` | Rust-owned MOV, MP4, fragmented MP4, WebM, Matroska, MPEG-TS, and MXF parsing, plus fast `moov`-only (`Mp4FastIndex`) and cue/bisection (`MatroskaFastIndex`) seeking. |
| Video decode | `soundkit-video`, `soundkit-prores`, `soundkit-dnx`, `soundkit-av2` | Zero-`unsafe` pure-Rust H.264, HEVC, VP9, AV1, ProRes, DNxHD, and DNxHR decoding, clean-room AV2 v1.0.0 OBU/header/tile/EC/intra core, plus `SeekPrerollFilter` and `FrameSurfacePool`. |
| Hardware scrubbing | `soundkit-video-hw` | Safe-Rust FIFO GPU surface ring + `SeekPrerollFilter` scrubbing engine with direct Rust OS backends for macOS VideoToolbox and Windows D3D11VA (zero C source files). |
| GIF & HDR scaling | `soundkit-gif`, `soundkit-image-ops` (`yuv_scale`) | Zero-`unsafe` cache-packed LZW GIF decoder and 8/10/12-bit HDR planar YUV Lanczos3/Bicubic/Bilinear scaler + PQ/HLG tone-mapper. |
| Camera RAW | [`soundkit-raw`](soundkit-raw/README.md) | Pure-Rust `rawler` WASM & native decoder (DNG/CR2/CR3/NEF/ARW/RAF/ORF/RW2/etc.), 16-bit camera RGB, metadata, linear colour processing and proportional crop/resize. |
| HEIF / HEIC | [`soundkit-heif`](soundkit-heif/README.md) | Pure-Rust HEIC/HEIF WASM & native decoder (ISOBMFF/MIAF + `rust_h265`), 8/10/12-bit, tiled grids, alpha, ICC & transforms. |
| AVIF | [`soundkit-avif`](soundkit-avif/README.md) | Pure-Rust WASM & native encode/decode (`rav1e` + `rusty_av1d`), 8/10/12-bit, checked 10-bit sRGB & target-byte modes. |
| WASM | `soundkit-wasm` | Seekable browser media adapters and deterministic Rust audio/video decode. |
| Stored streams | `soundkit-stream`, `soundkit-stream-wasm` | SoundKit v2 frame-stream encoding (Opus and FLAC) and the sidecar byte-offset index a player range-seeks with. |

## Image codecs

`soundkit-raw`, `soundkit-heif`, and `soundkit-avif` are 100% pure-Rust crates
with standalone WebAssembly distributions (`rawler`, `rust_h265`, `rav1e`, and
`rusty_av1d` — zero C/C++, zero Emscripten, zero CMake). They load independently
of the Rust audio/video WASM module.

```sh
npm run build:images
npm run test:images
```

Builds require only Rust (`wasm32-unknown-unknown`), `wasm-bindgen`, and Node.js.
Serve each package's entire `dist/` directory. Applications own
storage, editing interfaces and export presets; the codecs accept bytes
and pixel buffers.

## Platform Integration Policy

SoundKit complements platform media APIs rather than replacing device I/O or
ordinary presentation playback. Rust owns every operation that must be bounded,
portable, byte-addressable, or deterministic. Apple frameworks and Web APIs own
the device and presentation services they are designed to provide.

| Operation | Apple platforms | Browser / WebCodecs | SoundKit responsibility |
| --- | --- | --- | --- |
| Audio session, routes, capture, and device output | `AVAudioSession`, Audio Unit, or `AVAudioEngine` | Web Audio and `AudioWorklet` | Codec packets, deterministic DSP, and stored stream formats. |
| Ordinary original-file playback | `AVPlayer` is appropriate | An HTML media element is appropriate | Optional inspection and compatibility fallback. This path does not define canonical media. |
| File and container inspection | SoundKit first | SoundKit first in a worker | Detect and validate bytes. Never trust a suffix or MIME type as the parser contract. |
| Container demux and sample indexing | SoundKit | SoundKit | Own MOV/MP4, fragmented MP4, WebM/Matroska, MPEG-TS/M2TS, Ogg, CAF, and MXF ranges, timestamps, edit lists, and packet limits. |
| Codec decode supported by SoundKit | SoundKit first | SoundKit first | Produce the same bounded decoded-frame contract across native and WASM targets. |
| Unsupported codec profile | `AVAssetReader` or `AVAudioConverter` fallback | `AudioDecoder` fallback after `isConfigSupported()` | Demux first, supply access units, validate output, and consume fallback PCM immediately in bounded blocks. |
| Canonical normalization and resampling | SoundKit | SoundKit | Keep channel mapping, sample rate, priming, finite-sample handling, and hashes consistent across platforms. |
| Application media creation | SoundKit only | SoundKit only | Opus, FLAC, and AAC-LC are writable in pure Rust today. Fragmented-MP4 boxing for SoundKit LL-HLS is next. |
| Random-access editing or cached playback | SoundKit indexed stream | SoundKit indexed stream | Resolve byte ranges and decode only the requested packets. Do not create a persistent PCM working copy. |
| Video presentation decode | VideoToolbox may be selected | WebCodecs may be selected | Retain container/index ownership and provide Rust fallback for supported codecs and profiles. |

The selection order for canonical imports is:

1. SoundKit detects and demuxes the source.
2. A SoundKit decoder handles the codec when supported.
3. A platform decoder handles only a codec profile SoundKit explicitly rejects.
4. The adapter returns bounded PCM blocks directly to Rust.
5. SoundKit normalizes, hashes, encodes, indexes, and stores the result.

This ordering avoids two incompatible canonical pipelines. Platform decoders can
change priming, channel mapping, sample conversion, or supported profiles between
OS and browser releases. Those differences are acceptable for fallback playback,
but they must not silently change stored packet bytes or cache identities.

`AVAssetReader` and `AVAudioConverter` provide the sequential and pull-based
decode APIs needed for a bounded fallback. WebCodecs `AudioDecoder` provides an
asynchronous access-unit API with a decode queue and flush operation. WebCodecs
does not demux containers, generate byte-range indexes, or frame SoundKit streams.
Its availability and codec profiles must be checked at runtime. Whole-file browser
APIs such as `decodeAudioData()` are not a canonical SoundKit import path.

References: [AVAssetReader](https://developer.apple.com/documentation/avfoundation/avassetreader),
[AVAudioConverter](https://developer.apple.com/documentation/avfaudio/avaudioconverter),
and [WebKit WebCodecs audio support](https://webkit.org/blog/16993/news-from-wwdc25-web-technology-coming-this-fall-in-safari-26-beta/).

## Streaming Decode Matrix

`Stream output` means the decoder can emit PCM before EOF from chunked input.
`EOF` means the wrapper accepts chunks but currently buffers the full container
and emits only after an empty EOF chunk. `Limited` means chunked files work, but
the container layout can require enough metadata/media to be buffered first.

| Format | Package / backend | Pipeline path | Stream output | Notes |
| --- | --- | --- | --- | --- |
| Raw PCM (`linear16`, `linear32`, `s16le`, `f32le`, `L16`) | `soundkit::raw_pcm` | Explicit | Yes | Caller supplies sample rate, channels, sample format. |
| WAV / RIFF PCM | `soundkit::wav` | Auto | Yes | Emits complete PCM frame runs after the `data` chunk starts. |
| MP3 | `soundkit-mp3` | Auto | Yes | SoundKit-owned Layer III decoder; bounded Rust core with runtime AVX2/SSE2 on x86-64 and NEON FMA synthesis/antialias on AArch64. |
| AAC ADTS | `soundkit-aac` / owned AAC-LC + FDK fallback | Auto | Yes | Supported mono/stereo AAC-LC uses SoundKit's owned decoder by default; unsupported profiles and tools route to FDK on native builds. |
| AAC-LC in M4A/MP4/MOV or Matroska | `soundkit-aac` + owned Rust demuxers | Streaming or seekable index | Limited | Browser AAC-LC uses the production owned decoder. Native builds retain FDK fallback for HE-AAC/SBR/PS and unsupported profiles. |
| MP2 in MPEG-TS | `soundkit-decoder` / Rust TS demux + Wavey Symphonia fork | Complete-file | EOF | Pure Rust; collected TS fixture measures 50.36 dB against FFmpeg. |
| FLAC | `soundkit-flac` / `wavey-flac` | Auto | Yes | Unified pure-Rust encode/decode retains metadata state and only the current incomplete compressed frame. |
| Raw Opus stream | `soundkit-opus` / Rust Opus codecs | Auto | Yes | SoundKit `OpusHead` plus length-prefixed packets. |
| Ogg Opus | `soundkit-ogg-opus` / Ogg parser + Rust Opus decoder | Auto | Yes | Ogg pages parsed incrementally. |
| WebM Opus | `soundkit-webm` / EBML parser + Rust Opus decoder | Auto | Yes | Known and unknown-size clusters emit bounded blocks before cluster EOF. |
| Ogg Speex | `soundkit-speex` / `oxideav-speex` | Explicit | Yes | Pure Rust codec core and streaming Ogg packet parser. |
| Ogg Vorbis | `soundkit-vorbis` owned core | Auto or explicit | Yes | In-tree Rust decoder and streaming Ogg packet parser. |
| ALAC in M4A/MP4 | `soundkit-alac` owned core | Seekable MP4 index | Yes | Rust reads `moov`, then decodes one ranged ALAC packet at a time. |
| ALAC in CAF | `soundkit-alac` owned core | Seekable CAF index | Yes | Rust scans bounded metadata, skips `data`, then decodes one ranged packet at a time. |
| AIFF / AIFF-C | `soundkit-aiff` | Auto or explicit | Yes | Incremental Rust FORM parser supports integer PCM, float PCM, A-law, u-law, and IMA4. |
| Raw AC-3 syncframes | `soundkit-ac3` / `oxideav-ac3` | Auto or explicit | Yes | Raw elementary AC-3 stream, not containerized AC-3. |
| AMR-NB | `soundkit-amr` / OpenCORE AMR-NB | Explicit | Yes | 3GPP `.amr` magic and raw frame streams; C FFI backend. |
| G.711 u-law / A-law | `soundkit-g711` | Explicit | Yes | Pure Rust PCMU/PCMA decode. |
| G.722 | `soundkit-g722` | Explicit | Yes | SoundKit-authored, allocation-free 64 kbit/s encode/decode; bit-exact with the FFmpeg fixtures. |
| G.726 | `soundkit-g726` | Explicit | Yes | Pure Rust 16/24/32/40 kbit/s profiles. |
| G.729 | `soundkit-g729` / `g729-sys` | Explicit | Yes | Frame-buffered 8 kbit/s speech decode. |
| GSM 06.10 / WAV-49 | `soundkit-gsm` | Explicit | Yes | Pure-Rust ETSI GSM 06.10 RPE-LTP and Microsoft WAV-49 encode/decode; 100% bit-exact with `libgsm`. |

## Pure Rust Decode Boundary

Native builds may retain explicit C-backed fallbacks for codec profiles the
authored cores do not yet support. For Rust-only targets, the decode boundary
is narrower:

The current consolidation pass is decoder-first for import formats. SoundKit
Opus and FLAC are writable today. After decoder consolidation, the final
encoding phase will add an owned AAC writer and fragmented-MP4 boxing for
SoundKit LL-HLS. Other import formats remain decode-only.

| Format / area | Current decode path | Pure Rust decode? | Notes |
| --- | --- | --- | --- |
| MP3 | `soundkit-mp3` owned decoder | Yes | No decoder package or FFI boundary. On the 60-file multi-album music corpus, SoundKit used 2.17% less time/sample than optimized minimp3 C (145.567 dB differential SNR); 64-bit Huffman buffering plus NEON/AVX2 synthesis and DCT-II deliver ~1.5x faster Apple Silicon decode. |
| AAC ADTS | `soundkit-aac` / owned AAC-LC + optional FDK fallback | Yes for supported AAC-LC | The production API selects the owned decoder for mono/stereo AAC-LC; native FDK handles unsupported AAC. |
| AAC-LC raw access units | `soundkit-aac` + `soundkit-wasm` | Controlled production profile | `soundkit-aac-lc` is the internal owned engine behind the production facade. Pure Rust decoding supports 1,024-sample mono/stereo AAC-LC. Other profiles return explicit fallback errors. See [`AAC_LC_PRODUCTION_STATUS.md`](AAC_LC_PRODUCTION_STATUS.md). |
| AAC in MP4/MOV/Matroska | `soundkit-aac` facade + owned demuxers | AAC-LC only in Rust-only builds | AAC-LC uses the owned access-unit decoder. HE-AAC/SBR/PS requires native FDK or a platform fallback. |
| AMR-NB | OpenCORE AMR-NB | No | Requires the native `opencore-amrnb` library via `pkg-config`. |
| G.729 | `g729-sys` | No | Uses a native codec binding. |
| GSM 06.10 / WAV-49 | `soundkit-gsm` owned core | Yes | Pure-Rust ETSI GSM 06.10 RPE-LTP encode/decode (zero C, zero `unsafe`); bit-exact with `libgsm` on both encode and decode fixtures. |
| Opus / Ogg Opus / WebM Opus | `soundkit-opus` Rust core | Partial | The in-tree codec handles 48 kHz CELT (rejecting SILK, hybrid, FEC, and mode transitions). On Apple Silicon `arm64`, SoundKit HQ CELT encodes 1.36–1.77x faster and same-packet cross-decodes 1.24–1.56x faster than C `libopus 1.6.1` (`-O3 -mcpu=native`) with full RFC 6716 interop; see [`soundkit-opus/README.md`](soundkit-opus/README.md). |
| FLAC | `soundkit-flac` / `wavey-flac` | Yes | Pure-Rust packet and stream FLAC codec. On Apple Silicon `arm64`, 5 ms stereo S24 packet encoding runs **2.68–3.29x faster than C `libFLAC 1.5.0`** (`-O3 -mcpu=native`) at identical compression ratio, and register-window Rice decode runs up to **2.49x faster**; see [`soundkit-flac/README.md`](soundkit-flac/README.md). |
| Vorbis | `soundkit-vorbis` owned decoder | Yes | No external codec package or FFI boundary. SoundKit beat libvorbis C by 8.65% on x86-64; zero-allocation steady-state packet decode, packed 1 KiB Huffman LUTs, and AArch64 NEON IMDCT/overlap-add/PCM16 cut Apple Silicon decode 1.50x vs baseline and beat C `libvorbis 1.3.7`. |
| ALAC | `soundkit-alac` owned decoder | Yes | No external codec package or FFI boundary. Across the 20-file real-music corpus, SoundKit used 13.51% less elapsed time than FFmpeg C at 16-bit and 11.58% less at 24-bit; 64-bit Rice decode, sliding-register LPC (portable + NEON), and zero-memset PCM packing deliver a 1.38x Apple Silicon speedup with 100% byte-exact lossless PCM. |
| H.264, HEVC, VP9, AV1 | `soundkit-video` | Yes | `#![forbid(unsafe_code)]`; multi-threaded pure-Rust decode reaches **117.56 fps** (4K AV1 10T / 27.67 fps 1T), **51.63 fps** (4K 10-bit HDR10 HEVC 10T / 49.31 fps 1T), and **47.40 fps** (4K H.264 10T / 29.65 fps 1T) with **100% multi-frame SHA-256 parity** vs. FFmpeg 9.1, plus `SeekPrerollFilter` and `FrameSurfacePool`. |
| AV2 (v1.0.0) | `soundkit-av2` | Core parser + EC/intra | Zero-dependency, `#![forbid(unsafe_code)]` AOM AV2 v1.0.0 OBU/`av2C`/Sequence Header (256×256 superblocks, CCSO/GDF)/Frame Header/Tile Group splitter, seek preroll classifier, 15-bit multisymbol EC coder, and intra/transform kernels. |
| ProRes (422 Proxy/LT/SQ/HQ, 4444/XQ) | `soundkit-prores` owned decoder | Yes | Zero-dependency, `#![forbid(unsafe_code)]` Rust with 4.5 KiB compile-time Golomb-Rice LUT, `ac_mask` skipping, and bit-exact 10/12-bit integer IDCT: **119.54 fps (1T) / 475.89 fps (10T)** on 4K 422 HQ (1.67× / 1.18× FFmpeg 9.1) and **94.68 fps (1T) / 426.99 fps (10T)** on 4K 4444 (1.83× / 1.56× FFmpeg 9.1); **0 diffs** (**100% multi-frame SHA-256 parity** across all 48/36 frames). |
| DNxHD and DNxHR | `soundkit-dnx` owned decoder | Yes | Zero-dependency, `#![forbid(unsafe_code)]` Rust with `OnceLock` VLC cache, 64-bit `BitReader`, and 8-lane IDCT: **70.29 fps (1T) / 285.80 fps (10T)** on 4K DNxHR HQX 10-bit (1.37× / 1.27× FFmpeg 9.1); **0 diffs** (**100% multi-frame SHA-256 parity** across all 48 frames). |
| GIF | `soundkit-gif` owned decoder | Yes | Zero-dependency, `#![forbid(unsafe_code)]` Rust with 16-byte cache-packed LZW entries and parallel frame decode: **3.6–15.2× faster** than FFmpeg 9.1 and **1.3–8.7× faster** than Google Wuffs v0.4; 100% bit-exact FNV-64 match across all test files. |
| 8/10/12-bit HDR YUV scaling & tone-mapping | `soundkit-image-ops::yuv_scale` | Yes | `#![forbid(unsafe_code)]` Rust with 60 KiB L1D 16-row ring buffer, Q14 symmetric 2:1 Lanczos3/Bicubic/Bilinear, and PQ/HLG LUTs: **4.59 ms (218 fps 1T) / 1.37 ms (729 fps 10T)** for 4K10 → 1080p Lanczos3 BGRA (9.04× 1T / 30.3× 10T vs. FFmpeg 9.1 `swscale`, `0` diffs vs. exact scalar Q14 reference). |

Everything else in the decode matrix is currently on a pure-Rust decode path.
MP3 encoding, unlike decoding, still pulls in LAME when the `encode` feature is
enabled. Rubber Band is also a native dependency, but it is a
time-stretch/resampling tool rather than a codec decoder.

## Zero-Unsafe Pure-Rust Performance

SoundKit's video container, mezzanine codec, GIF, and HDR scaling crates (`soundkit-audio-demux`, `soundkit-webm`, `soundkit-prores`, `soundkit-dnx`, `soundkit-gif`, `soundkit-video`, and `soundkit-image-ops`) all compile under `#![forbid(unsafe_code)]` with zero C codec libraries linked (`otool -L` on release binaries shows only `/usr/lib/libSystem.B.dylib`).

What these results prove is that **clean-room, zero-`unsafe` Rust with modern algorithms, cache-conscious data layout, and LLVM auto-vectorization beats decades-old C + partial assembly in real workloads — with zero C dependencies and zero memory-safety risk.**

Measured on Apple M4 (macOS ARM64, AC power, in-memory packets, zero hashing inside timed loops) against **Upstream FFmpeg 9.1** (`0cad0744d7`, Clang 21) and **Google Wuffs v0.4** (`-O3` / `-mcpu=native`), with **100% multi-frame SHA-256 parity** verified against `ffmpeg -f rawvideo - | shasum -a 256` across all six 4K video codecs (ProRes 422 HQ, ProRes 4444, DNxHR HQX, H.264, HEVC HDR10, AV1) and all GIFs:

| Workload | Reference Baseline (C) | SoundKit Safe Rust (`#![forbid(unsafe_code)]`) | Speedup |
| --- | ---: | ---: | ---: |
| 4K60 H.264 MP4 open/probe | `25.68 ms` (FFmpeg 9.1) | **`0.0548 ms`** | **469×** |
| Cue-less 4K60 HEVC MKV seek (`@20s`) | `17.58 ms` (FFmpeg 9.1) | **`0.1774 ms`** | **99×** |
| 4K ProRes 422 HQ 10-bit (1T / 10T, SHA-256 exact) | `71.79` / `403.65 fps` (FFmpeg 9.1) | **`119.54`** / **`475.89 fps`** | **1.67× / 1.18×** |
| 4K ProRes 4444 12-bit (1T / 10T, SHA-256 exact) | `51.78` / `273.00 fps` (FFmpeg 9.1) | **`94.68`** / **`426.99 fps`** | **1.83× / 1.56×** |
| 4K DNxHR HQX 10-bit (1T / 10T, SHA-256 exact) | `51.48` / `224.58 fps` (FFmpeg 9.1) | **`70.29`** / **`285.80 fps`** | **1.37× / 1.27×** |
| 1080p 256-color GIF (1T / 10T, bit-exact) | `261.18 ms` (FF9.1) · `105.88 ms` (Wuffs) | **`71.88 ms`** / **`17.20 ms`** | **3.6–15.2× vs. FF9.1** · **1.5–6.2× vs. Wuffs** |
| 4K10 → 1080p BGRA Lanczos3 (1T / 10T) | `41.51 ms` (FFmpeg 9.1 `swscale` 1T) | **`4.593 ms`** / **`1.372 ms`** | **9.04× (1T) / 30.3× (10T)** |
| 4K AV1 8-bit decode (1T / 10T, SHA-256 exact) | `16.76 fps` (initial 1T baseline) | **`27.67`** / **`117.56 fps`** | **7.01×** (pure Rust, zero C/asm) |
| 4K HEVC HDR10 10-bit decode (1T / 4T, SHA-256 exact) | `13.49 fps` (initial 1T baseline) | **`49.31`** / **`129.51 fps`** | **3.66× / 9.60×** (`#![forbid(unsafe_code)]`) |
| 4K H.264 High decode (1T / 10T, SHA-256 exact) | `24.19 fps` (initial 1T baseline) | **`29.65`** / **`103.66 fps`** (120f) | **4.29×** (`#![forbid(unsafe_code)]`) |
| 4K Hardware Scrubbing (`soundkit-video-hw`, VideoToolbox) | — | **`2.43 ms`** (4K10 HEVC) · **`4.40 ms`** (4K H.264) | Live Apple Silicon Media Engine + D3D11VA COM |

Dedicated idle 16-vCPU Linux server verification (AWS Graviton4 ARM64 `c8g.4xlarge` NEON/SVE2 and AMD EPYC 9R14 `c7a.4xlarge` AVX-512, 6/6 multi-frame SHA-256 exact vs. Upstream FFmpeg 9.1, plus 394/394 ARM64 and 389/389 AMD64 pure-Rust audio tests passing): up to **`955.7 fps`** 4K ProRes 422 HQ (2.14× ARM64 / 3.58× AMD64 vs. FFmpeg 9.1), **`765.3 fps`** 4K ProRes 4444 (2.74× ARM64 / 5.96× AMD64), **`618.3 fps`** 4K DNxHR HQX (1.46–1.52×), **`126.7 fps`** 4K10 HEVC on AMD64 16T (1.22× vs. FFmpeg 9.1), **`4.19 GP/s`** 1080p GIF, and **`1,508 fps`** 4K10→1080p Lanczos3 BGRA.

Why it works — and where the honest boundaries lie (identical-algorithm hand-tuned assembly, inter-frame H.264/HEVC/AV1 SIMD vs. GPU hardware decode, and negative experiments we measured and reverted) — are documented in full in [`docs/SAFE_RUST_MEDIA_PERFORMANCE.md`](docs/SAFE_RUST_MEDIA_PERFORMANCE.md) and [`docs/VIDEO_STACK_ENGINEERING_LOG_2026-12.md`](docs/VIDEO_STACK_ENGINEERING_LOG_2026-12.md).

## Native Media Pipeline

SoundKit can extract audio and video without browser or device media decoders.
Integrations may use a platform fallback under the policy above. Rust still owns
container validation, timestamps, codec normalization, and decoded-frame validation.

Browser `File` and `Blob` sources use seekable byte ranges for MOV, MP4, M4A, and CAF.
Large `mdat` and CAF `data` extents never cross the WASM boundary as complete buffers.

Fragmented MP4, WebM, Matroska, MPEG-TS, and MXF consume bounded sequential chunks.
Malformed lengths and oversized metadata, packets, frames, or input chunks fail before allocation.

WAV, AIFF, FLAC, Ogg, MP3, AAC, AC-3, Opus, raw PCM, and MPEG-TS use bounded incremental parsers.
Automatic detection retains at most 64 KiB. Browser push calls accept at most 4 MiB per chunk.

The current artist-delivery matrix covers H.264, HEVC, VP9, AV1, ProRes, DNxHD, and DNxHR.
See [`docs/media-pipeline.md`](docs/media-pipeline.md) for exact container, profile, audio, and conformance coverage.

With the `soundkit-audio-demux` `decode-video` feature, MOV and MP4 sources
produce a sealed keyframe timeline. The timeline lists every sync sample with
its presentation time. Callers decode a capped subset to keep the work light.
`decode_mp4_keyframes_from_file` reads only the `moov` box and the selected
sample ranges, so multi-gigabyte sources do not enter memory whole.

## Decode Pipeline APIs

| Need | API |
| --- | --- |
| Autodetect common media files | `DecodePipeline::spawn()` |
| Override output rate, depth, or channels | `DecodePipeline::spawn_with_options(options)` |
| Headerless PCM | `DecodePipeline::spawn_raw_pcm(format)` |
| Telephony and speech codecs | `spawn_g711`, `spawn_g722`, `spawn_g726_with_rate`, `spawn_g729`, `spawn_gsm`, `spawn_amr_nb`, `spawn_speex` |
| Consumer containers with explicit format | `spawn_vorbis`, `spawn_alac`, `spawn_aiff`, `spawn_ac3` |

```rust
use soundkit_decoder::{Bytes, DecodePipeline};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pipeline = DecodePipeline::spawn();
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

## Encode Support

Canonical application encoding currently uses SoundKit Opus and FLAC. Import
formats are decoder-only in the current consolidation pass. After the decoder
cores are consolidated, the final encoding phase will add SoundKit-owned AAC
writing and fragmented-MP4 boxing for SoundKit LL-HLS. Older utility encoder
surfaces remain listed for codebase accuracy; they are not targets for new
codec work or canonical SoundKit storage.

| Format | Encoder | Streaming-friendly | Notes |
| --- | --- | --- | --- |
| Raw PCM | Core byte helpers | Yes | Headerless PCM is just framed bytes. |
| WAV / RF64 | `WavStreamEncoder` / `WasmWavEncoder` | Yes | Emits an exact header, then bounded interleaved PCM chunks. Uses RF64 beyond 4 GiB. |
| MP3 | `mp3lame` | Yes | Feature-gated encoder path. |
| AAC ADTS | `soundkit-aac` (`AacLcEncoder` / `WasmAacEncoder`) | Yes | Pure-Rust ISO/IEC 13818-7 / 14496-3 mono/stereo AAC-LC encoder (ADTS + raw access units + AudioSpecificConfig); replaces Emscripten `fdk-aac` in WASM. Native `fdk` feature remains optional. |
| Fragmented MP4 / SoundKit LL-HLS | Planned SoundKit boxer | Planned | The final encoding phase will box SoundKit-authored AAC access units into fragmented MP4 for LL-HLS. |
| FLAC | `wavey-flac` | Yes | The default encoder and decoder come from the standalone Wavey-owned codec. |
| Opus | `soundkit-opus` | Yes | Pure Rust 48 kHz CELT packet encoder with 16-bit and 24-bit APIs. |
| AMR-NB | OpenCORE AMR-NB | Yes | 160-sample speech frames. |
| G.711 / G.722 / G.726 / G.729 / GSM | Codec crates | Yes | Frame or sample streaming, depending on codec. |
| Vorbis / Speex / ALAC / AIFF / AC-3 / WebM | Decode-only | No | No encoder is planned for these import formats. AAC writing and fMP4 LL-HLS boxing are tracked separately. |

### WAV streaming API

`WavStreamProcessor::add` accepts bounded byte chunks and returns complete PCM frames.
Call `finish` after the last chunk to validate the complete RIFF or RF64 stream.
The decoder checks chunk lengths, frame alignment, extensible subformats, and duplicate data chunks.

`WavStreamEncoder` supports PCM16, PCM24, PCM32, and float32 output in Rust.
Use `push_planar_i24` for signed 24-bit values held in `i32` containers.
The encoder preserves integer values. The caller controls quantization and dither.
Float output includes a `fact` chunk. The final odd PCM24 block includes RIFF padding.
Supply the exact frame count and call `finish` to verify completion.

## Test Fixture Rule

| Requirement | Current pattern |
| --- | --- |
| Codec fixture | Generate with FFmpeg into `testdata/<format>/...` when FFmpeg can encode it. |
| Golden output | Ignored regeneration tools may write WAV under `golden/<format>/...`; normal tests are read-only. |
| Decoder tests | Compare chunked-vs-whole decode and run pipeline explicit/autodetect tests where available. |
| External comparison | Compare native PCM with FFmpeg PCM where practical. |
| Formal codec integration | Run `make codec-fate-test`; see the [FFmpeg FATE codec suite](docs/FFMPEG_FATE_CODEC_SUITE.md). |
| Manual playback | Play decoded golden WAVs with `ffplay` after implementation. |

## License Notes

| Dependency family | Distribution note |
| --- | --- |
| Bootstrapped in-tree codec cores | Preserve the upstream notices stored beside each `soundkit-*` crate. |
| `libFLAC`, `mp3lame`, `fdk-aac`, OpenCORE AMR-NB, `libgsm`, Rubber Band | C/C++ library dependencies; ship notices and review binary distribution requirements. |
| `libgsm` | Preserve the upstream notice in source and binary distributions. |

## Pending Formats

| Format | Status |
| --- | --- |
| AMR-WB | Pending a fixture-safe encoder path. |
| Monkey's Audio / APE | Deferred because the local FFmpeg build can decode APE but cannot encode fixtures. |
