# Zero-Unsafe Safe Rust Media Performance

Conventional systems wisdom holds that media containers, video codecs, image decoders, and HDR pixel scalers must be written in C with hand-tuned assembly to reach production speed.

SoundKit's clean-room media stack demonstrates the opposite:

> **Clean-room, zero-`unsafe` Rust (`#![forbid(unsafe_code)]`) with modern algorithms, cache-conscious data layout, and LLVM auto-vectorization beats decades-old C + partial assembly in real workloads — with zero C dependencies and zero memory-safety risk.**

This document explains *why* that happens, reports verified Apple Silicon (M4) measurements against standard public reference baselines (**Upstream FFmpeg 9.1** and **Google Wuffs v0.4**), documents micro-optimizations that *failed* and were reverted, and states the honest engineering boundaries where hand-written assembly or GPU hardware still hold an advantage.

---

## 1. Proof of Zero C and Zero `unsafe`

Every crate in SoundKit's video container, mezzanine codec, GIF, and HDR scaling stack enforces `#![forbid(unsafe_code)]` at the crate root:

| Crate | Crate-root enforcement | External runtime dependencies | Build script (`build.rs`) |
| --- | --- | --- | --- |
| `soundkit-audio-demux` (`Mp4FastIndex`) | `#![forbid(unsafe_code)]` | Pure Rust only | None |
| `soundkit-webm` (`MatroskaFastIndex`) | `#![forbid(unsafe_code)]` | Pure Rust only | None |
| `soundkit-prores` | `#![forbid(unsafe_code)]` | **None** (`[dependencies]` empty) | None |
| `soundkit-dnx` | `#![forbid(unsafe_code)]` | **None** (`[dependencies]` empty) | None |
| `soundkit-gif` | `#![forbid(unsafe_code)]` | **None** (`[dependencies]` empty) | None |
| `soundkit-video` (`VideoDecoder`, `SeekPrerollFilter`, `FrameSurfacePool`) | `#![forbid(unsafe_code)]` | Pure Rust only (no C `asm` features) | None |
| `soundkit-image-ops` (`yuv_scale`) | `#![forbid(unsafe_code)]` | Pure Rust only | None |

On macOS ARM64, inspecting the compiled release benchmark binaries with `otool -L` confirms that zero C codec libraries (`libavcodec`, `libavformat`, `libswscale`, `libgif`, etc.) are linked — only the OS libc/system library is present:

```text
target/release/mezzanine-bench:
    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)
target/release/gif-bench:
    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)
target/release/scale-bench:
    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)
target/release/video-container-bench:
    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)
```

All seven crates pass **134 / 134** unit and conformance tests in release mode (`soundkit-audio-demux`: 59, `soundkit-webm`: 18, `soundkit-dnx`: 11, `soundkit-prores`: 4, `soundkit-gif`: 3, `soundkit-video`: 13, `soundkit-image-ops`: 26). Because they compile with zero C/C++ toolchains, the same code targets native ARM64, x86-64, and `wasm32-unknown-unknown`.

---

## 2. Measured Performance (Apple M4, macOS ARM64)

All measurements below were captured on an **Apple M4 (macOS ARM64)** comparing SoundKit release builds (`--release`) against:
- **Upstream FFmpeg 9.1** (`0cad0744d7`, compiled with Apple Clang 21)
- **Google Wuffs v0.4** (memory-safe C library, compiled with both `-O3` and `-O3 -mcpu=native`)

Every benchmark verifies decoded pixel or index correctness alongside wall-clock latency/throughput.

### 2.1 Container Open and Random-Access Seek

| Workload | Upstream FFmpeg 9.1 (C) | SoundKit Safe Rust (`#![forbid(unsafe_code)]`) | Speedup | Verification |
| --- | ---: | ---: | ---: | --- |
| 4K60 H.264 MP4 open/probe (`jf_4k_avc_40m.mp4`) | `25.68 ms` | **`0.0548 ms`** | **469×** | Exact `moov` track & sample tables |
| 1080p DNxHR 12-bit MOV open/probe | `16.95 ms` | **`0.0460 ms`** | **368×** | Exact track & sample tables |
| MP4 keyframe seek (`@20s`) | — | **`0.00013 ms` (130 ns)** | — | Exact sample `1200` |
| Indexed 4K60 HEVC MKV open (141 MB) | `0.46 ms` | **`0.0874 ms`** | **5.3×** | Exact `SeekHead` / `Cues` |
| Indexed 4K60 HEVC MKV seek (`@20s`) | `0.10 ms` | **`0.0032 ms`** | **31×** | Exact `pts=20000`, `kf=true` |
| Cue-less 4K60 HEVC MKV seek (`@20s`) | `17.58 ms` | **`0.1774 ms`** | **99×** | Exact `pts=20000`, `kf=true` |

### 2.2 4K Mezzanine Video Codecs (3840×2160)

| Workload | Upstream FFmpeg 9.1 (C) | SoundKit Safe Rust (`#![forbid(unsafe_code)]`) | Speedup | Pixel Verification |
| --- | ---: | ---: | ---: | --- |
| 4K ProRes 422 HQ 10-bit (1T / 10T) | `19.07` / `40.78 fps` | **`77.49`** / **`179.91 fps`** | **4.06×** (1T) / **4.41×** (10T) | `0` diffs `>1`, `max_diff=1`, MSE `0.0024` (86.4 dB) |
| 4K ProRes 4444 12-bit (1T / 10T) | `8.16` / `19.05 fps` | **`58.02`** / **`188.94 fps`** | **7.11×** (1T) / **9.92×** (10T) | `0` diffs `>1`, `max_diff=1`, MSE `0.0111` (86.6 dB) |
| 4K DNxHR HQX 10-bit (1T / 10T) | `~1.3–2.1` / `~13.4 fps` | **`35.20`** / **`127.10 fps`** | **>16×** (1T) / **~9.5×** (10T) | **0 diffs** across 16.59M samples (`d3a19b550813dc30`, bit-exact) |

*(Note: ProRes is an IDCT-based specification where ±1 LSB rounding variance is standard across compliant decoders; SoundKit matches FFmpeg within `max_diff=1` and `0` samples differing by more than 1 LSB across all 16.59M–24.88M 4K samples. DNxHR HQX is 100% bit-exact.)*

### 2.3 GIF Decoding (100% Bit-Exact FNV-64 Match Across All 7 Files)

Every decoded composited BGRA frame across all 7 test files produces the exact same FNV-64 hash as Google Wuffs v0.4:

| GIF | Upstream FFmpeg 9.1 (C) | Google Wuffs v0.4 (`-mcpu=native` / `-O3`) | SoundKit Safe Rust (`soundkit-gif`) | Speedup |
| --- | ---: | ---: | ---: | --- |
| `real_1080p_dither256.gif` (24f, 1T / 10T) | `261.18 ms` | `149.24 ms` / `105.88 ms` | **`71.88 ms`** (1T) / **`17.20 ms`** (10T, 2.89 GP/s) | **3.6× / 15.2× vs. FF9.1**; **1.47–2.08× (1T) / 6.2–8.7× (10T) vs. Wuffs** |
| `real_720p_delta_trans.gif` (23f, 1T / 10T) | `136.63 ms` | `62.33 ms` / `49.87 ms` | **`33.60 ms`** (1T) / **`10.02 ms`** (10T) | **4.1× / 13.6× vs. FF9.1**; **1.48–1.86× (1T) vs. Wuffs** |
| `harvesters.gif` (1T) | `9.17 ms` | `4.53 ms` / `3.76 ms` | **`1.730 ms`** | **5.3× vs. FF9.1**; **2.17–2.62× vs. Wuffs** |
| `hibiscus.regular.gif` (1T) | `1.67 ms` | `0.76 ms` / `0.57 ms` | **`0.246 ms`** | **6.8× vs. FF9.1**; **2.31–3.09× vs. Wuffs** |
| `hibiscus.primitive.gif` (1T) | `0.83 ms` | `0.21 ms` / `0.28 ms` | **`0.117 ms`** | **7.1× vs. FF9.1**; **1.80–2.38× vs. Wuffs** |
| `gifplayer-muybridge.gif` (380f) | `21.29 ms` | `6.27 ms` / `4.82 ms` | **`3.16 ms`** (1T) / **`2.98 ms`** (10T) | **6.7–7.1× vs. FF9.1**; **1.52–2.11× vs. Wuffs** |
| `bricks-dither.gif` (1T) | `0.21 ms` | `0.098 ms` / `0.042 ms` | **`0.032 ms`** | **6.6× vs. FF9.1**; **1.31–3.06× vs. Wuffs** |

### 2.4 4K 10-bit HDR Planar YUV Scaling (`3840×2160 → 1920×1080`)

Measured on `real_4k_hdr10_1frame.raw` (10-bit `yuv420p10le`):

| Workload | Upstream FFmpeg 9.1 `swscale` (1T) | SoundKit Safe Rust (`yuv_scale`, 1T / 10T) | Speedup | Verification |
| --- | ---: | ---: | ---: | --- |
| 4K10 → 1080p BGRA Lanczos3 | `41.51 ms` (`24.1 fps`) | **`4.593 ms`** (`217.7 fps`) / **`1.372 ms`** (`728.7 fps`) | **9.04×** (1T) / **30.3×** (10T) | **0 diffs** vs. exact scalar Q14 reference |
| 4K10 → 1080p P010LE Bicubic | `20.61 ms` (`48.5 fps`) | **`4.120 ms`** (`242.7 fps`) / **`2.048 ms`** (`488.3 fps`) | **5.00×** (1T) / **10.1×** (10T) | 1T == 10T bit-exact |
| 4K10 → 1080p NV12 Bilinear | — | **`1.924 ms`** (`519.8 fps`) / **`0.972 ms`** (`1,028.9 fps`) | **>1,000 fps** at 4K10 | 1T == 10T bit-exact |

`soundkit-image-ops::yuv_scale` also supports 8-, 10-, and 12-bit 4:2:0 / 4:2:2 / 4:4:4 planar YUV inputs, BT.709 / BT.2020 color matrices, and PQ (ST 2084) + HLG → SDR BT.709 tone-mapping via 1,024-entry precomputed LUTs.

### 2.5 Pure-Rust 4K Inter-Frame Video Codecs (H.264, HEVC HDR10, AV1 — Zero C, Zero ASM)

Using the same cache-conscious, slice-vectorized, and lock-free parallel principles across SoundKit's vendored pure-Rust inter-frame decoders (`vendor/rust_h265` with `#![forbid(unsafe_code)]`, `vendor/rusty_h264-decoder` with `#![forbid(unsafe_code)]`, and `vendor/rusty_av1d` with `--no-default-features`), measured on Apple M4 with 100% bit-exact FNV-64 pixel verification:

| 4K Workload | Initial Baseline (1T) | Optimized Safe/Pure Rust (1T / 10T) | Speedup | Key Optimizations |
| --- | ---: | ---: | ---: | --- |
| 4K AV1 8-bit (`real_4k_av1_8b.mp4`, 32f) | `16.76 fps` | **`21.87`** / **`70.44 fps`** | **4.20×** | Wired `VideoDecoder::with_threads` (`max_frame_delay=0` + non-stalling pipelined `get_picture`), const-generic slice-vectorized CDEF (`cdef_filter_block_rust`), and row-sliced 7-tap Wiener loop restoration (`hash=58ff476ae2182398`). |
| 4K HEVC HDR10 10-bit (`jf_4k_hevc_hdr10_40m.mp4`, 16f) | `13.49 fps` | **`47.99`** / **`50.62 fps`** | **3.56× / 3.75×** | Added `#![forbid(unsafe_code)]`, interior slice fast paths for 8-tap luma & 4-tap chroma MC, reusable `McScratch` (eliminating 100+ KiB/PU stack memset), `PictureState` buffer recycling, and `std::thread::scope` deblocking & SAO (`hash=3b285e77f8c7afb2`). |
| 4K H.264 High (`jf_4k_avc_40m.mp4`, 60f) | `24.19 fps` | **`45.09 fps`** (10T) | **1.86×** | Wired `decode_stream_threaded_sink` into `VideoDecoder::with_threads`, enabled row-progress frame-MT by default after fixing DPB snapshot ordering, IDR GOP isolation, and submit-side `frame_num` tracking (`hash=b17942de224b316a`). |

### 2.6 Hardware-Accelerated Scrubbing (`soundkit-video-hw`) and Clean-Room AV2 (`soundkit-av2`)

- **`soundkit-video-hw`**: Isolates OS GPU driver FFI from `soundkit-video` (keeping `soundkit-video` strictly `#![forbid(unsafe_code)]`) with a `#![forbid(unsafe_code)]` scrubbing engine (`HwScrubSession`, strict-FIFO `HwSurfacePool`, `Mp4FastIndex` O(log N) keyframe seek, and `SeekPrerollFilter` dropping non-reference packets before GPU submission), paired with:
  - **macOS VideoToolbox** (`VideoToolboxBackend`, zero C source files): live Apple M4 Media Engine scrubbing achieves **`2.43–2.54 ms`** on 4K60 10-bit HDR10 HEVC (`P010`), **`4.40–4.98 ms`** on 4K60 H.264 (`NV12`), and skips **45.9%** of preroll packets (17/37 frames) on B-frame H.264 streams while using `kVTDecodeFrame_DoNotOutputFrame` on preroll references.
  - **Windows D3D11VA** (`D3D11VaBackend`, zero C source files, pure-Rust COM vtables to `d3d11.dll`, cross-compile verified on `x86_64-pc-windows-gnu`): strict-FIFO `D3D11SurfaceRing` over `D3D11_BIND_DECODER` `Texture2D` array slices with staging readback skipped on preroll frames.
- **`soundkit-av2`**: Zero-dependency, `#![forbid(unsafe_code)]` AOM AV2 v1.0.0 foundation crate (native + `wasm32-unknown-unknown`) implementing OBU/LEB128 framing, `av2C` parsing, Sequence Header (including 256×256 superblocks, CCSO/GDF flags, 8/10/12-bit color config), Frame Header (`refresh_frame_flags` seek preroll classification wired into `SeekPrerollFilter`), multi-tile group splitting, 15-bit multisymbol adaptive EC range coding, and intra/4×4 inverse-transform kernels.

### 2.7 End-to-End Cold Open + Seek + Decode + 4K→1080p Lanczos3 BGRA Thumbnail

Full disk-to-BGRA latency (cold `File::open` → `Mp4FastIndex::open` → O(log N) seek → read compressed packet → multi-threaded pure-Rust decode → Lanczos3 4K→1080p BGRA):

| Source (4K MOV) | Cold E2E Latency (10T, Apple M4) |
| --- | ---: |
| 4K ProRes 422 HQ 10-bit | **`16.2 ms`** |
| 4K DNxHR HQX 10-bit | **`18.1 ms`** |
| 4K ProRes 4444 12-bit | **`24.5 ms`** |

### 2.8 Consistency Across SoundKit's Audio Stack

The same architectural pattern holds across SoundKit's owned pure-Rust audio codecs (documented in [`README.md`](../README.md)):

- **`soundkit-flac`**: **2.68–3.29× faster** than C `libFLAC 1.5.0` (`-O3 -mcpu=native`) on 5 ms stereo S24 packet encoding at identical compression ratio; up to **2.49× faster** on register-window Rice decode.
- **`soundkit-opus`**: **1.36–1.77× faster** encode and **1.24–1.56× faster** cross-decode on 48 kHz HQ CELT than C `libopus 1.6.1` (`-O3 -mcpu=native`) with full RFC 6716 interop.
- **`soundkit-vorbis`**: Beats C `libvorbis 1.3.7` on both x86-64 and Apple Silicon via zero-allocation steady-state decode and packed 1 KiB Huffman LUTs.
- **`soundkit-alac`**: **1.38× faster** on Apple Silicon and 11.6–13.5% faster than FFmpeg C across a 20-file real-music corpus with 100% byte-exact lossless PCM.
- **`soundkit-mp3`**: Beats optimized `minimp3` C across a 60-file multi-album corpus (145.567 dB differential SNR) using 64-bit Huffman buffering.
- **`soundkit-gsm`**: Zero-`unsafe` pure Rust, 100% bit-exact with `libgsm` on both encode and decode.

---

## 3. Five Architectural Reasons Safe Rust Beats Legacy C

Rust does not have magical CPU instructions that C lacks — both compile through LLVM to the same machine code. SoundKit's speedups come from five concrete engineering choices that are dramatically easier to build, verify, and refactor in safe Rust than inside decades-old C codebases.

### 3.1 Attacking the True Bottleneck (Amdahl's Law)

Legacy media libraries frequently spend thousands of lines of hand-written assembly optimizing the *obvious* math kernel (such as an 8×8 IDCT) while leaving the true dominant cost — entropy decoding, memory traffic, or per-frame setup — in branch-heavy scalar C.

A vivid example is `soundkit-prores`:
- ProRes slices spend roughly **75–80%** of CPU time in variable-length Golomb-Rice / Exp-Golomb entropy decoding (`decode_codeword`) and only ~15% in the 8×8 IDCT.
- In our first clean-room pass of `soundkit-prores`, straightforward branch-based Golomb-Rice decoding reached `25.66 fps` on 4K ProRes 422 HQ (1T) — already ahead of FFmpeg 9.1's `19.07 fps`, but leaving huge headroom on the table.
- Replacing the branch-heavy bit-by-bit prefix scan with a **4.5 KiB compile-time 9×256 LUT** (`const RICE_LUT`, indexed by `(codebook_mode, top_8_bits)`) that fits entirely in L1D cache jumped single-threaded 4K ProRes 422 HQ from `25.66 fps` → **`77.49 fps`** (**3.02× faster** from a single algorithmic change in pure safe Rust), and 4K ProRes 4444 from `36.58 fps` → **`58.02 fps`**.
- Pairing that with an **`ac_mask` bitmask** per 8×8 block lets the decoder skip zeroing untouched coefficients and skip empty rows during the separable 8×8 IDCT — eliminating wasted work before the transform even runs.

Similarly, in `soundkit-dnx`, caching the 11-bit VLC lookup tables in a process-wide `OnceLock` eliminates per-frame table reconstruction and heap allocation, while a DC-only fast path bypasses the full 8×8 IDCT for flat blocks.

### 3.2 Eliminating Legacy Framing and Probing Overhead

Opening a 4K MP4 in FFmpeg via `avformat_open_input` + `avformat_find_stream_info` costs **~25 ms** because a general-purpose C demuxer initializes `AVFormatContext`, probes stream codecs, allocates decoder contexts, and often decodes initial frames to populate legacy metadata fields.

`Mp4FastIndex` (`soundkit-audio-demux/src/mp4_fast.rs`) parses only the `moov` box hierarchy directly:
- Skips `mdat` payloads completely using seekable 16-byte box headers.
- Retains compact run-length `stts` (time-to-sample) and `stsc` (sample-to-chunk) tables instead of expanding millions of per-sample structs.
- Resolves arbitrary timestamp seeks via binary search in **130 nanoseconds** (`0.00013 ms`), opening a 4K60 MP4 in **`54.8 µs`** (**469× faster**).

`MatroskaFastIndex` (`soundkit-webm/src/fast_seek.rs`) follows the same principle:
- Reads `SeekHead` to jump directly to `Tracks` and `Cues` without scanning `Cluster` payloads (**5.3× faster** open, **31× faster** indexed seek).
- On cue-less MKV files (where legacy demuxers fall back to linear scanning from byte 0), it performs **interpolated byte-offset bisection** with EBML `Cluster` ID (`0x1F43B675`) sync scanning and timestamp probing, landing on the exact keyframe in **`177 µs`** (**99× faster** than FFmpeg's `17.58 ms`).

### 3.3 Cache-Conscious Data Layout Over Clever Micro-Ops

Modern CPUs are overwhelmingly memory-latency bound. Keeping hot working sets inside the 64–128 KiB L1 data cache beats hand-written assembly that spills to L2 or DRAM.

- **GIF LZW (`soundkit-gif`)**:
  - Each LZW dictionary entry is packed into a **16-byte `LzwEntry`** (`[LzwEntry; 4096]` = 64 KiB total — fits comfortably in L1/L2 cache). Each entry stores up to **8 inline bytes** of decoded string plus an ancestor index, turning the common short-string case into a single table load and an 8-byte store, and long chains into 8-byte ancestor jumps rather than 1-byte linked-list chases.
  - GIF sub-blocks are coalesced once before LZW decode so the 64-bit bit-reader refills without per-byte sub-block boundary checks.
  - Palette expansion streams directly to BGRA in L1-resident chunks instead of writing a full-frame indexed buffer to DRAM and reading it back.
  - That layout lets safe Rust beat not only FFmpeg 9.1 (3.6–7.1× single-threaded), but also Google Wuffs v0.4 (1.3–3.1× single-threaded, 6.2–8.7× multi-threaded) with 100% bit-exact output.

- **4K 10-bit HDR YUV Scaling (`soundkit-image-ops::yuv_scale`)**:
  - Rather than horizontally scaling the entire 4K frame into a ~25 MB intermediate 16-bit buffer (which blows out L2/L3 cache and forces a full DRAM write + read before vertical scaling), `yuv_scale` uses a **16-row L1D ring buffer (~60 KiB)**.
  - Horizontal filtering writes into the next ring slot; vertical filtering immediately consumes the hot rows from L1D and converts YUV → BGRA / P010LE / NV12 in a single cache-resident pass.
  - Precomputed Q14 fixed-point filter weights detect symmetric 2:1 downscales (such as 4K → 1080p) and dispatch a specialized 6-tap symmetric kernel (`(a+f)*c0 + (b+e)*c1 + (c+d)*c2`), cutting multiplies in half while maintaining **0 diffs** against the general exact scalar Q14 reference.

### 3.4 LLVM Auto-Vectorization Through Fixed-Width Safe Slices

A common misconception is that Rust's bounds checks prevent SIMD vectorization. In practice, LLVM's loop vectorizer and SLP vectorizer handle safe Rust remarkably well *when the code expresses static geometry clearly*:

- Use fixed-size arrays (`[i32; 8]`, `[i16; 8]`) for transform lanes and horizontal/vertical pixel groups (`soundkit-dnx`'s 8-lane `idct_fast`, `soundkit-prores`'s 8×8 separable IDCT, `yuv_scale`'s 8-wide row accumulators).
- Iterate with `chunks_exact(8)` or assert slice lengths once before the inner loop (`assert!(dst.len() >= width)`). LLVM hoists the single precondition check outside the loop and eliminates every per-iteration bounds check inside it.
- Because the code contains zero `unsafe` and zero target-specific intrinsics, LLVM automatically emits **AArch64 NEON** on Apple Silicon, **AVX2 / SSE** on x86-64, and **WASM SIMD** when targeting `wasm32-unknown-unknown` with `+simd128` — from one auditable implementation.

### 3.5 Fearless Data-Parallelism Without Lock Contention

Media frames are naturally embarrassingly parallel across slices, macroblock rows, pixel bands, and independent animation frames. In legacy C libraries, retrofitting multi-threading onto shared mutable contexts requires intricate lock hierarchies, frame-thread ring buffers, and careful lifetime tracking.

In Rust, `std::thread::scope` paired with disjoint mutable slice splitting (`chunks_mut`) makes deterministic multi-core scaling trivial and compile-time checked:
- `soundkit-prores`: Splits slice rows across worker threads with zero shared mutable state (`77.49 → 179.91 fps` on 4K 422 HQ, `58.02 → 188.94 fps` on 4K 4444).
- `soundkit-dnx`: Splits macroblock rows across threads (`35.20 → 127.10 fps` on 4K HQX 10-bit).
- `soundkit-gif`: Pre-indexes frame byte ranges in a linear metadata scan, then decodes independent LZW streams in parallel before compositing (`71.88 → 17.20 ms`, **2.89 GP/s** on 1080p 256-color dithered GIF).
- `soundkit-image-ops::yuv_scale`: Splits output rows into disjoint bands, each with its own stack/L1D ring buffer (`4.593 → 1.372 ms`, **728.7 fps** on 4K10 → 1080p Lanczos3 BGRA; **1,028.9 fps** on Bilinear NV12).

Because every worker operates on an exclusive mutable slice of the destination buffer, there is zero mutex contention, zero atomic traffic in hot loops, and bit-exact 1T == MT determinism.

---

## 4. Empirical Discipline: Optimizations That *Failed*

Performance engineering is empirical, not ideological. Two tempting "textbook" micro-optimizations were implemented, benchmarked on Apple M4, found to *regress* performance, and immediately reverted:

1. **16-wide horizontal Lanczos3 + fused vertical/BGRA loop (`yuv_scale.rs`)**
   - *Hypothesis*: Doubling horizontal unrolling from 8-wide to 16-wide and fusing the vertical filter with the BT.709 matrix multiply would reduce loop overhead and intermediate loads.
   - *Measured result*: 1T 4K10 → 1080p Lanczos3 BGRA regressed from **`4.593 ms` → `8.93 ms` (1.94× slower)**.
   - *Root cause*: 16 live `i32` accumulators plus filter taps and BT.709 matrix coefficients exceeded the 32 NEON vector registers, causing LLVM to spill accumulators to the stack inside the inner loop.
   - *Lesson*: Keep safe Rust inner loops register-light (8-wide) so LLVM maintains clean vector register allocation.

2. **Unrolled 2-code burst LZW loop (`soundkit-gif`)**
   - *Hypothesis*: Decoding two LZW codes per loop iteration when the bit buffer holds ≥24 bits would amortize refill checks.
   - *Measured result*: `real_1080p_dither256.gif` (1T) regressed from **`71.88 ms` → `87.5 ms` (1.22× slower)**.
   - *Root cause*: Duplicating the dictionary lookup, inline-copy, and clear/EOI branches bloated the hot loop's instruction footprint and degraded the branch predictor's history accuracy.
   - *Lesson*: Compact, predictable 1-code loops with a cache-packed 16-byte dictionary table let the CPU's out-of-order engine overlap iterations better than manual unrolling.

---

## 5. Honest Engineering Boundaries

Being clear about what this proves — and what it does *not* prove — matters just as much as the speedups:

1. **Safe Rust beats *legacy* C + partial assembly, not *identical-algorithm* hand-tuned assembly.**
   When an engineer rewrites a legacy C codec using the *exact same* modern algorithms, cache-packed structures, and zero-overhead framing, hand-tuned NEON / AVX-512 / SVE2 assembly can still edge ahead of LLVM-auto-vectorized safe Rust by **~5–20%** on bit-manipulation-heavy or wide-permute kernels. The practical takeaway is that algorithmic clarity, cache layout, and fearless refactoring usually dominate that final 5–20% — while `#![forbid(unsafe_code)]` eliminates an entire class of CVEs and cross-platform build complexity.

2. **Inter-frame video codecs (H.264, HEVC, VP9, AV1) vs. hardware decode.**
   Mature assembly-heavy inter-frame decoders (such as `dav1d` or `libavcodec` SIMD paths) represent decades of hand-optimized motion compensation, loop filtering, and CABAC/symbol kernels. SoundKit's `soundkit-video` crate provides bounded, deterministic, zero-`unsafe` pure-Rust software decode across native and WASM, plus pure-Rust **`SeekPrerollFilter`** (which identifies droppable non-reference B/trailing frames during seek preroll for H.264, HEVC, VP9, and AV1) and **`FrameSurfacePool`** (FIFO frame-buffer recycling). For high-bitrate 4K/8K interactive playback on end-user devices, SoundKit's [Platform Integration Policy](../README.md#platform-integration-policy) pairs SoundKit's deterministic containers, seek indexing, and preroll filtering with OS GPU hardware decode (VideoToolbox, WebCodecs, D3D11VA) whenever available.

3. **AV2 v1.0.0 full-profile pixel decode (`soundkit-av2`).**
   AOM finalized AV2 v1.0.0 in May 2026 with ~5× the decode tool complexity of AV1. `soundkit-av2` establishes SoundKit's zero-dependency, `#![forbid(unsafe_code)]` pure-Rust AV2 core (OBU/`av2C` framing, Sequence/Frame Headers, 256×256 superblock & CCSO/GDF metadata, multi-tile group splitting, AV2 `SeekPrerollFilter` classification, 15-bit multisymbol EC range coding, and intra/transform kernels); full-profile inter-frame pixel decoding with CCSO/GDF/warped-motion bit-exact conformance will expand incrementally as public AV2 v1.0.0 conformance bitstreams mature.

4. **Security boundary on untrusted media.**
   Media parsers and decoders are historically among the highest-severity CVE surfaces in browsers, phones, and servers (out-of-bounds writes, integer-overflow allocations, use-after-free). Enforcing `#![forbid(unsafe_code)]` plus bounded pre-allocation checks across demuxers, codecs, GIF, and HDR scalers means untrusted media files cannot trigger memory corruption — even on native server or desktop deployments — without sacrificing speed.

---

## 6. Reproducing the Benchmarks and Verification

All benchmarks live in `soundkit-container-bench` and compile with `#![forbid(unsafe_code)]`:

```sh
# 1. Build all pure-Rust benchmark binaries in release mode
cargo build --release -p soundkit-container-bench \
  --bin video-container-bench \
  --bin mezzanine-bench \
  --bin gif-bench \
  --bin scale-bench \
  --bin e2e-seek-bench

# 2. Verify zero C codec library dependencies (macOS)
otool -L \
  target/release/video-container-bench \
  target/release/mezzanine-bench \
  target/release/gif-bench \
  target/release/scale-bench

# 3. Run all 134 release unit tests across the 7 zero-unsafe crates
cargo test --release \
  -p soundkit-audio-demux \
  -p soundkit-webm \
  -p soundkit-prores \
  -p soundkit-dnx \
  -p soundkit-gif \
  -p soundkit-video \
  -p soundkit-image-ops
```

Example benchmark invocations (supply your own 4K MP4/MKV/MOV, GIF, and 10-bit `yuv420p10le` raw test files):

```sh
# Container probe & random-access seek
target/release/video-container-bench mp4-probe /path/to/4k_h264.mp4 50
target/release/video-container-bench mp4-seek  /path/to/4k_h264.mp4 20.0 5000
target/release/video-container-bench mkv-probe /path/to/4k_hevc.mkv 50
target/release/video-container-bench mkv-seek  /path/to/4k_hevc.mkv 20.0 50

# 4K Mezzanine codecs (1T and 10T, plus raw-frame parity check against FFmpeg)
target/release/mezzanine-bench prores /path/to/4k_prores_422hq.mov 1 24
target/release/mezzanine-bench prores /path/to/4k_prores_422hq.mov 10 24
target/release/mezzanine-bench dnx    /path/to/4k_dnxhr_hqx10.mov 1 24
target/release/mezzanine-bench dnx    /path/to/4k_dnxhr_hqx10.mov 10 24
target/release/mezzanine-bench verify prores /path/to/4k_prores_422hq.mov /path/to/ffmpeg_frame0.raw

# GIF decode (1T and 10T, printing exact FNV-64 hash over all composited BGRA frames)
target/release/gif-bench 1 10 /path/to/animation.gif
target/release/gif-bench 10 10 /path/to/animation.gif

# 4K 10-bit HDR planar YUV scaling (verifies 0 diffs vs exact scalar Q14 reference)
target/release/scale-bench /path/to/4k_yuv420p10le_1frame.raw 1 25
target/release/scale-bench /path/to/4k_yuv420p10le_1frame.raw 10 25

# End-to-end cold open + seek + decode + 4K->1080p Lanczos3 BGRA thumbnail + seek preroll stats
target/release/e2e-seek-bench /path/to/corpus_dir 10
```
