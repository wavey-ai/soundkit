# Video Stack Engineering Log (December 2026)

This document records the architecture changes, benchmark findings, methodology corrections, SHA-256 verification results, licensing tradeoffs (MIT vs. LGPL-2.1+), and forward engineering decision points for SoundKit's pure-Rust video, mezzanine, GIF, HDR scaling, hardware scrubbing, and AV2 stack.

---

## 1. Chronological Summary of Changes

| Phase / Commit | Scope | Key Deliverables |
| --- | --- | --- |
| Phase 1 (`c34ece9` & prior) | Zero-`unsafe` containers, mezzanine codecs, GIF, HDR scaling | `Mp4FastIndex` (`soundkit-audio-demux`), `MatroskaFastIndex` (`soundkit-webm`), `soundkit-prores` (4.5 KiB compile-time Golomb-Rice LUT + `ac_mask`), `soundkit-dnx` (`OnceLock` VLC cache + 8-lane IDCT), `soundkit-gif` (16-byte cache-packed LZW + parallel frame decode), `soundkit-image-ops::yuv_scale` (60 KiB L1D ring buffer, Q14 symmetric Lanczos3/Bicubic/Bilinear + PQ/HLG LUTs), and `docs/SAFE_RUST_MEDIA_PERFORMANCE.md`. |
| Phase 2 (`53e2caa`) | Pure-Rust 4K inter-frame optimization, hardware scrubbing, AV2 v1.0.0 core | Multi-threaded `VideoDecoder::with_threads` across AV1 (`rusty_av1d` CDEF + Wiener optimizations), HEVC (`rust_h265` `#![forbid(unsafe_code)]`, interior slice MC fast paths, reusable `McScratch`, `PictureState` buffer recycling, parallel deblock/SAO), and H.264 (`rusty_h264-decoder` row-progress frame-MT enabled by default after fixing DPB snapshot order, IDR GOP isolation, and submit-side `frame_num` tracking). Added `soundkit-video-hw` (macOS VideoToolbox + pure-Rust COM Windows D3D11VA, zero C files) and `soundkit-av2` (zero-dep `#![forbid(unsafe_code)]` AOM AV2 v1.0.0 OBU/header/tile/EC/intra core). |
| Phase 3 (`1fa8833`) | Bit-exact ProRes IDCT, `dump-raw` SHA-256 parity, clean baseline audit | Updated `soundkit-prores` `idct_and_put` to exact 10-bit and 12-bit integer IDCT constants with compile-time shift/clamp branches (achieving `0` pixel diffs across all 48/36 frames AND ~2× speedup on 422 HQ). Added streaming `dump-raw` mode to `mezzanine-bench` and `interframe-bench` for direct `shasum -a 256` comparison against `ffmpeg -f rawvideo -`. Replaced earlier skewed C baseline measurements with clean AC-power, zero-hash-in-timer back-to-back measurements. |
| Phase 4 (`eff6b25` → `6248946`) | HEVC row-sync Frame-MT, H.264 GOP-parallel MT, ProRes/DNxHR work-stealing, EC2 ARM64 & AMD64 verification | Added zero-`unsafe` row-synchronized Frame-MT (`vendor/rust_h265/src/frame_mt.rs`), zero-copy GOP-parallel H.264 MT (`vendor/rusty_h264-decoder/src/frame_mt.rs`), 2-row dynamic work-stealing in `soundkit-prores` & `soundkit-dnx` + `soundkit_dnx::decode_frame_into`, and pinned `oxideav-aac` rev for clean fresh clones. Verified across dedicated idle 16-vCPU Linux ARM64 (Graviton4 `c8g.4xlarge`) and AMD64 (EPYC 9R14 `c7a.4xlarge`): **6/6** multi-frame SHA-256 parity on both architectures, **955.7 fps** (ARM64) / **764.5 fps** (AMD64) 4K ProRes 422 HQ, **765.3 fps** / **655.2 fps** 4K ProRes 4444, **618.3 fps** / **521.9 fps** 4K DNxHR HQX, **126.7 fps** 4K10 HEVC on AMD64 16T (1.22× faster than FFmpeg 9.1), **1,508 fps** 4K10 Lanczos3 BGRA on AMD64 16T, **4.19 GP/s** 1080p GIF on ARM64 16T, and **394/394** (ARM64) + **389/389** (AMD64) pure-Rust audio crate tests passing. |
| Phase 5 (`cd678ee` + H.264 Frame-MT & NEON deblock pass) | Zero-`unsafe`-added SIMD kernel optimization across AV1, HEVC, and H.264 + true row-synchronized intra-GOP H.264 Frame-MT + focused README rewrite | Optimized `vendor/rusty_av1d` (pair-accumulated `[i16; 8]` CDEF, ring-buffered `i16` MC & symmetric Wiener, 4-lane `V4` ITX with anti-diagonal `eob` bounding & const-generic `NZ` pruning, row-slice loopfilter), `vendor/rust_h265` (stack-only intra, specialized 8-tap MC, 4-lane `V4` ITX, branchless CABAC renorm & row-slice deblock), and vendored `vendor/rusty_h264-common` + `vendor/rusty_h264-decoder` (const-width `i16` 6-tap MC, panic-free `.max().min()` 8-lane NEON luma/chroma deblocking, branchless `decode_bypass` + `#[cold]` CABAC `refill`, `WeightTable` identity skip/coalescing, and true row-synchronized intra-GOP Frame-MT with MV-exact `luma_guard_mv`/`chroma_guard_mv`, incremental colocated `ready_motion_rows`, and worker `Decoder` reuse). Verified on 64-vCPU AWS Graviton3 (`m7g.16xlarge`, 215/215 release tests passing, 100% SHA-256 exact vs. Clang 18 Upstream FFmpeg 9.1 `--enable-libdav1d`): 4K AV1 reaches **53–58% of `libdav1d` NEON** (`28.97 / 107.40 / 136.66 fps` vs. `54.51 / 192.95 / 237.08 fps`), 4K10 HEVC reaches `0.61–0.63×` on ARM64 (`13.99 / 110.01 fps` vs. `22.82 / 173.74 fps`), and 4K H.264 jumped from `9.10 / 33.09 / 33.85 fps` to **`11.57 / 86.16 / 97.68 fps`** (1T/16T/32T, **`0.43× / 0.29× / 0.21×`** vs. `27.19 / 298.72 / 468.93 fps`, **2.6–2.9× faster MT** on 2-GOP Tears of Steel). Rewrote `README.md` around streaming/pipeline architecture, one unified support matrix, and verified EC2 benchmarks. |

---

## 2. Benchmark Methodology Audit & Corrections

During external technical review of our initial M4 mezzanine numbers, two measurement flaws were identified and immediately corrected:

1. **In-timer hashing skew in the external C reference harness**:
   - The initial C FFmpeg comparison for ProRes and DNxHR used an external C benchmark runner whose `cmd_decode` loop ran a scalar byte-by-byte FNV-64 hash over the first **16 full 4K 10/12-bit frames (500–750 MB)** *inside* FFmpeg's timed loop, while SoundKit's `mezzanine-bench` hashed those frames during warmup *outside* the timed loop.
   - This made FFmpeg's ProRes/DNxHR baseline appear artificially low (`2–19 fps` 1T).
   - Audit confirmed that container open/seek, GIF, and `swscale` benchmarks all hashed *outside* their timed loops and were unaffected.
2. **Power-mode consistency**:
   - All comparative benchmarks must run back-to-back on **AC power (`lowpowermode 0`)**, pre-loaded in-memory packets, median of 5 rounds, with **zero hashing inside timed loops** and out-of-band cryptographic SHA-256 verification.
3. **4444 vs. 422 HQ inversion**:
   - Prior to commit `1fa8833`, `soundkit-prores` ran slightly faster on 4K ProRes 4444 than 4K ProRes 422 HQ because runtime `bit_depth` shifts inside `idct_and_put` blocked LLVM auto-vectorization on the non-DC IDCT path (which 422 HQ hit more frequently than 4444's sparser chroma blocks).
   - Specializing the 10-bit and 12-bit IDCT paths with compile-time constants (`CSHIFT`, `MIN_V`, `MAX_V`) resolved both the pixel ±1 LSB variance and the speed inversion: 422 HQ now runs cleanly faster than 4444 (`119.54 / 475.89 fps` vs. `94.68 / 426.99 fps`).

---

## 3. Verified Apple M4 Scorecard & SHA-256 Parity

All numbers below were measured back-to-back on Apple M4 (`macOS ARM64`, AC power, `lowpowermode 0`, zero hashing in timer) against **Stock Upstream FFmpeg 9.1** (`0cad0744d7`, Clang 21) and **Homebrew FFmpeg 9.1** (C + NEON / `libdav1d`), with **100% multi-frame SHA-256 bit-exactness** verified via `dump-raw | shasum -a 256` against `ffmpeg -v error -i <file> -frames:v <N> -f rawvideo - | shasum -a 256`:

### 3.1 Throughput & Latency

| Workload | Stock FFmpeg 9.1 (C + NEON) | SoundKit Safe Rust (`#![forbid(unsafe_code)]`) | Result |
| --- | ---: | ---: | --- |
| 4K60 H.264 MP4 open/probe | `25.68 ms` | **`0.0548 ms`** | **469× faster** |
| Cue-less 4K60 HEVC MKV seek (`@20s`) | `17.58 ms` | **`0.1774 ms`** | **99× faster** |
| 4K ProRes 422 HQ 10-bit (1T / 10T, 48f) | `71.79` / `403.65 fps` (Up) · `66.87` / `361.15 fps` (HB) | **`119.54`** / **`475.89 fps`** | **1.67× / 1.18× faster** (Up) |
| 4K ProRes 4444 12-bit (1T / 10T, 36f) | `51.78` / `273.00 fps` (Up) · `48.12` / `203.51 fps` (HB) | **`94.68`** / **`426.99 fps`** | **1.83× / 1.56× faster** (Up) |
| 4K DNxHR HQX 10-bit (1T / 10T, 48f) | `51.48` / `224.58 fps` (Up) · `50.78` / `254.00 fps` (HB) | **`70.29`** / **`285.80 fps`** | **1.37× / 1.27× faster** (Up) |
| 1080p 256-color GIF (1T / 10T, 24f) | `261.18 ms` (FF9.1) · `105.88 ms` (Wuffs) | **`71.88 ms`** / **`17.20 ms`** | **3.6–15.2× vs. FF9.1** · **1.5–6.2× vs. Wuffs** |
| 4K10 → 1080p BGRA Lanczos3 (1T / 10T) | `41.51 ms` (FF9.1 `swscale` 1T) | **`4.593 ms`** / **`1.372 ms`** | **9.04× (1T) / 30.3× (10T) faster** |
| 4K HEVC HDR10 10-bit (1T, 16f) | `42.11 fps` (HB FF9.1) | **`49.31 fps`** | **1.17× faster (1T)** |
| 4K HEVC HDR10 10-bit (10T, 16f) | **`146.57 fps`** (HB FF9.1) | `51.63 fps` | `0.35×` (no HEVC frame-MT yet) |
| 4K AV1 8-bit (1T / 10T, 32f) | **`91.23`** / **`326.33 fps`** (`libdav1d` ASM) | `27.67` / `117.56 fps` | `0.30×` / `0.36×` |
| 4K H.264 High (1T / 10T, 60f) | **`104.46`** / **`443.11 fps`** (HB FF9.1) | `29.65` / `47.40 fps` | `0.28×` / `0.11×` |
| 4K Hardware Scrubbing (`soundkit-video-hw`) | — | **`2.43 ms`** (4K10 HEVC) · **`4.40 ms`** (4K H.264) | Live Apple Silicon VideoToolbox + D3D11VA COM |

### 3.2 Full Multi-Frame SHA-256 Digests (FFmpeg 9.1 == SoundKit 1T == SoundKit 10T)

| Codec & Pixel Format | Clip & Frames (Raw Volume) | Verified `shasum -a 256` |
| --- | --- | --- |
| ProRes 422 HQ (`yuv422p10le`) | `real_4k_prores_422hq.mov`, 48f (1.59 GB) | `e46ab66dba92db459e0d87b1b1cb699211341e08802aa47bc7c79d69b703613f` |
| ProRes 4444 (`yuv444p12le`) | `real_4k_prores_4444.mov`, 36f (1.79 GB) | `5ab181b9fd0cc027b5d1a2564722d926b91b2c005b4b42e7c7045dc616ea3ef2` |
| DNxHR HQX (`yuv422p10le`) | `real_4k_dnxhr_hqx10.mov`, 48f (1.59 GB) | `549ddd2143094446cb8dd6f72ffec99c9c13406908adb0d5ccbe0fbec7663ab6` |
| H.264 High (`yuv420p`) | `jf_4k_avc_40m.mp4`, 60f (746 MB) | `330aa9467ef9e5406976aa939bd9c28b80d42e328a69691cf1685bfe9077daf3` |
| HEVC HDR10 (`yuv420p10le`) | `jf_4k_hevc_hdr10_40m.mp4`, 16f (398 MB) | `5e6107d268bf0265d05fc51bfca171544577b722b3f18fa6e87236a4b12e088c` |
| AV1 Main (`yuv420p`) | `real_4k_av1_8b.mp4`, 32f (398 MB) | `a72910b6006d7e9725f2380cce53482df1017a3443f40a9b277fb66f91d681c4` |

---

## 4. Licensing Comparison: MIT (SoundKit) vs. LGPL-2.1+ (FFmpeg)

Beyond performance and memory safety, the licensing boundary between **MIT** (`LICENSE-MIT` in SoundKit) and **LGPL-2.1+** (standard FFmpeg / LGPL C forks) directly affects how applications ship across desktop, mobile, server, and WebAssembly targets:

| Dimension | MIT (SoundKit pure-Rust crates) | LGPL-2.1+ (FFmpeg / C codec libraries) |
| --- | --- | --- |
| **Static linking into closed-source binaries** | **Unrestricted** — keep the copyright/license notice. Single static binary on macOS, Windows, Linux, iOS, and WASM. | **Triggers relinking obligation** — you must ship object files / unlinked `.o`/`.a` artifacts or switch to dynamic linking (`.dylib`/`.so`/`.dll`) so end users can swap in a modified LGPL build. |
| **WebAssembly (`wasm32-unknown-unknown`)** | **Native fit** — `cargo build --target wasm32-unknown-unknown` bundles cleanly into a single `.wasm` module with zero compliance friction. | **Awkward / high-friction** — WASM modules are statically linked single binaries; complying with LGPL-2.1+ relinking requires distributing linkable bitcode/objects + build scripts or keeping the WASM module open/re-linkable. |
| **iOS / App Store / sandboxed mobile apps** | **Unrestricted** — static Rust crates link directly into the app binary. | **Complex** — iOS App Store code-signing and static-linking rules conflict with user-relinkable dynamic libraries unless special dynamic framework packaging + object distribution is maintained. |
| **Upstream modification obligations** | Optional — improvements may be kept internal or contributed upstream freely. | **Copyleft on the library** — any modifications to LGPL-2.1+ library files distributed to users must be published under LGPL-2.1+ along with build scripts. |
| **Reverse-engineering / debugging clause** | None. | LGPL-2.1+ Section 6 requires permitting user modification and reverse engineering for debugging changes to the LGPL portion. |
| **GPL escalation risk** | None in pure-Rust crates (optional native C fallbacks like LAME/FDK/AMR are feature-gated and explicitly documented). | Easy to accidentally pull in `--enable-gpl` components (`libx264`, `libx265`, certain filters), converting the entire linked binary to **GPL** unless audited carefully. |
| **Build & supply-chain footprint** | Pure `cargo` build (`0` C/C++ compilers, `0` `build.rs` scripts on core video crates, `#![forbid(unsafe_code)]`). | Requires C toolchain, `configure`/`make`/assemblers (`nasm`/`gas`), cross-compilation sysroots, and ongoing CVE patching for C memory-safety bugs. |

**Bottom line:** Both MIT and LGPL-2.1+ are genuine open-source licenses, and LGPL-2.1+ works well for dynamically linked desktop C/C++ applications. MIT + zero-`unsafe` pure Rust removes static-linking, WASM, iOS App Store, relinking-compliance, and C memory-safety burdens simultaneously.

---

## 5. Engineering Decision Points

### Decision 1: Require Exact SHA-256 Parity Across All Decoders (Not ±1 LSB Tolerance)
- **Context:** ProRes initially matched FFmpeg within `max_diff=1` (`0` diffs `> 1`, ~86.5 dB), which is technically within SMPTE IDCT tolerance, but prevented cryptographic SHA-256 parity claims.
- **Decision:** Aligned `soundkit-prores`'s 10-bit and 12-bit integer IDCT constants (`W1..W7`, `RSHIFT`, `CSHIFT`, `CROUND`, and `+8192` pre-column bias) with exact reference integer arithmetic.
- **Outcome:** Achieved **0 pixel diffs across all 48 frames (422 HQ) and 36 frames (4444)** AND unlocked LLVM NEON auto-vectorization via compile-time shifts, increasing 422 HQ throughput by ~2×. Standard policy going forward: every decoder ships a `dump-raw` verification path tested for exact SHA-256 match against FFmpeg 9.1.

### Decision 2: Empirical Benchmarking — Reverted Regressions
Three tempting micro-optimizations were tested, measured to regress, and reverted rather than kept on intuition:
1. **16-wide horizontal Lanczos3 + fused vertical/BGRA (`yuv_scale.rs`)**: Regressed `4.59 ms → 8.93 ms` (1.94× slower) due to NEON vector register spilling. Kept 8-wide.
2. **2-code burst LZW loop (`soundkit-gif`)**: Regressed `71.88 ms → 87.5 ms` (1.22× slower) due to instruction-cache bloat and branch misprediction. Kept tight 1-code loop.
3. **Inline MC refactor (`vendor/rusty_av1d/src/mc.rs`) & `itx`/`loopfilter` closure/span rewrite**: Regressed AV1 decode throughput (`mc.rs` 14.0 → 13.0 fps; `itx`/`loopfilter` closure monomorphization + wide `DisjointMut` spans). Reverted immediately; kept the verified `cdef.rs` + `looprestoration.rs` wins.

### Decision 3: Raw CPU Inter-Frame Roadmap (HEVC vs. H.264 vs. AV1)
Based on the freshly measured M4 Stock FFmpeg 9.1 baselines:
- **Pursue next (High ROI): Frame-MT for `vendor/rust_h265` (4K 10-bit HDR10 HEVC).**
  - Our `#![forbid(unsafe_code)]` HEVC decoder is **already 1.17× faster than FFmpeg 9.1 at 1T** (`49.31` vs. `42.11 fps`).
  - Adding frame-level multithreading (concurrent frame workers with CTU row-progress synchronization on reference pictures) is projected to scale 10T from `51.6 fps` to **`~180–250+ fps`**, surpassing FFmpeg 9.1's `146.6 fps` in zero-`unsafe` Rust.
- **Selective optimization (Medium ROI): `vendor/rusty_h264-decoder` 10T scaling.**
  - Current 1T→10T scaling is only `1.6×` (`29.65 → 47.40 fps`) vs. FFmpeg's `4.2×` (`104.46 → 443.11 fps`). Reducing frame-MT synchronization overhead and per-macroblock heap churn can realistically reach `~200–300 fps` at 10T, though beating FFmpeg's 20-year-old hand-written ARM64 NEON H.264 in zero-`unsafe` Rust is not expected.
- **Explicit non-goal: Out-assembling `libdav1d` in zero-`unsafe` CPU Rust.**
  - `libdav1d` (`91.2 / 326.3 fps`) relies on hundreds of hand-tuned ARM64 NEON `.S` kernels. Even Memory-Safety Rust ports (`rav1d`) retain `dav1d` assembly to match it. SoundKit's pure-Rust `rusty_av1d` (`117.6 fps` 10T, bit-exact) serves WASM and headless/sandboxed CPU fallback cleanly, while interactive 4K/8K playback on native devices routes through `soundkit-video-hw`.

### Decision 4: Isolate OS Hardware FFI in `soundkit-video-hw`
- **Decision:** Keep `soundkit-video` strictly `#![forbid(unsafe_code)]` (WASM-safe and memory-safe), and house OS GPU driver bindings (`VideoToolbox` on macOS, pure-Rust COM `D3D11VA` on Windows, zero C source files) in a dedicated `soundkit-video-hw` crate that reuses a `#![forbid(unsafe_code)]` scrubbing engine (`HwScrubSession`, strict-FIFO `HwSurfacePool`, `Mp4FastIndex`, and `SeekPrerollFilter`).
- **Outcome:** Live Apple Silicon Media Engine scrubbing delivers `2.43 ms` (4K10 HEVC) and `4.40 ms` (4K H.264) while keeping the entire core decode/demux workspace zero-`unsafe`.

### Decision 5: Incremental Clean-Room AV2 (`soundkit-av2`)
- **Decision:** Ship a zero-dependency, `#![forbid(unsafe_code)]` AOM AV2 v1.0.0 core (OBU/`av2C` framing, Sequence/Frame Headers, 256×256 superblock & CCSO/GDF metadata, tile splitting, `SeekPrerollFilter` integration, 15-bit multisymbol EC range coder, and intra/transform kernels) targeting native + `wasm32-unknown-unknown`, expanding full inter-frame pixel decode as public v1.0.0 conformance bitstreams stabilize.
