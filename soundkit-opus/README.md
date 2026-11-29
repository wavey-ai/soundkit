# soundkit-opus

This package provides SoundKit's authored native Opus codec and incremental
streaming APIs.

`Encoder` and `Decoder` are the production 48 kHz CELT codec types. They
implement SoundKit's packet traits directly and write into caller-owned
storage; there is no codec wrapper in front of them. `OpusEncoder` and
`OpusDecoder` are zero-cost type aliases retained for existing callers.

Use `OpusStreamEncoder` and `OpusStreamDecoder` when PCM or compressed bytes
arrive in arbitrary chunks. The stream format is `OpusHead` followed by
little-endian `u16` packet lengths.

The SoundKit encoder uses `OPUS_APPLICATION_AUDIO` and CBR by default.

The current production target is 48 kHz stereo audio with 5 ms frames. The main bitrate range is 192-320 kb/s.

The authored decoder accepts 48 kHz CELT packets directly. SILK, hybrid, FEC,
and mode transitions are currently rejected explicitly; no external Opus
decoder or hidden compatibility fallback exists in any feature graph.

## Results

### Native Apple Silicon (AArch64) vs C `libopus 1.6.1`

Measured with `raw_celt_bench` (`RUSTFLAGS="-C target-cpu=native"`) and `tools/raw_celt_bench.c` (`cc -O3 -DNDEBUG -mcpu=native` linked against Homebrew `opus 1.6.1`) on 48 kHz stereo 4-second fixtures (minimum of 3 alternating rounds, 15–25 repeats per round), plus apples-to-apples same-packet cross-decoding via `raw_celt_decode_dump` / `tools/raw_celt_decode_dump.c`:

| Operating point | Rust enc | C `libopus 1.6.1` enc | Enc vs C | Rust dec | C `libopus 1.6.1` dec | Dec vs C | Rust SNR | C SNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 ms 256 kb/s VBR (i24) | 30.00 ms | 43.31 ms | **1.44x (-30.7%)** | 12.55 ms | 14.01 ms | **1.12x (-10.4%)** | 36.82 dB | 36.77 dB |
| 20 ms 320 kb/s VBR (i24) | 29.26 ms | 46.08 ms | **1.57x (-36.5%)** | 12.26 ms | 16.70 ms | **1.36x (-26.6%)** | 38.88 dB | 38.98 dB |
| 20 ms 192 kb/s CBR (i24) | 23.89 ms | 35.19 ms | **1.47x (-32.1%)** | 7.92 ms | 11.79 ms | **1.49x (-32.9%)** | 33.28 dB | 33.25 dB |
| 20 ms 256 kb/s VBR (i16) | 23.05 ms | 40.79 ms | **1.77x (-43.5%)** | 8.11 ms | 12.01 ms | **1.48x (-32.4%)** | 36.81 dB | 36.76 dB |
| 20 ms 256 kb/s RLD (i24) | 17.18 ms | 30.17 ms | **1.76x (-43.1%)** | 6.79 ms | 10.59 ms | **1.56x (-35.9%)** | 36.82 dB | 36.68 dB |
| 10 ms 256 kb/s VBR (i24) | 15.47 ms | 24.51 ms | **1.58x (-36.9%)** | 5.60 ms | 7.96 ms | **1.42x (-29.6%)** | 35.19 dB | 35.41 dB |
| 5 ms 256 kb/s VBR (i24) | 17.06 ms | 26.88 ms | **1.58x (-36.5%)** | 4.80 ms | 7.08 ms | **1.47x (-32.2%)** | 34.86 dB | 34.82 dB |
| 2.5 ms 256 kb/s VBR (i24) | 32.59 ms | 44.41 ms | **1.36x (-26.6%)** | 6.58 ms | 9.66 ms | **1.47x (-31.9%)** | 32.71 dB | 32.52 dB |
| 20 ms 256 kb/s RLD tone (i24) | 16.77 ms | 22.61 ms | **1.35x (-25.8%)** | 4.75 ms | 6.13 ms | **1.29x (-22.6%)** | 46.43 dB | 44.72 dB |

On identical packet streams (same-packet i24 cross-decode, 25 repeats × 4 s):

| Operating point | Rust-produced packets (Rust vs C dec) | C-produced packets (Rust vs C dec) |
| --- | ---: | ---: |
| 20 ms 256 kb/s VBR | **1.33x** (`4.54 ms` vs `6.04 ms`, `-24.9%`) | **1.38x** (`4.47 ms` vs `6.18 ms`, `-27.7%`) |
| 20 ms 320 kb/s VBR | **1.35x** (`5.35 ms` vs `7.20 ms`, `-25.7%`) | **1.43x** (`5.36 ms` vs `7.68 ms`, `-30.3%`) |
| 10 ms 256 kb/s VBR | **1.29x** (`7.50 ms` vs `9.68 ms`, `-22.5%`) | **1.28x** (`8.19 ms` vs `10.48 ms`, `-21.8%`) |
| 5 ms 256 kb/s VBR | **1.24x** (`5.32 ms` vs `6.59 ms`, `-19.3%`) | **1.31x** (`4.90 ms` vs `6.40 ms`, `-23.4%`) |
| 2.5 ms 256 kb/s VBR | **1.56x** (`8.42 ms` vs `13.11 ms`, `-35.8%`) | **1.47x** (`19.96 ms` vs `29.43 ms`, `-32.2%`) |

Standard HQ CELT uses single-rounding AArch64 NEON FMA FFT/MDCT kernels, an 8.5 KB L1-resident ragged CWRS table with branchless `csel` decode, register-resident NEON PVQ pulse search, O(1) `bits_to_pulses` and reciprocal-multiply entropy coding, and 4-frame NEON stereo i24 deemphasis while keeping full RFC 6716 packet interoperability with C `libopus` (Opus Custom 1 ms retains exact non-FMA scalar order for byte-for-byte libopus parity).

### Prior x86-64, WASM, and Perceptual Quality Reports

On the isolated Emerald Rapids host, the authored encoder used 1.19-2.36%
less time than trunk libopus across the 5 ms native matrix.

The corrected same-packet i24 decoder gate feeds byte-identical packets to
both decoders. At 192 kb/s constrained VBR across four music sources,
SoundKit was 0.51% slower on C-produced packets, 0.30% faster on
SoundKit-produced packets, and 0.10% slower combined: native parity within
run-to-run noise. The 40 alternating pairs consumed identical packet counts
and bytes.

The earlier 1.50-4.64% decoder result used each implementation's own encoded
packets. It remains useful as an end-to-end measurement but is not the decoder
performance gate because constrained-VBR bitstreams differ.

Read the [native performance report](performance-results/2026-08-24-native-48k/README.md) for the complete method and matrix.

In WebAssembly, the encoder used 3.44-3.59% less time than trunk libopus on
x86-64 and 0.82-0.88% less on Graviton3. The decoder used 2.82-3.70% and
0.64-0.74% less time. Read the
[wasm performance report](performance-results/2026-10-20-wasm-48k/README.md).

The encoder changes four libopus decision constants. Over 360 paired 10-second
items at 96-320 kb/s, CBR and constrained VBR, Rust scored higher than trunk
libopus. The PEAQ advanced Distortion Index was 0.0118 higher, and the ViSQOL
MOS-LQO was 0.0025 higher. Read the
[encoder tuning report](quality-results/2026-10-20-encoder-tuning/README.md).

`set_vbr_constraint(false)` selects unconstrained VBR. A drift correction holds
its long-term rate at the target. Constrained VBR scored higher and remains
the default.

Before the encoder changes, the 2026-08-25 four-source test scored Rust at
4.5731 MOS-LQO and trunk libopus at 4.5724.

Read the [2026-08-25 perceptual quality report](quality-results/2026-08-25-soundkit-diverse-v1-5ms/README.md) for the complete results and limits.

## Opus Custom: 1, 1.33 and 1.5 ms frames

Opus Custom is libopus's API for CELT modes with frame sizes that standard
Opus does not have. `Encoder::new_custom` and `Decoder::new_custom` add the
48, 64 and 72-sample modes at 48 kHz (1, 1.33 and 1.5 ms). The SoundKit
constructors and `Decoder::new_for_frame_count` choose a custom mode from
the frame size, so `OpusEncoder::new(48000, 16, 2, 48, 320000)` builds a
1 ms encoder.

A 1 ms frame cuts the frame plus codec delay from 5 ms at 2.5 ms frames to
2 ms. Packets use the `opus_custom_encode` format, and the decoder conceals
lost packets. With their default libopus arithmetic and decision constants,
the Rust packets and decoded PCM equal libopus's custom encoder and decoder
byte for byte and sample for sample in 3480 interop cases. Standard Opus
streams keep SoundKit's tuned encoder and their output is unchanged.

For the low-latency lane, the [SoundKit frame-size study](quality-results/2026-11-21-opus-custom-frames/README.md)
selected 1 ms at 320 kb/s CBR with signalling enabled. In a separate
[comparison against standard C Opus 2.5 ms](quality-results/2026-11-26-opus-1ms-vs-libopus/README.md),
Rust at 1 ms needed 64–72 kb/s more to match the mean advanced PEAQ score.
Basic PEAQ still favoured C at those rates. Standard 2.5 ms Opus is the
setting for fMP4, Ogg, WebRTC and other standard Opus players.

Read [CODEC.md](CODEC.md) for the codec API, support limits, and benchmark commands.

## Repository history

SoundKit imported the complete earlier codec history without squashing it. See [HISTORY.md](HISTORY.md) for migration details.
