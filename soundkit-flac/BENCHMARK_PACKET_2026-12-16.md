# FLAC packet performance on 16 December 2026

SoundKit processed 5 ms stereo packets with 24-bit samples on one CPU thread.
On Apple M4, Balanced mode at 48 kHz reached **3.73× libFLAC encode throughput and 3.09× decode throughput** on music.
At 96 kHz it reached **3.76× encode and 3.60× decode**.
The same profile on Linux reached **2.84–2.87× encode and 3.00–3.24× decode** on the generated signals.

These figures cover raw packets. Whole-file streams and the Maximum profile use different paths.
Only the mixed signal ran on both machines.

## Throughput

Each pair lists encode first and decode second. SoundKit times use microseconds per packet.
Each speed ratio divides the reference time by SoundKit time. A ratio of 2× means twice the throughput.
The baseline uses SoundKit commit `2b4c1f2` with the same timing code.

| CPU | Input | Profile | kHz | SoundKit µs | vs libFLAC | vs FFmpeg | vs baseline |
|---|---|---|---:|---:|---:|---:|---:|
| M4 | Music | Balanced | 48 | 0.987 / 0.877 | 3.73× / 3.09× | 7.48× / 2.72× | 1.28× / 1.65× |
| M4 | Music | Balanced | 96 | 1.827 / 1.577 | 3.76× / 3.60× | 6.54× / 2.96× | 1.41× / 1.59× |
| M4 | Music | Realtime | 48 | 0.709 / 0.841 | 3.55× / 3.01× | 7.10× / 2.78× | 1.37× / 1.67× |
| M4 | Music | Realtime | 96 | 1.354 / 1.591 | 3.34× / 3.52× | 6.53× / 2.77× | 1.34× / 1.52× |
| M4 | Speech | Balanced | 48 | 0.983 / 0.800 | 3.52× / 3.39× | 6.58× / 2.85× | 1.15× / 1.50× |
| M4 | Speech | Balanced | 96 | 1.782 / 1.418 | 3.46× / 3.41× | 6.69× / 3.05× | 1.14× / 1.53× |
| M4 | Speech | Realtime | 48 | 0.691 / 0.786 | 3.38× / 3.37× | 6.64× / 2.91× | 1.20× / 1.49× |
| M4 | Speech | Realtime | 96 | 1.239 / 1.371 | 3.35× / 3.42× | 7.06× / 3.16× | 1.25× / 1.57× |
| M4 | Mixed | Balanced | 48 | 0.743 / 0.582 | 4.10× / 2.99× | 7.35× / 2.62× | 1.17× / 1.32× |
| M4 | Mixed | Balanced | 96 | 1.365 / 1.016 | 4.10× / 3.22× | 7.34× / 2.75× | 1.18× / 1.34× |
| M4 | Mixed | Realtime | 48 | 0.564 / 0.652 | 3.62× / 2.88× | 7.39× / 2.67× | 1.23× / 1.35× |
| M4 | Mixed | Realtime | 96 | 1.117 / 1.261 | 3.43× / 2.96× | 7.54× / 2.61× | 1.18× / 1.30× |
| EPYC | Mixed | Balanced | 48 | 1.342 / 1.048 | 2.87× / 3.00× | 8.27× / 2.89× | 3.10× / 1.33× |
| EPYC | Mixed | Balanced | 96 | 2.459 / 1.838 | 2.84× / 3.24× | 8.29× / 2.93× | 3.26× / 1.34× |
| EPYC | Mixed | Realtime | 48 | 1.126 / 1.188 | 2.54× / 2.80× | 7.62× / 2.90× | 2.43× / 1.31× |
| EPYC | Mixed | Realtime | 96 | 2.139 / 2.098 | 2.48× / 3.03× | 7.49× / 2.98× | 2.52× / 1.36× |

[Raw timing data](benchmarks/2026-12-16/times.csv) includes all five rounds, call counts and reference timings in nanoseconds per packet.

## Audio and packet sizes

Both C libraries decoded every SoundKit sample exactly. SoundKit also decoded both libraries’ packets exactly.
The tuned encoder matched the baseline bytes for every measured input.
The mixed PCM and each encoder’s packet hashes matched across both machines.

The table compares SoundKit’s payload size with each reference.
A positive value means more bytes. The calculation excludes the four-byte bundle length per packet.

| Input | Profile | kHz | SoundKit bytes | vs libFLAC | vs FFmpeg |
|---|---|---:|---:|---:|---:|
| Music | Balanced | 48 | 43,734,754 | +0.011% | -0.023% |
| Music | Balanced | 96 | 73,480,012 | +0.033% | -0.057% |
| Music | Realtime | 48 | 44,455,848 | +0.014% | +1.233% |
| Music | Realtime | 96 | 75,098,098 | +0.040% | -0.429% |
| Speech | Balanced | 48 | 413,901 | +0.345% | +0.137% |
| Speech | Balanced | 96 | 551,628 | +0.284% | -0.235% |
| Speech | Realtime | 48 | 422,037 | +0.353% | -0.046% |
| Speech | Realtime | 96 | 565,835 | +0.302% | -9.570% |
| Mixed | Balanced | 48 | 2,701,775 | +11.126% | +17.716% |
| Mixed | Balanced | 96 | 5,150,596 | +8.494% | +13.008% |
| Mixed | Realtime | 48 | 3,243,039 | +16.181% | +23.166% |
| Mixed | Realtime | 96 | 6,079,396 | +11.827% | +18.831% |

Sparse impulses account for most of the mixed signal’s size difference from libFLAC.
At 48 kHz Balanced, the 500 impulse packets account for about 205 KB of the 271 KB difference.
The previous encoder produced the same packets.
See the [payload sizes and SHA-256 hashes](benchmarks/2026-12-16/packets.csv). Bundle hashes include the length prefixes.

## Changes and checks

- The encoder calculates fixed predictor costs and residuals with AVX2 on compatible x86-64 processors.
  It packs pairs of Rice symbols and writes aligned verbatim samples directly.
- The decoder reads groups of Rice codes and reconstructs fixed predictions by adding successive differences.
- CRC-16 uses carryless multiplication on compatible Arm and x86-64 processors. Short inputs and other CPUs use the table implementation.
- Both machines passed 106 release library tests. The Mac also passed 85 documentation tests.
- The packet matrix tested 64 configurations per machine with 135 packets each.
  It covered both rates, one through eight channels, 16- and 24-bit samples, and both profiles.
  SoundKit decoded libFLAC packets. FFmpeg and libFLAC decoded SoundKit packets. Every sample matched.

## Method

Each codec used a persistent instance with 1,024 warmup calls.
The driver reversed the invocation order each round and timed complete passes over the input.
Each value is the median of five batch means. The test measures throughput. Tail latency requires per-call timing.
File I/O, startup and sample comparisons ran outside the timed loops.

All timed decoders read the same libFLAC packets, checked frame CRCs and produced interleaved, right-aligned 32-bit samples.
The libFLAC adapter used one `process_single` call per packet.
FFmpeg used the [native decoder](https://github.com/FFmpeg/FFmpeg/blob/master/libavcodec/flacdec.c) through libavcodec with `AV_EF_CRCCHECK` and `AV_EF_EXPLODE`.
Its timing includes conversion from high-aligned 24-bit samples.
Each encoder received its native PCM layout before timing.

Balanced used reference level 2. Realtime used level 0.
These levels select different coding decisions in each encoder.
SoundKit and libFLAC skipped whole-stream MD5. FFmpeg’s [native encoder](https://github.com/FFmpeg/FFmpeg/blob/master/libavcodec/flacenc.c) updates MD5 during encoding.
FFmpeg ratios therefore include that extra work.
The libFLAC encoder callback counted bytes without copying them. SoundKit reused an output buffer.

| Machine | System | Rust and Cargo | C compiler | libFLAC | FFmpeg |
|---|---|---|---|---|---|
| Apple M4 | macOS 27.2.1 arm64 | 1.100.0 | Apple Clang 21.0.0 | 1.5.0 | 9.1 |
| AMD EPYC 7713 | Debian 13 x86-64, dedicated four-vCPU Linode, CPU 2 | 1.100.1 | GCC 14.2.0 | 1.5.0 | 7.1.6 |

Both builds used an isolated Cargo workspace with `soundkit` and `soundkit-flac`.
A private dependency in another workspace member blocked offline resolution of the full workspace.
The builds used thin LTO, one code generation unit and the native CPU target.
The C adapters linked the installed system libraries.

- **Music** used 39,124 complete packets from the Westside confirmation master, or 195.62 seconds. The recording stayed on the Mac.
- **Speech** used the first 592 complete packets from the Tusk and Big wet stain fixtures in `soundkit-decoder/testdata/wav`.
  Each stereo channel mixed three parts of one voice with one part of the other.
- **Mixed** used 4,000 packets from `flac_packet_matrix_fixture`, including silence, tones, impulses, ramps and noise.
  Both machines used the same PCM bytes generated on the Mac.

## Reproduce the mixed test

Run from the repository root with the libFLAC and FFmpeg development packages installed.
To compare an older build, pass `--baseline PATH` to the driver. Build that revision with the same `flac_packet_bench.rs`.

```sh
set -eu
export RUSTFLAGS="-C target-cpu=native"
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
out=$(mktemp -d)
export CARGO_TARGET_DIR="$out/target"
cargo build --release -p soundkit-flac --example flac_packet_bench --example flac_packet_matrix_fixture
examples="$CARGO_TARGET_DIR/release/examples"
scripts=soundkit-flac/scripts
cpu=-march=native
if [ "$(uname -m)" = arm64 ]; then cpu=-mcpu=native; fi
cc -O3 "$cpu" "$scripts/libflac_frame_bench.c" $(pkg-config --cflags --libs flac) -lm -o "$out/enc"
cc -O3 "$cpu" "$scripts/libflac_packet_decode_bench.c" $(pkg-config --cflags --libs flac) -o "$out/dec"
cc -O3 "$cpu" "$scripts/ffmpeg_flac_packet_encode_bench.c" $(pkg-config --cflags --libs libavcodec libavutil) -o "$out/ffenc"
cc -O3 "$cpu" "$scripts/ffmpeg_flac_packet_bench.c" $(pkg-config --cflags --libs libavcodec libavutil) -o "$out/ffdec"
for rate in 48000 96000; do
  "$examples/flac_packet_matrix_fixture" "$rate" 2 24 balanced 4000 "$out/$rate.pcm" "$out/$rate.bundle"
done
python3 "$scripts/compare_packet_codecs.py" --soundkit "$examples/flac_packet_bench" \
  --enc "$out/enc" --dec "$out/dec" --ffenc "$out/ffenc" --ffdec "$out/ffdec" \
  --inputs "$out" --out "$out/results" --rounds 5 --iterations 78000
echo "$out/results"
bash "$scripts/check_packet_matrix.sh"
```
