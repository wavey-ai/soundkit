# soundkit-meter: the measures that matter for cutting a lacquer

30 December 2026. `cutting(stereo, rate)` gives seven figures for a whole piece: how much of
the bass is at the sides (three ways to say it), the correlation of the channels there, how
much there is from 8 to 16 kHz and from 16 to 20 kHz against 2 to 5 kHz, and how far the
sibilants stand out. They are figures and no verdict: there is no limit in the module.

## What ran, and where

One machine: Apple M4, macOS 27.2.1, rustc 1.100.0 (0ef1bc386, 2026-11-09). Three
targets: `aarch64-apple-darwin` natively, `x86_64-apple-darwin` through Rosetta 2, which
**stands in for a real x86-64 processor**, and `wasm32-wasip1` in Node v26.13.1 with its
built-in WASI.

| Command | Result |
|---|---|
| `cargo clippy -p soundkit-meter --all-targets --all-features --no-deps -- -D warnings` | passed |
| `cargo doc -p soundkit-meter --all-features --no-deps`, warnings as errors | passed |
| `cargo test -p soundkit-meter --release` | 78 passed, 0 failed, 45 ignored |
| the unit tests, the tests of this module and all golden files, without optimisation | 25 passed, 0 failed, 7 ignored |
| the known answers of this module and all golden files, in release, on x86-64 and wasm32 | passed |
| `cargo build -p soundkit-meter --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-meter -e normal` | `soundkit-dsp` and nothing else |

The ignored tests print golden files or need an outside program. The whole suite without
optimisation was not run again. The planted faults ran on arm64 only.

`golden/cutting.tsv` holds 6 digests, for noise at six rates from 8 to 192 kHz. They are met
on all three targets. SHA-256 of the file:
`37c5c906887fa4dd076da59dd024272ce8ad3e8585f7db5cc1f12b8397724308`. The golden files from
before are not touched, and are met too.

## Known answers

| Signal | Known answer |
|---|---|
| tones at the sides under 100 and under 150 Hz | shares of 0.0588 and 0.1398 |
| a tone turned by 0, 60, 90 and 180 degrees between the channels | a correlation of 1, 0.5, 0 and -1 |
| tones at 3, 12 and 18 kHz | -6.02 and -20.97 dB |
| a click, whose spectrum is flat | the number of bins of each band: 1,024, 2,731 and 1,365 |
| 40 clicks of known sizes, one 29.97 dB and one 30.03 dB under the loudest | 9.10 dB for the sibilance |
| a mono bass, a bass at the sides only | a share of 0 and no level; a share of 1 |
| the same signal 180 dB louder and 1,800 dB softer | the same figures |
| silence, short signals, low rates | `None`, for the figure that is missing and no other |
| a constant offset of one channel | counts as bass, half in the middle |

A second form in plain maths agrees on noise. 26 wrong versions of it are planted one at a
time, and every one is caught by a known answer.

A throwaway program outside the repository also changed one operator or one number of the
source at a time, at every second place. 61 changed versions compiled; the known answers catch 53.
The other 8 do nothing: edges moved by 1 Hz between two bins, limits that no signal reaches.

## Beside the program it replaces

An earlier program has stored its table of these seven figures for 8 mixes and 8 masters,
rounded to 2 to 4 decimals. The recordings are private and stay outside the repository. They
were read once, by a throwaway program.

- **For the 8 mixes all 56 figures come out as stored**, each to its last decimal. A ninth file, an
  earlier version of one of the mixes, differs in 6 of its 7 figures, as it should.
- **The 8 masters could not be compared.** Those at hand have other lengths than the
  table gives (by 0.06 to 0.38 s), so it was made from other files. The 32 rows of processed
  versions in the table were not compared either.

## What to know before it is used

- A constant offset counts as bass under 100 Hz. The earlier program did the same, and the
  figures would not match otherwise. For this reason the module has its own loop over the
  windows: `soundkit_dsp::spectral` takes the mean of each segment away.
- The window is the symmetric Hann window, as in the earlier program.
- The figures are means over the piece. One bad bar does not show, but for the sibilance.
- A window lasts as long at every rate, to the nearest even number of frames.
