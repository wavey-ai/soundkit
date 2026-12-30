# soundkit-dsp and soundkit-meter: the gate, after somebody tried to break them

30 December 2026. The two crates hold the outside loudness, loudness range and 4x
peak reading: `soundkit-dsp` the maths, filters and test signals, `soundkit-meter`
the two meters. What each does and how it was tested is in

- `../soundkit-dsp/RESULTS_BASE_2026-12-29.md`,
- `RESULTS_LOUDNESS_2026-12-29.md`,
- `RESULTS_TRUE_PEAK_2026-12-29.md`,
- `RESULTS_AGAINST_FFMPEG_2026-12-29.md`.

This page holds what somebody else found on 30 December, what was changed, and the
gate of both crates as they are now.

## What was found

No wrong reading was found, but for a channel weight that no standard knows. What was
wrong was the test suite: **eleven wrong versions of the meters passed it.** They were
built again for this page and each was run alone against the suite of 29 December.
All eleven passed.

Ten of the eleven were run alone without the long tests: a minute of sines at each
rate, ten hours, the EBU signals, the staircases, and finding the stored filters
again. The whole suite with the long tests let them pass too, nine together in one
run and two in another.

| Finding | Real | What was done |
|---|---|---|
| Over 48 kHz no test gave two channels different content | yes | stereo at 88.2, 96 and 192 kHz, 997 Hz in one channel and 30 kHz in the other, both ways round; ten channels; noise of its own in each channel, in the golden files too |
| No test fed more than 8 channels to one meter and 5 to the other | yes | up to 300 are fed, and sound is put in one place alone |
| Separate channels, `f32` and bad samples were tested with two channels at most | yes | 3, 6 and 9 unlike channels in every way in, bit for bit; bad samples and wrong lengths at each place of six |
| The low-pass over 384 kHz was never run in a normal test | yes | its response is checked and digested at 705.6 and 768 kHz and 3.072 MHz, and the meter is run at the last two |
| `Position::Weight` had no upper end; 1e305 gave a loudness of `None` with a gate at infinity | yes | weights over 2^32 are refused, `LARGEST_WEIGHT` |
| "Within 0.0006 LU" holds for tones that start at zero | yes | said so, with the figures for a tone that starts at its crest |
| Lines in the documents and one remark in `Cargo.toml` were out of date | yes | corrected |
| The two meters gave their version in two forms | yes | both give `soundkit-meter` and the version |

## The wrong versions

Each one changes the source of the crate in one place. The first eleven are those that
passed before; the other thirteen were added for this page. **The suite as it is now
fails on every one of the 24**, each time by a check that knows the right answer and
not only by a golden file.

| Wrong version | Suite of 29 December | Checks that fail now |
|---|---|---|
| low-pass on the first channel only | passed | every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass, golden_loudness |
| second channel reads the first over 48 kHz | passed | every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass, golden_loudness |
| no low-pass over 384 kHz | passed | the_low_pass_is_table_6, ultrasound_is_left_out_over_384_khz, golden_k_weighting |
| only the first 2,048 taps of the low-pass used | passed | ultrasound_is_left_out_over_384_khz |
| loudness: channels after the eighth left out | passed | every_channel_counts, every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass |
| separate channels: the third and later read the second | passed | every_way_in_gives_the_same_bits, bad_samples_are_found_in_every_channel |
| separate channels: only the first two lengths compared | passed | bad_samples_are_found_in_every_channel, in which the crate panics |
| loudness, `f32`: every channel reads the first | passed | every_way_in_gives_the_same_bits, bad_samples_are_found_in_every_channel |
| loudness: bad samples looked for in two channels | passed | bad_samples_are_found_in_every_channel |
| 4x peak: bad samples looked for in two channels | passed | bad_samples_in_every_channel |
| 4x peak: channels after the eighth left out | passed | every_channel_counts |
| loudness: channels after the sixteenth left out | not run | every_channel_counts |
| loudness: channels counted in 8 bits | not run | every_channel_counts |
| loudness: only the first 64 channels added up | not run | every_channel_counts |
| loudness: only the first channel flushed at the end | not run | every_channel_passes_the_low_pass, golden_loudness |
| low-pass on the first two channels only | not run | every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass |
| the low-pass of 384 kHz at every rate over it | not run | the_low_pass_is_table_6, ultrasound_is_left_out_over_384_khz, golden_k_weighting |
| bad samples in the LFE let through | not run | bad_samples_are_found_in_every_channel |
| only the first two weights looked at | not run | weights_have_a_limit |
| no limit for weights | not run | weights_have_a_limit |
| 4x peak: channels after the sixteenth left out | not run | every_channel_counts |
| 4x peak: channels counted in 8 bits | not run | every_channel_counts |
| 4x peak, `f32`: every channel reads the first | not run | every_channel_counts, bad_samples_in_every_channel |
| 4x peak: only the first channel flushed at the end | not run | channels_are_independent, ebu_cases_15_to_23, every_channel_counts, golden_true_peak |

One of the new checks was changed while it was written. It first handed the largest
samples to the meter as a constant, with the largest weight. The high-pass takes a
constant out until only rounding is left, and that weight lifts the rounding over the
gate at -70 LUFS. So the crate counted 37 blocks of 37 there and the second meter 2.
The check now takes a tone, and signs in turn, on which both agree.

The kinds of mistake that got through are planted for good as well: 10 more faults in
the loudness meter, which makes 44 in 60 wrong versions, and 3 more in the peak meter,
which makes 36 in 40.

## What changed in the crate

- Weights over 2^32 are refused. Nothing else is computed in another way: the 67
  digests of loudness and the 19 of the peak that were there on 29 December are the
  same, and six new ones came in.
- `Loudness::version` reads `soundkit-meter 0.14.0` where it read `0.14.0`.

## The gate

Run on commit `b837d42`: an Apple M4 with macOS 27.2.1, rustc 1.100.0
(0ef1bc386, 2026-11-09), Node v26.13.1.

| Check | `soundkit-dsp` | `soundkit-meter` |
|---|---|---|
| `cargo fmt --check` | clean | clean |
| `cargo clippy --all-targets --all-features --no-deps -- -D warnings` | clean | clean |
| `cargo test --all-features`, debug | 16 passed, 0 failed, 1 ignored | 41 passed, 0 failed, 33 ignored |
| `cargo test --all-features --release` | 16 passed, 0 failed, 1 ignored | 41 passed, 0 failed, 33 ignored |
| `cargo tree -e normal` | nothing | `soundkit-dsp` only |
| `cargo build --target wasm32-unknown-unknown --release` | builds | builds |
| golden files on `aarch64-apple-darwin` | the same bytes | the same bytes |
| golden files on `x86_64-apple-darwin` | the same bytes | the same bytes |
| golden files on `wasm32-wasip1`, in Node's own WASI | the same bytes | the same bytes |
| `cargo test --release --features testing --tests`, `x86_64-apple-darwin` | 16 passed, 0 failed, 1 ignored | 36 passed, 0 failed, 5 ignored |
| the same on `wasm32-wasip1` | 15 passed, 0 failed, 2 ignored | 35 passed, 0 failed, 6 ignored |
| `cargo doc --no-deps` with warnings as errors | clean | clean |

**The x86-64 runs went through Rosetta 2 on the same Mac. Rosetta stands in for a real
x86-64 processor here; none was used.** On those two targets the four tests that belong
to the comparison with ffmpeg and the example in the documentation were not run. On
wasm32 the test that reads the source folder is ignored, because a program sees no files
there.

Of the 33 ignored tests of `soundkit-meter`

- 28 start ffmpeg. All were run in release and passed. They hold this crate to its own
  promises and do not fail where ffmpeg is better. Every row of every table is the one
  of 29 December, digit for digit.
- one finds the 13 fitted filters again with the same bits, and one tries every check on
  every planted fault. Both were run in release and passed, on the tree one change
  earlier; that change only shortens one check without optimisation. The second wrote
  the table in `RESULTS_LOUDNESS_2026-12-29.md`.
- three print the golden files. One of them was run to get the six new lines.

Without optimisation the long tests are cut down, and three of the new ones are among
them: the ways to hand samples over are not tried at 96 kHz, the low-pass on each channel
is tried at 96 kHz only, and the run at 3.072 MHz is left out.

The rule for the sources (no maths of the standard library, no fused operation) goes over
every file of `soundkit-meter/src`.

| Golden file | Digests | SHA-256 of the file |
|---|---:|---|
| `golden/k_weighting.tsv` | 28 | `8ca4f466be6fc5d683f6df977af1fbaa913d5a6dbcdd84b3ca9727194925170d` |
| `golden/loudness.tsv` | 32 | `ae466a23d9e1cbc9fe34d82dfc54f34ad22e112abbb308621a21f1bbc17c36db` |
| `golden/position.tsv` | 1 | `b99e2a8a8c094c269fd618ff8472cee39e878e2296fea42e78f67896fe5060a4` |
| `golden/range.tsv` | 12 | `30ea30b5c8e0c38eb1637232cd481dff2e942ec70e541c314eea28c5d611a6ec` |
| `golden/true_peak.tsv` | 16 | `d10e4f5897c486116ad6fb48ab85a5bcf954676e49fef10a0dcd85faff66c2f6` |
| `golden/true_peak_design.tsv` | 3 | `7e5bd9b6afc71272d961f2e72d24cd57039c580106c7c1ad90e98d7d0dfddc49` |

The seven files of `soundkit-dsp`, 91 digests, are as they were.

## What was not done

- No real x86-64 processor: Rosetta stands in for it. No Linux.
- No timing of any kind.
- Not more than 300 channels fed.
- Nobody has tried to break the checks that were added on 30 December.
- The peak meter still has no search between its four points a sample. Against the
  best settings of ffmpeg it loses everywhere, by up to 0.44 dB.
