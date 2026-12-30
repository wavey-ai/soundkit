# soundkit-meter: true peak on a grid of four values a sample

29 December 2026. This document covers the first form of the module
`true_peak`: the sample peak and the 4x peak of each channel
(`ChannelPeak::sample_peak`, `ChannelPeak::grid4_peak`). The search between the
points of that grid, the place of the peak and the measure of what lies above
the band are not in it yet, and no field stands for them.

Brought up to date on 30 December 2026, after somebody else had tried to break the
crate. What that found, and the gate of the whole crate as it is now, is in
`RESULTS_STEP_1_2026-12-30.md`.

## What ran, and where

The table of commands is that of commit `6b8869e`, which held this module and not
yet the loudness meter.

One machine: Apple M4, macOS 27.2.1, rustc 1.100.0 (0ef1bc386, 2026-11-09).
Three targets:

| Target | How it ran |
|---|---|
| `aarch64-apple-darwin` | natively |
| `x86_64-apple-darwin` | through Rosetta 2, which **stands in for a real x86-64 processor** |
| `wasm32-wasip1` | in Node v26.13.1 with its built-in WASI |

| Command | Result |
|---|---|
| `cargo fmt -p soundkit-meter --check` | passed |
| `cargo clippy -p soundkit-meter --all-targets --all-features --no-deps -- -D warnings` | passed |
| `cargo doc -p soundkit-meter --no-deps`, warnings as errors | passed |
| `cargo test -p soundkit-meter --all-features`, arm64 | passed; the two ignored tests print the golden files |
| the same with `--release`, arm64 | the same |
| the same with `--release`, x86-64 and wasm32, without the example in the documentation | the same, all wrong versions included |
| `cargo test -p soundkit-meter --release golden` on the three targets | passed on each |
| `cargo build -p soundkit-meter --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-meter -e normal` | `soundkit-dsp` and nothing else |

## The same bits on three targets

19 results, each a list of `f64`, are digested over their bits. The digests as
printed on each target are the committed ones. In a build without
optimisation, run on arm64 only, they are the same too.

| File | Digests | SHA-256 of the file, on arm64, x86-64 (Rosetta) and wasm32 alike |
|---|---:|---|
| `golden/true_peak.tsv` | 16 | `d10e4f5897c486116ad6fb48ab85a5bcf954676e49fef10a0dcd85faff66c2f6` |
| `golden/true_peak_design.tsv` | 3 | `7e5bd9b6afc71272d961f2e72d24cd57039c580106c7c1ad90e98d7d0dfddc49` |

## The filters as built

The gain that a wave has half way between two samples, against 1:

| Filter | Taps | Band | Largest distance from 1 |
|---|---:|---|---:|
| first, `Standard` | 84 | to 0.4535 of the rate | 2.07e-6 |
| first, `Wide` | 392 | to 0.49 of the rate | 2.03e-6 |
| second | 20 | to 0.5465 of the rate, all that the first can leave | 2.06e-6 |

## The reading against the right answer

In the first three rows the reference is written apart in the test, from the
formula of the filters: one direct sum over the samples for each point of the
grid, with its own window, its own Bessel function and the sine of the standard
library.

| What | Against | Result |
|---|---|---|
| 78 whole signals of 1 to 700 frames, up to 4 times full scale | the largest of the direct sums at **every** point of the grid | largest error 2.6e-15 of the peak; 1e-12 was allowed |
| 201 signals a profile, in which each point of 50 frames is lifted in its turn, from in front of the first sample to behind the last | the same | largest error 2.7e-15; the lifted point decided in 197 of 201 |
| 3,840 readings a profile, one after each frame | the direct sums of the points that must count by then, and of those that can | inside them each time; where only one answer is possible, within 2.8e-15 |
| 155 signals inside the band (bursts, impulses, sines, noise) whose curve is a formula | the formula at whole quarters of a sample | largest error 2.4e-6 of the peak, 0.00002 dB; 1e-5 was allowed |

A point decides when it is the largest of its signal. Points at 0, 1/4, 1/2 and
3/4 of a gap, in front of the first sample and behind the last all did.

Samples that stay inside full scale can read up to +9.15 dBTP in `Standard` and
+11.71 dBTP in `Wide`. That is the sum of the sizes of the taps half way between
two samples, and a signal made of their signs reads it.

## How far under the true peak

ITU-R BS.1770-6, Attachment 1 to Annex 2: with nothing above `f` times the rate
the reading is at most `-20 log10(cos(pi f / 4))` dB low. On the same 155
signals, whose true peak is known from the formula of the curve:

| | `Standard` | `Wide` |
|---|---:|---:|
| Lowest reading | -0.4359 dB | -0.4359 dB |
| The bound for that signal, a sine at 2/5 of the rate | -0.4359 dB | -0.4359 dB |
| Any reading further down than its bound | none | none |
| Any reading over the true peak by more than 1e-5 of it | none | none |

So the bound is reached, and **this reading is not the true peak**: it can be
0.44 dB low on a steady tone, and by the formula 0.56 dB at 0.4535 and 0.66 dB
at 0.49 of the rate. Closing that gap is the work of the next step.

## At every rate

The filters do not depend on the rate. Signals given in fractions of the rate
read the same bits at 1, 8,000, 44,100, 48,000, 88,200, 96,000, 176,400,
192,000 and 4,294,967,295 Hz.

EBU Tech 3341, cases 15 to 23, made in code. Allowed are +0.2 and -0.4 dB. The
largest distance from the expected reading, at 44.1, 48, 88.2, 96, 176.4 and
192 kHz and in both profiles alike:

| Cases | Reading less the expected level |
|---|---:|
| 15 to 18 | -0.021 dB. The sine has the size 0.5, which is -6.021 dB; the table says -6.0 |
| 19 | -0.016 dB. The size 1.41 is 2.984 dB; the table says 3.0 |
| 20 to 23 | -0.158 dB. The document names no low-pass for these. With the one of `soundkit-dsp` the curve itself peaks at -0.125 dB |

At 8 kHz the same figures differ by at most 0.001 dB.

## Other properties that are held

- Pieces of 1, 2, 3, 47, 255, 256, 257 and 1,000 frames give the bits of one
  call, as `f64` and as `f32`, with a look at the result after each piece.
- Five channels at once give the bits of each channel alone.
- So do 2, 6, 9, 16, 64 and 300 channels in `Standard` and 2, 6 and 9 in `Wide`, as
  `f64` and as `f32`. Sound in one place alone is found in every place up to 16 and in
  the last of 64 and of 300.
- A bad sample is refused in each of six channels, with the right frame and channel.
- A power of two as gain scales both peaks exactly, up to 2^32. Polarity and
  whole frames of silence in front or behind change no bit.
- Silence and no frames at all have no level: `None`. One sample of 1 is 0 dB
  exactly, one of 1e-200 is -4000 dB.
- NaN, infinities, sizes over 2^32, half frames, no channels, 65,536 channels
  and a rate of zero are refused by name, and a refused call leaves no trace.
- The frame named in an error is right behind 2^32 frames.

## Planted faults

36 faults in 40 wrong versions, every one caught by a check that knows the
right answer. A golden file does not count, and neither does the comparison of
bits (`written_order_to_the_bit`), but for the three faults that change nothing
else: `FusedSum`, `SumFromTheFirstSampleOnly` and `SumJoinedInAnotherOrder`.

The faults are planted in a second, plain form of the meter that lives in the
tests. With nothing planted it passes the whole suite, golden file included.
The last three change the text of the sources. The first seven are the ones
that the list had to hold. Three were planted on 30 December, because the suite of
the day before let such mistakes through: `ChannelsAfterTheEighthLeftOut`,
`SinglePrecisionReadsTheFirst` and `BadSampleSeenInTwoChannelsOnly`.

| Fault | Caught by |
|---|---|
| `SecondStageLeftOut` | ends_of_the_signal_count, channels_are_independent, same_bits_at_every_rate, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, ebu_cases_15_to_23, golden_true_peak |
| `NothingFlushedAtTheEnd` | ends_of_the_signal_count, grid_is_the_direct_sum, every_point_is_the_direct_sum, written_order_to_the_bit, golden_true_peak |
| `FirstStageCutTo16` | ends_of_the_signal_count, channels_are_independent, same_bits_at_every_rate, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `SizeTakenBeforeInterpolation` | ends_of_the_signal_count, channels_are_independent, same_bits_at_every_rate, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, ebu_cases_15_to_23, golden_true_peak |
| `PeakOfTheChannelSum`, the sum | silence_and_known_levels, channels_are_independent, ebu_cases_15_to_23, every_channel_counts, golden_true_peak |
| `PeakOfTheChannelSum`, the mean | silence_and_known_levels, channels_are_independent, every_channel_counts, golden_true_peak |
| `PeakOfTheChannelSum`, the sum in the level only | silence_and_known_levels, channels_are_independent, ebu_cases_15_to_23, golden_true_peak |
| `StartTreatedAsPeriodic` | silence_and_known_levels, ends_of_the_signal_count, scale_polarity_and_time, grid_is_the_direct_sum, every_point_is_the_direct_sum, written_order_to_the_bit, golden_true_peak |
| `ChannelsMixedUp`, results in the wrong order | channels_are_independent, every_channel_counts, golden_true_peak |
| `ChannelsMixedUp`, samples of the neighbour after a call | bad_input_is_refused, channels_are_independent, any_split_reads_the_same, every_channel_counts |
| `ChannelsMixedUp`, doubled samples of the neighbour after a call | channels_are_independent, any_split_reads_the_same, every_channel_counts |
| `ChannelsAfterTheEighthLeftOut` | every_channel_counts |
| `SinglePrecisionReadsTheFirst` | every_channel_counts, bad_samples_in_every_channel |
| `BadSampleSeenInTwoChannelsOnly` | bad_samples_in_every_channel |
| `FewerPointsAtHighRates` | same_bits_at_every_rate, golden_true_peak |
| `ProfilesSwapped` | in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `SamplesLeftOut` | silence_and_known_levels, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, ebu_cases_15_to_23, golden_true_peak |
| `SampleOnePlaceLateInTheSecondStage` | silence_and_known_levels, ends_of_the_signal_count, channels_are_independent, same_bits_at_every_rate, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, ebu_cases_15_to_23, golden_true_peak |
| `WindowEndingOnTheOuterTaps` | grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `SofterWindow` | in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `TapsInSinglePrecision` | grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `SamplesInSinglePrecision` | silence_and_known_levels, grid_is_the_direct_sum, every_point_is_the_direct_sum, snapshot_counts_what_it_states, written_order_to_the_bit, golden_true_peak |
| `ClippedAtFullScale` | silence_and_known_levels, bad_input_is_refused, scale_polarity_and_time, in_band_readings_are_the_curve, grid_is_the_direct_sum, every_point_is_the_direct_sum, golden_true_peak |
| `PointsBeforeTheStartSkipped` | every_point_is_the_direct_sum, written_order_to_the_bit |
| `PointsAfterTheEndSkipped` | grid_is_the_direct_sum, written_order_to_the_bit, golden_true_peak |
| `HistoryLostBetweenCalls` | bad_input_is_refused, channels_are_independent, any_split_reads_the_same, snapshot_counts_what_it_states, every_channel_counts, golden_true_peak |
| `SnapshotDisturbsTheMeter` | any_split_reads_the_same, snapshot_counts_what_it_states, golden_true_peak |
| `LevelAsOfAPower` | silence_and_known_levels, channels_are_independent, written_order_to_the_bit, ebu_cases_15_to_23, golden_true_peak |
| `LevelOfTheSquare` | silence_and_known_levels, written_order_to_the_bit, golden_true_peak |
| `SilenceAsMinusInfinity` | silence_and_known_levels |
| `LevelOfTheFirstChannelOnly` | silence_and_known_levels, every_channel_counts, golden_true_peak |
| `NotANumberLetThrough` | bad_input_is_refused, bad_samples_in_every_channel |
| `HugeSampleLetThrough` | bad_input_is_refused, bad_samples_in_every_channel |
| `BadCallTakenInPart` | bad_input_is_refused, bad_samples_in_every_channel |
| `FusedSum` | written_order_to_the_bit, golden_true_peak |
| `SumFromTheFirstSampleOnly` | ends_of_the_signal_count, scale_polarity_and_time, written_order_to_the_bit, golden_true_peak |
| `SumJoinedInAnotherOrder` | written_order_to_the_bit, golden_true_peak |
| `FusedSumInTheSource` | sources_keep_the_rule |
| `StandardLogarithmInTheSource` | sources_keep_the_rule |
| `FloatMaxInTheSource` | sources_keep_the_rule |

The real sources were changed too, by hand and in a copy that is thrown away:
22 changes, one at a time. The 2 that must not matter, another size of the work
block, changed no bit. The other 20 were caught: 12 of them wrong places, lost
values or lost history, 4 other filters, 4 at the limits and in the errors.
One had slipped through at first. A flush one frame short changes no reading,
but the test that claims its length had its own copy of the formula; now both
ask the filters.

## Read for this

- ITU-R BS.1770-6 (December 2026), Annex 2 and its Attachment 1, in full. It
  is the edition in force. The wording of this annex is that of BS.1770-5
  (November 2023), as a comparison word by word shows; only the way in which
  dBTP is written and one hyphen differ. Pictures were not compared.
- EBU Tech 3341, version 4 (November 2023), sections 2.6 and 2.9 with Table 1.

BS.1770-6 gives the unit dBTP to meters that work at 192 kHz or more. At a rate
under 48 kHz four values a sample are fewer than that. The documentation of
`grid4_dbtp` says so.

## What was not done

- No search between the points of the grid, so no true peak as such.
- Nothing tells the caller that a file holds content above the flat band. Such
  content is read, but not right.
- The comparison with an outside program is not here but in
  `RESULTS_AGAINST_FFMPEG_2026-12-29.md`.
- No timing of any kind.
- No real x86-64 processor: Rosetta stands in for it. No Linux.
- A meter with 65,535 channels is made in a test and not fed. 300 are fed.
