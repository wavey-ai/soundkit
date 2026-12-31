# soundkit-resample: the rate converter

30 December 2026. This document covers the first form of `soundkit-resample`. Nothing in
soundkit uses it yet, and no other crate was changed for it. It says nothing about speed: no
time was measured.

On the same day a second author tried to break it. No output was wrong, and what a converter
puts out is the same bits as before. But the rivals had not been at their best, and some wrong
versions got past the tests: see "What the attack found".

## In short

- Any rate to any other up to a factor of 256, in `f64`, with exact times and lengths. The
  same bits however the signal is cut, and on three targets.
- Every filter as built rejects at least 3 dB more than it states. The weakest found:
  -153.12 dB for 150, -184.80 dB for 180, over 2,895 jobs. That is for each image or alias by
  itself; all images of one tone together can lie up to 4 dB over the stated figure.
- Beside the converter of `ffmpeg` at its defaults it is better in 48 of 72 comparisons (12
  lines at six pairs of rates): at all six pairs in six lines, and at four of them in three
  more. It is worse only where a tone would go on beyond the end of the file.
- **It is not the best there is.** The SoX resampler at its best settings leaves -202 to -211 dB
  where `Strict180` leaves -185 to -186 dB, and it is flat to 0.996 of half the lower rate where
  this crate is flat to 0.931 (0.1 dB down). The design had expected a tie.
- **`ffmpeg`'s own converter at its best settings, with silence put around the file, is better
  than `Strict150` or level with it** in 71 of 72 comparisons. With 512 taps it leaves 3 dB less
  and is flat to 0.961. `Strict180` leaves 28 dB less than that, and there it wins.
- One defect was found on the way and repaired: see "What the tests found".

## What ran, and where

One machine: Apple M4, macOS 27.2.1, rustc 1.100.0. The x86-64 build ran through Rosetta 2,
which **stands in for a real x86-64 processor**; the wasm32 build ran in Node with its WASI.

| Command | Result |
|---|---|
| `cargo fmt -p soundkit-resample --check` | passed |
| `cargo clippy -p soundkit-resample --all-targets --all-features --no-deps -- -D warnings` | passed |
| `cargo test -p soundkit-resample --all-features`, with and without `--release` | 25 passed, 0 failed, 9 ignored. Without optimisation the lists of pairs are shorter, and 15 of the 60 planted faults are tried |
| the ignored tests, in release | run once each, but for the table of every check on every fault: the figures below. After the attack every pair and the tables beside `ffmpeg` and SoX were run again; the searches were not |
| the unit tests, the suite and the golden files in release on x86-64 and wasm32 | passed; the test that reads the source folder is ignored on wasm32 |
| `cargo build -p soundkit-resample --target wasm32-unknown-unknown --release` | passed |
| `cargo doc -p soundkit-resample --no-deps` with warnings as errors | passed |
| `cargo tree -p soundkit-resample -e normal` | `soundkit-dsp` and nothing else |
| the golden files of `soundkit-dsp` and `soundkit-meter` | untouched, and met |

The golden files as printed on each of the three targets are byte for byte the committed ones:

| File | Digests | SHA-256 |
|---|---:|---|
| `golden/design.tsv` | 45 | `831a7091303c0336d52cc98db8fd07bed1f8f8d71db2958ccfcba56f2e53b1f6` |
| `golden/resample.tsv` | 42 | `a61f2bc396fa8eea4f06f201fe5a3b1e060ed780c22f6dd164767b027d7113a6` |

## The filters as built

The response is measured from the outside. One impulse for each place that an input can have
between two outputs goes through the converter, and what comes out is put together to the one
filter that the whole chain amounts to. Its transform gives the band, the fall and everything
that is left behind it. No table of the crate is read for that.

All pairs of 15 rates from 8 to 384 kHz, all ratios of whole numbers up to 40, 1 to every whole
number up to 256, and six others, four of which go through the curve:

| Quality | Jobs | Off up to 0.907 of half the lower rate, dB | Left where it is closed, dB | Weakest single filter | All images of one tone together, dB |
|---|---:|---:|---:|---:|---:|
| `Strict150` | 1,410 | 8.9e-7 (176,400 to 8,000) | -153.13 (25 to 1) | 153.12 dB | -147.68 (1 to 256) |
| `Strict180` | 1,406 | 2.0e-8 (17 to 1) | -184.80 (11,025 to 384,000) | 184.80 dB | -176.06 (1 to 256) |
| `HalfBand150` | 79 | 2.6e-7 (8,000 to 32,000) | -154.54 (1 to 256) | 154.54 dB | -149.99 (11,025 to 352,800) |

**Images together.** The rejection holds for each image by itself. A tone has many images when the
rate goes up by a large factor, and in a single output sample they can add up. The last column is
the most that they come to, for the worst tone in the flat band in the worst sample: the taps that
one output reads have a gain of their own, and what that differs from the mean over all outputs is
the sum of the images. It lies over the stated figure from 1 to 64 on for `Strict150`, from 11,025
to 88,200 Hz on for `Strict180` and from 11,025 to 352,800 Hz on for `HalfBand150`. Ratios through
the curve, and those that halve an odd number on the way, are left out of this column. The
documents of `Quality` say what it comes to.

The filters that double or halve a rate were also read one by one at 3,200 rates from 1 to
256 times the lowest, the half-band ones at the 8 powers of two: at least 3.11 dB to spare.

| Asked for | Found |
|---|---|
| flat within 0.001 dB up to 0.907 | 0.0000009 dB |
| 192 to 96 kHz flat to 43.5 kHz | 1.9e-7 dB off |
| no rise between the bands, never over 0.001 dB | rises by at most 3e-8, which is the ripple of the two bands; over 0 dB by less than 1e-6 dB |
| both sides of the filter alike within 1e-15 | 5.6e-16 for one sample alone |
| a constant within 4e-15 | 1.3e-15; the attack tried 10,170 jobs and found 2.2e-15 at most |
| 192,000 to 44,101 with a tone at 0.4 of the input rate, under -150 dB | -156.3 dB at most, with four other tones and two other ratios |
| 44.1 to 48 kHz and back, under -140 dB | -161.4 dB at most over four pairs |
| up and back in place within 1e-9 of a sample | 1.0e-11 |
| `Round` is the formula in floats for 300,000 lengths at each pair of six rates | the same everywhere, with 386,483 ties that go to an odd number |
| a run past 2^32 frames | the same bits as at the start |

One thing holds only in part. When an odd number is halved on the way, as in 6 to 1, the chain
treats every second output alike and not every one. Its phases then differ by some 1e-9, which is
an alias under the stated rejection. The two halves of the response of a single sample are
alike to the last bits there too.

## What the tests found

1. **Short doubling filters missed their word.** From 11,025 to 88,200 Hz `Strict150` left
   -147.8 dB. Each phase is divided by its own sum, so that a constant holds. In a short filter
   with two phases that moves the lobes around the image by as much as they are high, up to 6 dB.
   The length had been chosen on taps before that division. Such filters now have 64 taps to
   spare and not 20. The old length is a planted fault, and the pair is in the suite.
2. **`design()` stated a rejection that was too good by up to 0.19 dB.** The first side lobes of
   a Kaiser window are much narrower than the others, and the first form read past them. It
   reads the edge in steps of a 256th now, and a test holds it to the outside measure within
   0.02 dB.
3. A test's own mistakes, all put right before any result was taken from it: a delay taken from
   a sine, which is known only up to whole turns; a length called wrong that was only rounded
   by another rule; and a true peak held against that of the input, though a narrower band moves
   the peak.

## What the attack found

Six things, all of them real but for a part of the third. None is about what comes out.

1. **`ffmpeg` was not at its best.** All 18 wins of `Strict150` over it with 512 taps, and all 18
   with 4,096, were in three lines about the ends of a file, and `ffmpeg` can be kept from its
   mistakes there: with silence put around the file by its own `adelay` and `apad`, and cut off
   again by `atrim`, one win is left of each 18. Both ways stand in the tables now.
2. **Only one of three entrances was tested**, `Resampler::with_ratio`. Wrong versions of
   `Resampler::new`, of `resample_f64` and of the default length rule passed everything. A check
   now takes every quality, every length rule and more than one channel through all of them.
3. **More wrong versions passed**, and each fails a test now: a history that is never thrown away,
   a call that is worked on in one piece, a call that is cut after four million frames, a clone that
   copies the tables, a `design()` that reads the first lobes only, a wrong size of the curve's
   table, two numbers swapped in the text of an error, a time of the curve in 64 bits, and 700 to
   1,279 phases taken for too many. **One more is no gap**: edges reckoned for four times the rate,
   in the halvings over a factor of 64, change bits and break nothing. With them the whole response
   is flat within the same figure and closed at the same -154.60 dB at 64, 128 and 256 to 1, and at
   the same -153.59 dB at 100 and 200 to 1; so it is for `Strict180`. A version of such a halving
   that does break its promise, with 32 taps less, is a planted fault now, and it is caught.
4. **All images of one tone together** can lie over the stated figure. The documents did not say
   so. They do now, and a check holds what they say.
5. **Two sentences of "In short" were not what the tables say.** They are put right, and the
   comparison table below takes the worst of all six pairs and not of three.
6. **The memory of a channel was stated nowhere, and was large**: 89 kB from 256 to 1, because each
   filter kept up to 1,024 samples that nothing reads any more. It keeps no more of them than it
   reads now, and going up it works on fewer input frames at a time. So a channel takes 5.5 kB from
   44.1 to 48 kHz and at most 29 kB at any ratio. `design().channel_bytes` states it, the documents
   of `Resampler` say what that means for 65,535 channels, and a test holds it. As the system counts
   it, 2,000 channels take 57 MB from 256 to 1 where they took 198 MB, and 200 channels 109 MB from
   1 to 256 where they took 247 MB, with the output of the call in both.

Two more things came out of the repairs:

- The number of frames that a call gives is known before any of them is worked out. So `push`,
  `finish` and `resample_f64` make room for them first, and return the error `Memory` when there is
  none. Before that, 9 MB pushed from 1 to 256 on wasm32 ended the program.
- **SoX was not at its best either.** The first frames that it gives, as `ffmpeg` calls it, are up
  to 0.057 of full scale away from the exact sum. With silence before the file they are nearer to
  it at all four settings and both pairs of rates that were tried. Its three best settings stand in
  the tables both ways now, and that takes one or two wins from this crate at two of them.

## Planted faults

60 wrong versions of a second, plain form of the converter. Without a fault that form gives the
bits of the crate. Each one is caught by a check that knows the right answer; a check that only
sees that bits have changed does not count. The table names the first that did, in release.

| Fault | Caught first by |
|---|---|
| `DelayNotRemoved` | `lengths_follow_the_rule` |
| `FloorInTheLengthRule` | `lengths_follow_the_rule` |
| `HalvesToEven` | `lengths_follow_the_rule` |
| `PhasesNotScaled` | `a_constant_stays_that_constant` |
| `PhasesDividedByTheFirst` | `a_constant_stays_that_constant` |
| `TapsFor170In224` | `a_sum_of_waves_is_the_same_sum` |
| `BetaOnTheTarget` | `nothing_folds_back` |
| `PassBandEndsAt20Kilohertz` | `sides_of_64_bits_keep_their_times` |
| `SumsInSinglePrecision` | `impulses_keep_their_time_and_size` |
| `PhaseAddedUpInAFloat` | `time_goes_on_over_32_bits` |
| `ProductIn32Bits` | `silence_around_changes_nothing` |
| `StraightLinesInTheCurve` | `impulses_keep_their_time_and_size` |
| `NoHalvingBeforeTheCurve` | `nothing_folds_back` |
| `HistoryLostBetweenCalls` | `silence_around_changes_nothing` |
| `TailLeftOut` | `lengths_follow_the_rule` |
| `TailOfZeros` | `silence_around_changes_nothing` |
| `LengthFromAFloatRatio` | `lengths_follow_the_rule` |
| `FramesCountedIn32Bits` | `time_goes_on_over_32_bits` |
| `OneFrameLate` | `impulses_keep_their_time_and_size` |
| `RowOfTheNextPhase` | `impulses_keep_their_time_and_size` |
| `RowsTurnedRound` | `impulses_keep_their_time_and_size` |
| `RingingBeforeTheStartLost` | `silence_around_changes_nothing` |
| `StartMirrored` | `silence_around_changes_nothing` |
| `CutoffOfTheHigherRate` | `impulses_keep_their_time_and_size` |
| `ShortFilterClosedAtItsOwnEnd` | `nothing_folds_back` |
| `HalfBandForStrict` | `nothing_folds_back` |
| `LaterHalfBandsTooShort` | `the_whole_response_is_as_stated` |
| `DoublingsAsShortAsHalvings` | `the_whole_response_is_as_stated` |
| `BumpBetweenTheBands` | `impulses_keep_their_time_and_size` |
| `CurveAtTheNearestPlace` | `impulses_keep_their_time_and_size` |
| `CurveWindowTooWeak` | `impulses_keep_their_time_and_size` |
| `Strict180MadeOf150` | `impulses_keep_their_time_and_size` |
| `StrictQuietlyLowered` | `impossible_jobs_are_named` |
| `HalfBandMadeStrict` | `impossible_jobs_are_named` |
| `GainOfTheFirstFilterOnly` | `the_whole_response_is_as_stated` |
| `GainOfTheLastFilterOnly` | `the_whole_response_is_as_stated` |
| `ClampedAtFullScale` | `equal_rates_change_nothing` |
| `SecondChannelReadsTheFirst` | `any_cut_gives_the_same_bits` |
| `ChannelsAfterTheEighthSilent` | `channels_stay_apart` |
| `SinglesOfTheFirstChannelOnly` | `singles_are_doubles_rounded_once` |
| `DoublesThroughSingles` | `impulses_keep_their_time_and_size` |
| `SinglesClamped` | `singles_are_doubles_rounded_once` |
| `EqualRatesFiltered` | `equal_rates_change_nothing` |
| `OutputCleared` | `any_cut_gives_the_same_bits` |
| `BadSampleLetThrough` | `bad_samples_are_refused` |
| `BadSampleFoundInTwoChannelsOnly` | `bad_samples_are_refused` |
| `RefusedCallCountsInPart` | `bad_samples_are_refused` |
| `BrokenFrameDropped` | `bad_samples_are_refused` |
| `PushBehindTheEnd` | `an_end_is_an_end` |
| `ResetKeepsTheHistory` | `an_end_is_an_end` |
| `RatioWithoutALimit` | `impossible_jobs_are_named` |
| `OneCallTakesOneChannel` | `every_entrance_is_the_same_converter` |
| `OneCallForgetsTheQuality` | `every_entrance_is_the_same_converter` |
| `RatesForgetTheQuality` | `every_entrance_is_the_same_converter` |
| `RatesForgetTheLength` | `every_entrance_is_the_same_converter` |
| `RoundedByDefault` | `every_entrance_is_the_same_converter` |
| `LongCallCutShort` | `a_long_call_is_converted_to_its_end` |
| `CurveTimeIn64Bits` | `sides_of_64_bits_keep_their_times` |
| `PhasesOver700TooMany` | `impossible_jobs_are_named` |
| `FirstHalvingsOfALargeRatioTooShort` | `the_whole_response_is_as_stated` |

The first 15 are the list of the design, and the last nine come from the attack. Two faults that
had been planted were taken off the list, because they break nothing: half-band filters whose edge
is reckoned from the flat band and not from where the first one closes, whose chains closed at
-154.46 dB or lower all the same, and the edges for four times the rate named above.

The run of all 60 took no more than 1.7 GB. An earlier form of the plain model had no bound on what
one wrong clock could give, and took many GB before it was stopped. The bound was there when this
table was made.

In a second round 79 wrong lines were planted in the sources themselves, one at a time, in a
copy. 73 were caught by a check that knows the right answer. Seven of these got through at
first, and showed that no test looked at the figures of `design()`; a test does now. Three
change bits and break no promise: a steeper window for the curve, a time rounded to 1e-10 of a
sample, and filters longer than needed. Three change nothing that comes out.

After the attack a third round took 32 wrong lines, 17 of them those of the attack, each run with a
limit of 3 GB and of 90 seconds of work without a word. 29 are caught by a check that knows the
right answer. One of these got through at first, a wrong size of the largest table, and a test holds
that size now. The other three move the edges of doublings and halvings over a factor of 64. They
change bits and break no promise: the whole response differs from the right one by less than
0.01 dB where it is closed, at eight ratios in two qualities.

## Beside ffmpeg and SoX

Both rivals are `ffmpeg` 9.1 (`libswresample` 7.6.100, built with Apple clang 21.0.0). The
installed build has no SoX resampler. For that a second one was made from the released sources of
`ffmpeg` 9.1 and `libsoxr` 0.1.3, whose checksums were compared with published ones. It has only
what these tests need. Both are given `f64` and give `f64`, which is more than they get for a
common file.

**Silence around the file.** `ffmpeg`'s own converter mirrors a file at both ends, and gives less
than all of a short one. Real silence before and behind the file keeps it from both, and SoX from
wrong first frames. `ffmpeg` can put it there and cut it off again by itself: `adelay`, `apad` and
`atrim`, three times as much as the filter reaches. That is how both are at their best, and the
tables have them both ways. A test holds that SoX gives the same with and without it from the
300th frame on, so it is cut off in the right place. The defaults are shown without it only.

**How far the search for the best settings went.** At 44.1 to 48, 48 to 44.1 and 96 to 44.1 kHz,
the worst of the three:

- `ffmpeg`: 405 settings. `filter_size` 32 to 4,096 in nine steps, `kaiser_beta` 9, 12, 14, 15 and
  16 (its highest), and nine cutoffs around the one that closes the filter at half the lower rate.
  Then nine more with the other options at one good setting; none was better.
- SoX: 196 settings. `precision` 16, 20, 24, 28, 30, 32 and 33 (its highest), `cheby` off and on,
  and 14 cutoffs from 0.8 to 0.995 (its highest) with the default among them.

`ffmpeg` counts `cutoff` from the output rate, also when that is the higher one. `@0.97` in the
tables means 0.97 of half the *lower* rate; the test puts in the number that says so. That is also
why its default leaves images at -6 dB when the rate goes up. Not tried: longer filters than
4,096 taps, other phase responses, dither, and other pairs of rates.

The worst of all six pairs of the tables:

| | Left from half the lower rate on | 0.1 dB down at |
|---|---:|---:|
| `Strict150` | -153.4 dB | 0.928 |
| `Strict180` | -185.3 dB | 0.931 |
| `ffmpeg`, defaults | -6.0 dB | 0.846 |
| `ffmpeg`, 512 taps, `kaiser_beta=16` | -156.7 dB | 0.961 |
| `ffmpeg`, 4,096 taps, `kaiser_beta=16` | -152.6 dB | 0.996 |
| SoX, defaults (20 bits) | -127.0 dB | 0.931 |
| SoX, 28 bits | -178.6 dB | 0.933 |
| SoX, 28 bits, `cheby=1:cutoff=0.95` | -172.5 dB | 0.962 |
| SoX, 33 bits, `cheby=1:cutoff=0.94` | -203.3 dB | 0.956 |
| SoX, 33 bits, `cheby=1:cutoff=0.995` | -202.0 dB | 0.996 |

Silence around the file changes none of these.

Wins, ties and losses of this crate over 12 lines and six pairs of rates. What counts as a
difference was written into the test before the first run (3 dB for what is left, 0.001 dB for
gains, a millionth of a frame for times, and so on). Three lines were changed after it, each
because it had no right answer or was unfair to a rival: lengths count as right when rounded
either way, short files have a line of their own, and cut ends are held against the exact sum.

| | `Strict150` | `Strict180` |
|---|---|---|
| `ffmpeg`, defaults | 48, 18, 6 | 48, 18, 6 |
| `ffmpeg`, 512 taps | 18, 33, **21** | 28, 32, **12** |
| the same, silence around | 1, 45, **26** | 11, 44, **17** |
| `ffmpeg`, 4,096 taps | 18, 38, **16** | 27, 32, **13** |
| the same, silence around | 1, 48, **23** | 10, 42, **20** |
| SoX, defaults | 31, 31, 10 | 30, 37, 5 |
| SoX, 28 bits | 21, 32, **19** | 31, 33, 8 |
| SoX, 28 bits, `cheby=1:cutoff=0.95` | 4, 42, **26** | 14, 42, **16** |
| the same, silence around | 3, 42, **27** | 12, 43, **17** |
| SoX, 33 bits, `cutoff=0.94` | 3, 44, **25** | 3, 44, **25** |
| the same, silence around | 1, 44, **27** | 1, 44, **27** |
| SoX, 33 bits, `cutoff=0.995` | 1, 42, **29** | 1, 42, **29** |
| the same, silence around | 1, 42, **29** | 1, 42, **29** |

So `Strict150` wins nothing that counts from `ffmpeg` at its best, and neither quality does from SoX
at 33 bits. The one win left is the first 2 ms of a tone that begins at its top, 0.545 of full scale
off and not 0.546 to 0.548. What `Strict180` has over `ffmpeg` at its best is what is left from half
the lower rate on, at all six pairs, and beside a sine at three or four of them.

What lies behind that:

- **Images, aliases and the width of the band** go to SoX at its best in every pair, and to
  `ffmpeg` with long filters over `Strict150`. A wider band here would take longer filters, a
  third quality; nothing in the method stands in the way of it. Beside a sine, no way left less
  than -229 dB in `f64`.
- **A constant** holds to 1e-15 here. The others wander by up to 1.1e-5 (`ffmpeg`, defaults),
  because they divide all phases by one sum, and by 1e-9 or less at their best, which counts as a
  tie.
- **Ends.** This crate and SoX take what lies outside the file as silence. `ffmpeg` mirrors the
  signal at both ends. So when there is silence, `ffmpeg` misses the true peak by 0.23 to 0.56 dB
  and this crate by 0.04 to 0.16 dB. With the silence put into the file `ffmpeg` misses it by 0.03
  to 0.09 dB with 512 taps, and by 0.002 to 0.008 dB with 4,096: **nearer than this crate at every
  pair**. SoX with its widest band comes as near, 0.002 to 0.008 dB. The nearer the band goes to
  half the lower rate, the more of the peak it keeps.
- When a tone would go on and the file is cut at its top, `ffmpeg` is right within 0.004 of full
  scale, and this crate is off by 0.06 to 0.54 in the first and last 2 ms, as SoX is. That is a
  loss, and it is what silence outside means: a file that starts at full level rings at the start.
- **Times** are a tie, all under a millionth of a frame. **Lengths** of long files are right
  everywhere. `ffmpeg` by itself gives too few frames, or none, for files shorter than half of its
  filter: up to 2,176 missing with 4,096 taps, up to 4 with its defaults. With silence around the
  file none is missing.

The full tables are at the end.

## What soundkit uses today

`rubato` 0.14.1 with the settings of the two places that call it, `f32` in and out, in the two
ways in which they do. Both calls were copied into the test. `downsample_audio` itself was called
once from a crate outside of soundkit, for 18 signals: it gives the bits of the copy. The other
place is private to the decoder. The columns are those of `tests/against_rubato.rs`; "lost" are the last input
frames of which less than a tenth comes out.

### 48000 to 16000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 15956 | 15956 | 10879 | -0.668 | 124 | -1.8e-4 | 0.8698 | -21.8 | -142.8 | 2.1e-5 |
| rubato, in blocks | 15956 | 15956 | 12244 | -0.668 | 124 | -1.8e-4 | 0.8698 | -21.8 | -142.8 | 2.1e-5 |
| `Strict150` | 16000 | 16000 | 10923 | -0.000 | 0 | -1.3e-8 | 0.9284 | -149.9 | -152.9 | 0.0e0 |
| `Strict180` | 16000 | 16000 | 10923 | 0.000 | 0 | -1.3e-8 | 0.9305 | -156.5 | -152.9 | 0.0e0 |

### 44100 to 16000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 15953 | 15952 | 11841 | -0.639 | 122 | -8.6e-5 | 0.8763 | -23.8 | -140.1 | 1.0e-5 |
| rubato, in blocks | 15952 | 15952 | 13327 | -0.639 | 122 | -8.6e-5 | 0.8763 | -23.8 | -140.1 | 1.0e-5 |
| `Strict150` | 16000 | 16000 | 11889 | 0.000 | 0 | 8.3e-9 | 0.9285 | -153.1 | -151.7 | 0.0e0 |
| `Strict180` | 16000 | 16000 | 11889 | 0.000 | 0 | 1.8e-9 | 0.9305 | -167.5 | -151.7 | 0.0e0 |

### 44100 to 48000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 47859 | 47858 | 35525 | 0.084 | 127 | -7.1e-5, -9.3e-5, -1.5e-4 | 0.9232 | -108.7 | -106.2 | 8.7e-6 |
| rubato, in blocks | 47859 | 47858 | 39983 | 0.084 | 127 | -7.1e-5, -9.3e-5, -1.5e-4 | 0.9232 | -108.7 | -106.2 | 8.7e-6 |
| `Strict150` | 48000 | 47999 | 35666 | 0.000 | 0 | -2.0e-8, -3.2e-8, 4.4e-8 | 0.9285 | -152.5 | -149.3 | 0.0e0 |
| `Strict180` | 48000 | 47999 | 35666 | 0.000 | 0 | -1.6e-9, -1.9e-8, -2.7e-8 | 0.9305 | -166.0 | -149.2 | 0.0e0 |

### 48000 to 44100 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 43980 | 43979 | 29986 | -0.085 | 128 | 2.8e-5, 9.2e-6, -4.0e-5 | 0.9209 | -97.8 | -109.1 | 3.7e-6 |
| rubato, in blocks | 43981 | 43980 | 33749 | -0.085 | 128 | 2.8e-5, 9.1e-6, -4.0e-5 | 0.9209 | -97.8 | -109.1 | 3.7e-6 |
| `Strict150` | 44100 | 44100 | 30106 | -0.000 | 0 | -3.0e-8, -2.6e-7, -5.4e-8 | 0.9285 | -152.5 | -150.3 | 0.0e0 |
| `Strict180` | 44100 | 44100 | 30106 | 0.000 | 0 | -6.6e-9, -2.2e-7, -1.1e-7 | 0.9306 | -164.7 | -150.3 | 0.0e0 |

### 48000 to 24000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 23935 | 23934 | 16319 | -0.502 | 123 | 3.9e-5, 3.9e-5 | 0.8965 | -35.4 | -142.0 | 4.3e-6 |
| rubato, in blocks | 23935 | 23934 | 18367 | -0.502 | 123 | 3.9e-5, 3.9e-5 | 0.8965 | -35.4 | -142.0 | 4.3e-6 |
| `Strict150` | 24000 | 24000 | 16384 | 0.000 | 0 | -3.4e-9, -2.4e-7 | 0.9294 | -150.3 | -152.8 | 0.0e0 |
| `Strict180` | 24000 | 24000 | 16384 | 0.000 | 0 | -2.8e-9, -2.4e-7 | 0.9313 | -151.2 | -152.8 | 0.0e0 |

### 96000 to 48000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 47935 | 47934 | 16319 | -0.502 | 123 | 3.8e-5, 3.9e-5, 4.0e-5 | 0.8965 | -35.4 | -142.4 | 4.3e-6 |
| rubato, in blocks | 47935 | 47934 | 18367 | -0.502 | 123 | 3.8e-5, 3.9e-5, 4.0e-5 | 0.8965 | -35.4 | -142.4 | 4.3e-6 |
| `Strict150` | 48000 | 48000 | 16384 | -0.000 | 0 | -6.9e-9, -2.1e-7, -1.1e-7 | 0.9294 | -150.3 | -152.9 | 0.0e0 |
| `Strict180` | 48000 | 48000 | 16384 | -0.000 | 0 | -3.2e-9, -2.1e-7, -1.1e-7 | 0.9313 | -151.2 | -152.9 | 0.0e0 |

### 8000 to 16000 Hz, `f32` in and out

| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the lower rate on, dB | beside a sine, dB | a constant wanders by |
|---|---|---|---|---|---|---|---|---|---|---|
| rubato, one call | 15740 | 15738 | 65276 | 0.992 | 128 | -7.3e-5 | 0.9232 | -119.8 | -134.8 | 8.3e-6 |
| rubato, in blocks | 15740 | 15738 | 73468 | 0.992 | 128 | -7.3e-5 | 0.9232 | -119.8 | -134.8 | 8.3e-6 |
| `Strict150` | 16000 | 15998 | 65536 | 0.000 | 0 | -3.6e-9 | 0.9312 | -149.6 | -151.3 | 0.0e0 |
| `Strict180` | 16000 | 15998 | 65536 | -0.000 | 0 | -1.0e-8 | 0.9326 | -148.8 | -151.3 | 0.0e0 |

- The first output frame does not stand at the first sample: it is up to two input frames early
  going down, and one output frame late from 8 to 16 kHz.
- About 125 input frames at the end never come out, 2.6 ms at 48 kHz, and the output is shorter
  by that.
- What lies from half the output rate on folds back at -21.8 dB from 48 to 16 kHz and at -35.4 dB
  from 96 to 48 kHz.
- When the length of a stream is a whole number of blocks of 4,096 frames, the flush pushes one
  more block, all silence. The lost end comes out then, and too much behind it: 12,244 frames
  from 48 to 16 kHz where 10,923 are right.

## Where this departs from the design

| Design | Here | Why |
|---|---|---|
| 220 taps for 150 dB, 270 for 180 | 224 and 272 | with the window as `soundkit_dsp` defines it, 220 leaves -152.5 dB for a factor of two, less than 3 dB to spare |
| 439 taps for the last halving | 467, and 503 for a doubling | the same, and the division of each phase |
| up to 1,280 phases, then the curve | also 1,280 phases with short doublings behind | so `Strict180` serves 11,025 to 384,000 Hz and the like |
| tables shared by all converters of a kind | shared by the clones of one | no global state; a clone costs no table |
| | `reset`, `ResampleConfig::new`, the error `Finished` | a second signal, a struct that can grow, and a push behind the end |
| | the error `Memory`, `Design::channel_bytes` | no room for the output is an answer and not the end of the program; what a channel takes is stated |
| `soundkit-meter` not used | a dev-dependency | its true peak judges the cut ends |

## Not done, and not known

- No real x86-64 processor and no Linux. Rosetta runs the same instructions, but it is not one.
- Without optimisation only 15 of the 60 planted faults are tried. A run of the first 51 was
  stopped after half an hour, before its end.
- The streaming path of the decoder was copied for the comparison with rubato and not called. It
  is private to its crate.
- No timing. The work for each output is stated by `design()` and nothing else.
- No listening. Everything here is generated signals.
- Kaiser's paper of 1974 was not opened. The window and its length formula are those of
  `soundkit_dsp`, and every filter is measured as built. Of J. O. Smith's text on resampling two
  sections were read: the bound on straight lines between stored taps, and the size of the table.
- The whole response through the curve was measured for four ratios of numbers around 1,300 to
  2,600. For 48,000 to 44,101 Hz and its like it was tried with tones, noise and sums of waves
  only: to see that response takes 33 million frames of impulses.
- Ratios over 256, and `Strict180` for ratios that need the curve, are errors.
- For ratios through the curve, and those that halve an odd number on the way, all images of one
  tone together were not added up.
- `Memory` covers the output only. The tables, and the few kilobytes that a channel keeps, are
  taken as any `Vec` takes them, and a program that has no room for these ends.
- Why SoX gives wrong first frames was not looked into: it may be `libsoxr` or how `ffmpeg` calls
  it. Neither its defaults nor `precision=28` alone were tried in the tables with silence around.
- The attack was on the form before these repairs. Nobody but their author has tried to break the
  repairs.

## The tables beside ffmpeg and SoX, as printed

Behind each value of a rival stands how `Strict150` did against it, and then `Strict180`.

### 44100 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.8e-9 | 5.0e-1 (win, win) | 5.7e-8 (tie, tie) | 5.7e-8 (tie, tie) | 5.5e-9 (tie, tie) | 5.5e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.9e-7 | 4.8e-9 | 5.0e-1 (win, win) | 5.7e-8 (tie, tie) | 5.7e-8 (tie, tie) | 5.5e-9 (tie, tie) | 5.5e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.4 | -185.3 | -6.0 (win, win) | -156.7 (loss, win) | -156.7 (loss, win) | -153.2 (tie, win) | -153.2 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.8722 (win, win) | 0.9616 (loss, loss) | 0.9616 (loss, loss) | 0.9961 (loss, loss) | 0.9961 (loss, loss) |
| beside a sine, dB | -164.7 | -205.7 | -44.6 (win, win) | -181.7 (loss, win) | -181.7 (loss, win) | -190.0 (loss, win) | -190.0 (loss, win) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 1.1e-7 (tie, tie) | 9.6e-12 (tie, tie) | 9.6e-12 (tie, tie) | 2.5e-12 (tie, tie) | 2.5e-12 (tie, tie) |
| a constant wanders by | 7.8e-16 | 8.9e-16 | 1.1e-5 (win, win) | 9.0e-10 (tie, tie) | 9.0e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | -2 (win, win) | -174 (win, win) | +0 (tie, tie) | -1088 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0836 | 0.0835 | 0.2461 (win, win) | 0.2461 (win, win) | 0.0470 (loss, loss) | 0.2461 (win, win) | 0.0039 (loss, loss) |
| ends of a tone that would go on, from its top | 0.0840 | 0.0840 | 0.0003 (loss, loss) | 0.0003 (loss, loss) | 0.0750 (loss, loss) | 0.0003 (loss, loss) | 0.0629 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0040 | 0.0040 | 0.0051 (win, win) | 0.0071 (win, win) | 0.0035 (tie, tie) | 0.0056 (win, win) | 0.0028 (loss, loss) |

### 48000 to 44100 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 2.0e-7 | 4.9e-9 | 1.3e0 (win, win) | 6.0e-8 (tie, tie) | 6.0e-8 (tie, tie) | 5.4e-9 (tie, tie) | 5.4e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 2.0e-7 | 4.9e-9 | 1.3e0 (win, win) | 6.0e-8 (tie, tie) | 6.0e-8 (tie, tie) | 5.4e-9 (tie, tie) | 5.4e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.5 | -185.5 | -10.4 (win, win) | -156.8 (loss, win) | -156.8 (loss, win) | -152.8 (tie, win) | -152.8 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.8466 (win, win) | 0.9613 (loss, loss) | 0.9613 (loss, loss) | 0.9961 (loss, loss) | 0.9961 (loss, loss) |
| beside a sine, dB | -171.8 | -204.2 | -95.1 (win, win) | -180.1 (loss, win) | -180.1 (loss, win) | -197.0 (loss, win) | -197.0 (loss, win) |
| a sine moved by, frames | 1.1e-12 | 1.1e-12 | 7.0e-8 (tie, tie) | 1.3e-11 (tie, tie) | 1.3e-11 (tie, tie) | 2.9e-12 (tie, tie) | 2.9e-12 (tie, tie) |
| a constant wanders by | 6.7e-16 | 8.9e-16 | 7.8e-6 (win, win) | 2.5e-10 (tie, tie) | 2.5e-10 (tie, tie) | 7.4e-11 (tie, tie) | 7.4e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | -1 (win, win) | -147 (win, win) | +0 (tie, tie) | -918 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0806 | 0.0809 | 0.2265 (win, win) | 0.2264 (win, win) | 0.0616 (loss, loss) | 0.2264 (win, win) | 0.0081 (loss, loss) |
| ends of a tone that would go on, from its top | 0.0620 | 0.0620 | 0.0002 (loss, loss) | 0.0002 (loss, loss) | 0.0534 (loss, loss) | 0.0002 (loss, loss) | 0.0418 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0041 | 0.0041 | 0.0072 (win, win) | 0.0071 (win, win) | 0.0035 (tie, tie) | 0.0055 (win, win) | 0.0028 (loss, loss) |

### 96000 to 44100 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 3.4e-7 | 7.1e-9 | 1.3e0 (win, win) | 6.1e-8 (tie, tie) | 6.1e-8 (tie, tie) | 5.7e-9 (tie, tie) | 5.7e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 3.4e-7 | 7.1e-9 | 1.3e0 (win, win) | 6.1e-8 (tie, tie) | 6.1e-8 (tie, tie) | 5.7e-9 (tie, tie) | 5.7e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -154.2 | -186.1 | -10.4 (win, win) | -156.8 (tie, win) | -156.8 (tie, win) | -152.8 (tie, win) | -152.8 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.8466 (win, win) | 0.9613 (loss, loss) | 0.9613 (loss, loss) | 0.9961 (loss, loss) | 0.9961 (loss, loss) |
| beside a sine, dB | -171.8 | -204.2 | -120.4 (win, win) | -189.7 (loss, win) | -189.7 (loss, win) | -208.4 (loss, loss) | -208.4 (loss, loss) |
| a sine moved by, frames | 1.1e-12 | 1.1e-12 | 3.6e-8 (tie, tie) | 6.4e-12 (tie, tie) | 6.5e-12 (tie, tie) | 1.4e-12 (tie, tie) | 1.4e-12 (tie, tie) |
| a constant wanders by | 6.7e-16 | 8.9e-16 | 2.4e-6 (win, win) | 6.5e-11 (tie, tie) | 6.5e-11 (tie, tie) | 1.6e-11 (tie, tie) | 1.6e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | -73 (win, win) | +0 (tie, tie) | -459 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0597 | 0.0616 | 0.5046 (win, win) | 0.5045 (win, win) | 0.0486 (loss, loss) | 0.5045 (win, win) | 0.0029 (loss, loss) |
| ends of a tone that would go on, from its top | 0.2810 | 0.2810 | 0.0003 (loss, loss) | 0.0003 (loss, loss) | 0.2767 (loss, loss) | 0.0003 (loss, loss) | 0.2709 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0127 | 0.0127 | 0.0249 (win, win) | 0.0247 (win, win) | 0.0123 (tie, tie) | 0.0238 (win, win) | 0.0119 (tie, tie) |

### 44100 to 96000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.8e-9 | 5.0e-1 (win, win) | 5.7e-8 (tie, tie) | 5.7e-8 (tie, tie) | 5.5e-9 (tie, tie) | 5.5e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.9e-7 | 4.8e-9 | 5.0e-1 (win, win) | 5.7e-8 (tie, tie) | 5.7e-8 (tie, tie) | 5.5e-9 (tie, tie) | 5.5e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.4 | -185.3 | -6.0 (win, win) | -156.7 (loss, win) | -156.7 (loss, win) | -152.9 (tie, win) | -152.9 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.8722 (win, win) | 0.9616 (loss, loss) | 0.9616 (loss, loss) | 0.9961 (loss, loss) | 0.9961 (loss, loss) |
| beside a sine, dB | -164.7 | -205.8 | -44.6 (win, win) | -181.7 (loss, win) | -181.7 (loss, win) | -190.0 (loss, win) | -190.0 (loss, win) |
| a sine moved by, frames | 2.9e-12 | 2.8e-12 | 6.6e-8 (tie, tie) | 8.3e-12 (tie, tie) | 8.3e-12 (tie, tie) | 4.0e-12 (tie, tie) | 4.0e-12 (tie, tie) |
| a constant wanders by | 7.8e-16 | 8.9e-16 | 1.1e-5 (win, win) | 9.0e-10 (tie, tie) | 9.0e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | -4 (win, win) | -348 (win, win) | +0 (tie, tie) | -2176 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.1584 | 0.1584 | 0.5556 (win, win) | 0.5555 (win, win) | 0.0930 (loss, loss) | 0.5555 (win, win) | 0.0081 (loss, loss) |
| ends of a tone that would go on, from its top | 0.5448 | 0.5448 | 0.0037 (loss, loss) | 0.0037 (loss, loss) | 0.5460 (win, win) | 0.0037 (loss, loss) | 0.5475 (win, win) |
| ends of a tone that would go on, from zero | 0.0131 | 0.0131 | 0.0514 (win, win) | 0.0513 (win, win) | 0.0132 (tie, tie) | 0.0512 (win, win) | 0.0133 (tie, tie) |

### 96000 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.4e-9 | 1.3e0 (win, win) | 6.1e-8 (tie, tie) | 6.1e-8 (tie, tie) | 5.5e-9 (tie, tie) | 5.5e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 7.8e-8 | 2.0e-9 | 4.2e-2 (win, win) | 3.3e-8 (tie, tie) | 3.3e-8 (tie, tie) | 3.1e-9 (tie, tie) | 3.1e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.6 | -185.9 | -10.3 (win, win) | -156.9 (loss, win) | -156.9 (loss, win) | -152.9 (tie, win) | -152.9 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9294 | 0.9312 | 0.8457 (win, win) | 0.9614 (loss, loss) | 0.9614 (loss, loss) | 0.9962 (loss, loss) | 0.9962 (loss, loss) |
| beside a sine, dB | -228.2 | -228.2 | -228.3 (tie, tie) | -228.2 (tie, tie) | -228.2 (tie, tie) | -227.7 (tie, tie) | -227.7 (tie, tie) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 8.9e-7 (tie, tie) | 4.6e-10 (tie, tie) | 4.6e-10 (tie, tie) | 5.2e-10 (tie, tie) | 5.2e-10 (tie, tie) |
| a constant wanders by | 1.1e-16 | 4.4e-16 | 0.0e0 (tie, tie) | 1.3e-15 (tie, tie) | 1.3e-15 (tie, tie) | 2.9e-15 (tie, tie) | 2.9e-15 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | -1 (win, win) | -80 (win, win) | +0 (tie, tie) | -500 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0688 | 0.0677 | 0.4459 (win, win) | 0.4458 (win, win) | 0.0351 (loss, loss) | 0.4458 (win, win) | 0.0032 (loss, loss) |
| ends of a tone that would go on, from its top | 0.2616 | 0.2616 | 0.0003 (loss, loss) | 0.0003 (loss, loss) | 0.2569 (loss, loss) | 0.0002 (loss, loss) | 0.2506 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0112 | 0.0112 | 0.0219 (win, win) | 0.0218 (win, win) | 0.0109 (tie, tie) | 0.0209 (win, win) | 0.0105 (tie, tie) |

### 192000 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | ffmpeg, defaults | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221` | ffmpeg, `filter_size=512:kaiser_beta=16:cutoff=@0.97221`, silence around | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752` | ffmpeg, `filter_size=4096:kaiser_beta=16:cutoff=@0.99752`, silence around |
|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 2.7e-7 | 7.8e-9 | 1.3e0 (win, win) | 6.2e-8 (tie, tie) | 6.2e-8 (tie, tie) | 6.2e-9 (tie, tie) | 6.2e-9 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.8e-7 | 4.0e-9 | 4.2e-2 (win, win) | 3.5e-8 (tie, tie) | 3.5e-8 (tie, tie) | 3.9e-9 (tie, tie) | 3.9e-9 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.6 | -185.9 | -10.3 (win, win) | -156.9 (loss, win) | -156.9 (loss, win) | -152.6 (tie, win) | -152.6 (tie, win) |
| 0.1 dB down at, parts of half the lower rate | 0.9294 | 0.9312 | 0.8457 (win, win) | 0.9614 (loss, loss) | 0.9614 (loss, loss) | 0.9962 (loss, loss) | 0.9962 (loss, loss) |
| beside a sine, dB | -228.2 | -228.2 | -228.3 (tie, tie) | -228.2 (tie, tie) | -228.2 (tie, tie) | -227.7 (tie, tie) | -227.7 (tie, tie) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 4.4e-7 (tie, tie) | 2.3e-10 (tie, tie) | 2.3e-10 (tie, tie) | 1.3e-10 (tie, tie) | 1.3e-10 (tie, tie) |
| a constant wanders by | 2.2e-16 | 4.4e-16 | 8.9e-16 (tie, tie) | 1.1e-15 (tie, tie) | 1.1e-15 (tie, tie) | 8.9e-16 (tie, tie) | 8.9e-16 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | -250 (win, win) | +0 (tie, tie) | -250 (win, win) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0441 | 0.0442 | 0.4274 (win, win) | 0.4273 (win, win) | 0.0281 (loss, loss) | 0.4273 (win, win) | 0.0017 (loss, loss) |
| ends of a tone that would go on, from its top | 0.3808 | 0.3808 | 0.0001 (loss, loss) | 0.0001 (loss, loss) | 0.3785 (loss, loss) | 0.0001 (loss, loss) | 0.3753 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0133 | 0.0133 | 0.0261 (win, win) | 0.0260 (win, win) | 0.0130 (tie, tie) | 0.0252 (win, win) | 0.0126 (tie, tie) |

### 44100 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.8e-9 | 7.8e-3 (win, win) | 6.2e-3 (win, win) | 7.4e-9 (tie, tie) | 7.4e-9 (tie, tie) | 2.3e-10 (tie, tie) | 2.3e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.9e-7 | 4.8e-9 | 7.8e-3 (win, win) | 6.2e-3 (win, win) | 7.4e-9 (tie, tie) | 7.4e-9 (tie, tie) | 2.3e-10 (tie, tie) | 2.3e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.4 | -185.3 | -131.7 (win, win) | -180.9 (loss, win) | -180.7 (loss, win) | -180.7 (loss, win) | -211.1 (loss, loss) | -211.1 (loss, loss) | -210.8 (loss, loss) | -210.8 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.9312 (loss, tie) | 0.9331 (loss, loss) | 0.9624 (loss, loss) | 0.9624 (loss, loss) | 0.9560 (loss, loss) | 0.9560 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -164.7 | -205.7 | -132.5 (win, win) | -184.6 (loss, win) | -188.7 (loss, win) | -188.7 (loss, win) | -216.5 (loss, loss) | -216.5 (loss, loss) | -218.7 (loss, loss) | -218.7 (loss, loss) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 1.7e-7 (tie, tie) | 1.5e-12 (tie, tie) | 1.6e-12 (tie, tie) | 1.6e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.8e-12 (tie, tie) | 1.8e-12 (tie, tie) |
| a constant wanders by | 7.8e-16 | 8.9e-16 | 4.8e-7 (win, win) | 2.7e-9 (win, win) | 8.5e-10 (tie, tie) | 8.5e-10 (tie, tie) | 5.1e-11 (tie, tie) | 5.1e-11 (tie, tie) | 3.6e-11 (tie, tie) | 3.6e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0836 | 0.0835 | 0.2659 (win, win) | 0.3561 (win, win) | 0.0966 (win, win) | 0.0419 (loss, loss) | 0.1038 (win, win) | 0.0512 (loss, loss) | 0.0633 (loss, loss) | 0.0039 (loss, loss) |
| ends of a tone that would go on, from its top | 0.0840 | 0.0840 | 0.0824 (loss, loss) | 0.0830 (tie, tie) | 0.0737 (loss, loss) | 0.0737 (loss, loss) | 0.0761 (loss, loss) | 0.0761 (loss, loss) | 0.0629 (loss, loss) | 0.0629 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0040 | 0.0040 | 0.0040 (tie, tie) | 0.0040 (tie, tie) | 0.0036 (tie, tie) | 0.0035 (tie, tie) | 0.0038 (tie, tie) | 0.0036 (tie, tie) | 0.0030 (loss, loss) | 0.0028 (loss, loss) |

### 48000 to 44100 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 2.0e-7 | 4.9e-9 | 7.8e-3 (win, win) | 2.3e-3 (win, win) | 6.2e-9 (tie, tie) | 6.2e-9 (tie, tie) | 2.4e-10 (tie, tie) | 2.4e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| off in the band up to 20 kHz, dB | 2.0e-7 | 4.9e-9 | 7.8e-3 (win, win) | 2.3e-3 (win, win) | 6.2e-9 (tie, tie) | 6.2e-9 (tie, tie) | 2.4e-10 (tie, tie) | 2.4e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.5 | -185.5 | -131.9 (win, win) | -180.7 (loss, win) | -180.8 (loss, win) | -180.8 (loss, win) | -211.1 (loss, loss) | -211.1 (loss, loss) | -210.8 (loss, loss) | -210.8 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.9312 (loss, tie) | 0.9332 (loss, loss) | 0.9624 (loss, loss) | 0.9624 (loss, loss) | 0.9560 (loss, loss) | 0.9560 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -171.8 | -204.2 | -130.8 (win, win) | -186.3 (loss, win) | -187.2 (loss, win) | -187.2 (loss, win) | -220.7 (loss, loss) | -220.7 (loss, loss) | -217.8 (loss, loss) | -217.8 (loss, loss) |
| a sine moved by, frames | 1.1e-12 | 1.1e-12 | 3.1e-7 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.4e-12 (tie, tie) | 1.4e-12 (tie, tie) |
| a constant wanders by | 6.7e-16 | 8.9e-16 | 4.2e-7 (win, win) | 2.9e-9 (win, win) | 8.9e-10 (tie, tie) | 8.9e-10 (tie, tie) | 3.6e-11 (tie, tie) | 3.6e-11 (tie, tie) | 3.9e-11 (tie, tie) | 3.9e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0806 | 0.0809 | 0.2867 (win, win) | 0.3108 (win, win) | 0.0769 (loss, loss) | 0.0573 (loss, loss) | 0.0842 (win, win) | 0.0641 (loss, loss) | 0.0399 (loss, loss) | 0.0081 (loss, loss) |
| ends of a tone that would go on, from its top | 0.0620 | 0.0620 | 0.0959 (win, win) | 0.1101 (win, win) | 0.0552 (loss, loss) | 0.0521 (loss, loss) | 0.0581 (loss, loss) | 0.0544 (loss, loss) | 0.0421 (loss, loss) | 0.0418 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0041 | 0.0041 | 0.0047 (tie, tie) | 0.0049 (tie, tie) | 0.0035 (tie, tie) | 0.0034 (tie, tie) | 0.0037 (tie, tie) | 0.0036 (tie, tie) | 0.0028 (loss, loss) | 0.0028 (loss, loss) |

### 96000 to 44100 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 3.4e-7 | 7.1e-9 | 7.8e-3 (win, win) | 2.3e-3 (win, win) | 6.2e-9 (tie, tie) | 6.2e-9 (tie, tie) | 2.4e-10 (tie, tie) | 2.4e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| off in the band up to 20 kHz, dB | 3.4e-7 | 7.1e-9 | 7.8e-3 (win, win) | 2.3e-3 (win, win) | 6.2e-9 (tie, tie) | 6.2e-9 (tie, tie) | 2.4e-10 (tie, tie) | 2.4e-10 (tie, tie) | 1.7e-10 (tie, tie) | 1.7e-10 (tie, tie) |
| images and aliases from half the lower rate on, dB | -154.2 | -186.1 | -131.3 (win, win) | -180.7 (loss, win) | -180.8 (loss, win) | -180.8 (loss, win) | -211.1 (loss, loss) | -211.1 (loss, loss) | -210.8 (loss, loss) | -210.8 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.9312 (loss, tie) | 0.9332 (loss, loss) | 0.9624 (loss, loss) | 0.9624 (loss, loss) | 0.9560 (loss, loss) | 0.9560 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -171.8 | -204.2 | -131.2 (win, win) | -186.3 (loss, win) | -187.3 (loss, win) | -187.3 (loss, win) | -220.7 (loss, loss) | -220.7 (loss, loss) | -217.8 (loss, loss) | -217.8 (loss, loss) |
| a sine moved by, frames | 1.1e-12 | 1.1e-12 | 4.8e-7 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.1e-12 (tie, tie) | 1.4e-12 (tie, tie) | 1.4e-12 (tie, tie) |
| a constant wanders by | 6.7e-16 | 8.9e-16 | 4.2e-7 (win, win) | 2.9e-9 (win, win) | 8.9e-10 (tie, tie) | 8.9e-10 (tie, tie) | 3.6e-11 (tie, tie) | 3.6e-11 (tie, tie) | 3.9e-11 (tie, tie) | 3.9e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0597 | 0.0616 | 0.0612 (win, tie) | 0.0636 (win, win) | 0.0401 (loss, loss) | 0.0401 (loss, loss) | 0.0542 (loss, loss) | 0.0543 (loss, loss) | 0.0029 (loss, loss) | 0.0029 (loss, loss) |
| ends of a tone that would go on, from its top | 0.2810 | 0.2810 | 0.3028 (win, win) | 0.3120 (win, win) | 0.2780 (loss, loss) | 0.2761 (loss, loss) | 0.2796 (loss, loss) | 0.2772 (loss, loss) | 0.2711 (loss, loss) | 0.2709 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0127 | 0.0127 | 0.0129 (tie, tie) | 0.0130 (tie, tie) | 0.0123 (tie, tie) | 0.0123 (tie, tie) | 0.0124 (tie, tie) | 0.0124 (tie, tie) | 0.0119 (tie, tie) | 0.0119 (tie, tie) |

### 44100 to 96000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.8e-9 | 7.8e-3 (win, win) | 6.2e-3 (win, win) | 7.4e-9 (tie, tie) | 7.4e-9 (tie, tie) | 2.3e-10 (tie, tie) | 2.3e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.9e-7 | 4.8e-9 | 7.8e-3 (win, win) | 6.2e-3 (win, win) | 7.4e-9 (tie, tie) | 7.4e-9 (tie, tie) | 2.3e-10 (tie, tie) | 2.3e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.4 | -185.3 | -131.7 (win, win) | -180.9 (loss, win) | -180.7 (loss, win) | -180.7 (loss, win) | -211.1 (loss, loss) | -211.1 (loss, loss) | -210.8 (loss, loss) | -210.8 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9283 | 0.9305 | 0.9312 (loss, tie) | 0.9331 (loss, loss) | 0.9624 (loss, loss) | 0.9624 (loss, loss) | 0.9560 (loss, loss) | 0.9560 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -164.7 | -205.8 | -132.6 (win, win) | -184.6 (loss, win) | -188.5 (loss, win) | -188.5 (loss, win) | -216.6 (loss, loss) | -216.6 (loss, loss) | -218.7 (loss, loss) | -218.7 (loss, loss) |
| a sine moved by, frames | 2.9e-12 | 2.8e-12 | 3.3e-7 (tie, tie) | 2.9e-12 (tie, tie) | 2.8e-12 (tie, tie) | 2.8e-12 (tie, tie) | 2.9e-12 (tie, tie) | 2.9e-12 (tie, tie) | 3.6e-12 (tie, tie) | 3.6e-12 (tie, tie) |
| a constant wanders by | 7.8e-16 | 8.9e-16 | 6.0e-7 (win, win) | 2.8e-9 (win, win) | 8.9e-10 (tie, tie) | 8.9e-10 (tie, tie) | 5.2e-11 (tie, tie) | 5.2e-11 (tie, tie) | 3.6e-11 (tie, tie) | 3.6e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.1584 | 0.1584 | 0.1541 (loss, loss) | 0.1681 (win, win) | 0.0918 (loss, loss) | 0.0835 (loss, loss) | 0.1032 (loss, loss) | 0.1006 (loss, loss) | 0.1244 (loss, loss) | 0.0082 (loss, loss) |
| ends of a tone that would go on, from its top | 0.5448 | 0.5448 | 0.5450 (tie, tie) | 0.5449 (tie, tie) | 0.5461 (win, win) | 0.5461 (win, win) | 0.5458 (win, win) | 0.5458 (win, win) | 0.5475 (win, win) | 0.5475 (win, win) |
| ends of a tone that would go on, from zero | 0.0131 | 0.0131 | 0.0140 (tie, tie) | 0.0142 (win, win) | 0.0137 (tie, tie) | 0.0132 (tie, tie) | 0.0136 (tie, tie) | 0.0132 (tie, tie) | 0.0137 (tie, tie) | 0.0133 (tie, tie) |

### 96000 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 1.9e-7 | 4.4e-9 | 5.0e-6 (tie, tie) | 1.4e-8 (tie, tie) | 6.0e-9 (tie, tie) | 6.0e-9 (tie, tie) | 2.2e-10 (tie, tie) | 2.2e-10 (tie, tie) | 1.4e-11 (tie, tie) | 1.4e-11 (tie, tie) |
| off in the band up to 20 kHz, dB | 7.8e-8 | 2.0e-9 | 3.4e-6 (tie, tie) | 5.7e-9 (tie, tie) | 3.1e-9 (tie, tie) | 3.0e-9 (tie, tie) | 1.2e-10 (tie, tie) | 1.2e-10 (tie, tie) | 7.7e-12 (tie, tie) | 7.7e-12 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.6 | -185.9 | -127.0 (win, win) | -178.6 (loss, win) | -172.5 (loss, win) | -173.5 (loss, win) | -203.3 (loss, loss) | -203.0 (loss, loss) | -202.0 (loss, loss) | -201.7 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9294 | 0.9312 | 0.9310 (tie, tie) | 0.9330 (loss, tie) | 0.9622 (loss, loss) | 0.9622 (loss, loss) | 0.9557 (loss, loss) | 0.9557 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -228.2 | -228.2 | -135.5 (win, win) | -216.3 (win, win) | -220.9 (win, win) | -220.9 (win, win) | -228.1 (tie, tie) | -228.1 (tie, tie) | -226.9 (tie, tie) | -226.9 (tie, tie) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 3.3e-8 (tie, tie) | 1.9e-12 (tie, tie) | 1.6e-12 (tie, tie) | 1.6e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.8e-12 (tie, tie) | 1.8e-12 (tie, tie) |
| a constant wanders by | 1.1e-16 | 4.4e-16 | 1.2e-7 (win, win) | 1.6e-10 (tie, tie) | 7.1e-11 (tie, tie) | 7.3e-11 (tie, tie) | 3.5e-12 (tie, tie) | 3.7e-12 (tie, tie) | 2.4e-13 (tie, tie) | 2.8e-13 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0688 | 0.0677 | 0.0602 (loss, loss) | 0.0628 (loss, loss) | 0.0322 (loss, loss) | 0.0322 (loss, loss) | 0.0370 (loss, loss) | 0.0370 (loss, loss) | 0.0032 (loss, loss) | 0.0032 (loss, loss) |
| ends of a tone that would go on, from its top | 0.2616 | 0.2616 | 0.2608 (tie, tie) | 0.2611 (tie, tie) | 0.2562 (loss, loss) | 0.2562 (loss, loss) | 0.2575 (loss, loss) | 0.2575 (loss, loss) | 0.2506 (loss, loss) | 0.2506 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0112 | 0.0112 | 0.0112 (tie, tie) | 0.0112 (tie, tie) | 0.0108 (tie, tie) | 0.0108 (tie, tie) | 0.0109 (tie, tie) | 0.0109 (tie, tie) | 0.0105 (tie, tie) | 0.0105 (tie, tie) |

### 192000 to 48000 Hz

|  | soundkit-resample, `Strict150` | soundkit-resample, `Strict180` | SoX, defaults | SoX, `precision=28` | SoX, `precision=28:cheby=1:cutoff=0.95` | SoX, `precision=28:cheby=1:cutoff=0.95`, silence around | SoX, `precision=33:cheby=1:cutoff=0.94` | SoX, `precision=33:cheby=1:cutoff=0.94`, silence around | SoX, `precision=33:cheby=1:cutoff=0.995` | SoX, `precision=33:cheby=1:cutoff=0.995`, silence around |
|---|---|---|---|---|---|---|---|---|---|---|
| off in the band up to 0.907, dB | 2.7e-7 | 7.8e-9 | 4.7e-6 (tie, tie) | 1.2e-8 (tie, tie) | 8.0e-9 (tie, tie) | 8.2e-9 (tie, tie) | 2.2e-10 (tie, tie) | 2.2e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| off in the band up to 20 kHz, dB | 1.8e-7 | 4.0e-9 | 4.3e-6 (tie, tie) | 8.0e-9 (tie, tie) | 7.0e-9 (tie, tie) | 7.1e-9 (tie, tie) | 2.0e-10 (tie, tie) | 1.9e-10 (tie, tie) | 1.6e-10 (tie, tie) | 1.6e-10 (tie, tie) |
| images and aliases from half the lower rate on, dB | -153.6 | -185.9 | -128.5 (win, win) | -181.0 (loss, win) | -178.5 (loss, win) | -178.8 (loss, win) | -207.0 (loss, loss) | -208.0 (loss, loss) | -207.1 (loss, loss) | -207.2 (loss, loss) |
| 0.1 dB down at, parts of half the lower rate | 0.9294 | 0.9312 | 0.9316 (loss, tie) | 0.9333 (loss, loss) | 0.9624 (loss, loss) | 0.9624 (loss, loss) | 0.9559 (loss, loss) | 0.9559 (loss, loss) | 0.9963 (loss, loss) | 0.9963 (loss, loss) |
| beside a sine, dB | -228.2 | -228.2 | -135.1 (win, win) | -221.4 (win, win) | -225.1 (win, win) | -225.2 (win, tie) | -228.1 (tie, tie) | -228.1 (tie, tie) | -226.9 (tie, tie) | -226.9 (tie, tie) |
| a sine moved by, frames | 1.4e-12 | 1.4e-12 | 3.3e-7 (tie, tie) | 1.4e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.5e-12 (tie, tie) | 1.8e-12 (tie, tie) | 1.8e-12 (tie, tie) |
| a constant wanders by | 2.2e-16 | 4.4e-16 | 1.8e-7 (win, win) | 5.6e-10 (tie, tie) | 6.0e-10 (tie, tie) | 6.0e-10 (tie, tie) | 1.6e-11 (tie, tie) | 1.6e-11 (tie, tie) | 1.7e-11 (tie, tie) | 1.7e-11 (tie, tie) |
| length of long signals off by, frames | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| length of 1 to 1,000 frames off by | +0 | +0 | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) | +0 (tie, tie) |
| true peak, silence outside, dB | 0.0441 | 0.0442 | 0.0413 (loss, loss) | 0.0424 (loss, loss) | 0.0253 (loss, loss) | 0.0253 (loss, loss) | 0.0301 (loss, loss) | 0.0301 (loss, loss) | 0.0017 (loss, loss) | 0.0017 (loss, loss) |
| ends of a tone that would go on, from its top | 0.3808 | 0.3808 | 0.3624 (loss, loss) | 0.3622 (loss, loss) | 0.3596 (loss, loss) | 0.3781 (loss, loss) | 0.3601 (loss, loss) | 0.3787 (loss, loss) | 0.3564 (loss, loss) | 0.3753 (loss, loss) |
| ends of a tone that would go on, from zero | 0.0133 | 0.0133 | 0.0135 (tie, tie) | 0.0135 (tie, tie) | 0.0132 (tie, tie) | 0.0129 (tie, tie) | 0.0133 (tie, tie) | 0.0130 (tie, tie) | 0.0129 (tie, tie) | 0.0126 (tie, tie) |
