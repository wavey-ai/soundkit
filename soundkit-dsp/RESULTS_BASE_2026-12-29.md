# soundkit-dsp: the base of the measuring crates

29 December 2026. This document covers the first form of `soundkit-dsp`:
`det`, `kernel` (scalar only), `window`, `fir`, `iir` (running sections and
their gain), `rng`, `signal` and the source rule. The crates `soundkit-meter`,
`soundkit-resample`, `soundkit-pcm`, `soundkit-file` and `soundkit-psycho`
exist from the same day and are empty but for the error type of
`soundkit-meter`.

## What ran, and where

One machine: Apple M4, macOS 27.2.1, rustc 1.100.0 (0ef1bc386, 2026-11-09).
Three targets:

| Target | How it ran |
|---|---|
| `aarch64-apple-darwin` | natively |
| `x86_64-apple-darwin` | through Rosetta 2, which **stands in for a real x86-64 processor** |
| `wasm32-wasip1` | in Node v26.13.1 with its built-in WASI |

| Command | Result |
|---|---|
| `cargo fmt -p X --check`, all six crates | passed |
| `cargo clippy -p X --all-targets --all-features --no-deps -- -D warnings`, all six crates | passed; cargo notes that `soundkit-meter` does not use `soundkit-dsp` yet |
| `cargo test -p soundkit-dsp --all-features` | 16 passed, 0 failed, 1 ignored (it prints the golden files) |
| the same with `--release` | the same |
| `cargo test -p soundkit-dsp --release golden` on the three targets | passed on each |
| the acceptance suite and the tests of the source rule, in release, on x86-64 and wasm32 | passed; the test that reads the source folder is ignored on wasm32, where the program sees no files |
| `cargo build --target wasm32-unknown-unknown --release`, all six crates | passed |
| `cargo tree -p soundkit-dsp -e normal` | `soundkit-dsp` and nothing else |

## The same bits on three targets

91 results, each a list of `f64`, are digested over their bits. The golden
files as printed on each target are byte for byte the committed ones. In a
build without optimisation, run on arm64 only, they are the same too.

| File | Digests | SHA-256 of the file, on arm64, x86-64 (Rosetta) and wasm32 alike |
|---|---:|---|
| `golden/det.tsv` | 14 | `9f16c0d0e9c4c1817e5f60013678d3876c65331977c5e548bca5b3b003965f7a` |
| `golden/kernel.tsv` | 2 | `a1f06aecb101610ddd20778d0b314b4e75091617e8bc89d4b976d21606cc1399` |
| `golden/window.tsv` | 6 | `e0f63e6c59414600df527022715b451a9fb2abcb2baef47c3894084dfaa65e57` |
| `golden/fir.tsv` | 8 | `6e45fe186e8d3d89a203bfb79a671841b841adb290b48286e506329bac748744` |
| `golden/iir.tsv` | 2 | `b535e81a9c21faf224ea5744c762cf80a8d2b7c81eac2943ee880388299b0d73` |
| `golden/rng.tsv` | 2 | `d0930edcfaa58b3e744455a40b8f80ad77c854d3a84edeeba2d7ea1c377f996d` |
| `golden/signal.tsv` | 57 | `f59e60028b14609c39cc40fb1530b122ec808ddc9183105354b05d0022bd7c38` |

## `det` against double-double arithmetic

4,096 points for each function. The second form is written apart in
`tests/common/dd.rs`, with other methods (Newton's iteration for the
logarithm, an integral for the Bessel function). Its constants, `e` and
`I0(1)` agree with published digits to 4e-32 of their size.

| Function | Largest error, units in the last place | Values that are not the nearest `f64` |
|---|---:|---:|
| `sin` | 0.5100 | 9 |
| `cos` | 0.5147 | 7 |
| `tan` | 0.5027 | 3 |
| `atan` | 0.4999 | 0 |
| `exp` | 0.5101 | 5 |
| `ln` | 0.4998 | 0 |
| `log10` | 0.5000 | 0 |
| `db_from_power` | 0.4999 | 0 |
| `gain_from_db` | 0.5138 | 5 |
| `bessel_i0` | 0.4999 | 0 |
| `pow` | 0.5131 | 10 |
| `atan2` | 0.5000 | 0 |

An error of 0.5 is the least that rounding allows. These are the largest
errors at the points that were tried and not a proof for every `f64`. The
inputs cover: turns within one turn, down to 1e-12 and up to a million;
arguments of `exp` within 600; numbers from 1e-250 to 1e250 and close to 1;
`I0` up to 680. The quarters of a turn, whole powers of ten, zeros, infinities
and NaN are checked one by one.

## The other parts

| Part | Checked against | Largest difference |
|---|---|---:|
| Dot product, lengths 0 to 1,024 | the written order, in the plainest form | none, bit for bit |
| Kaiser window | its formula with the double-double Bessel function | 2.0e-15 of a value |
| `kaiser_beta`, `kaiser_len` | values worked by hand | under 1e-9; none |
| `low_pass` | windowed ideal low-pass, summed directly | 5.6e-17 on a tap |
| `apply`, `upfirdn` | direct sums over whole numbers; the bits at the ends against full rows over zeros | none |
| `fir::gain_at` | the double-double sum, 300 taps | 3.3e-16 |
| `Sections::process` | the difference equation on numbers with few bits; calls of 1 to 1,024 samples against one call | none, bit for bit |
| `Sections::gain_at` | double-double, from 2.6e-5 turns a sample up | 2.5e-13 of the gain |
| `rng::word` | ten written values and the same mixing in 128-bit integers | none |
| `rng::uniform` | chi-square over 256 bins, 262,144 draws | 248.2, where 255 is the mean |
| Streams, seeds, later pieces of one stream | correlation over 262,144 pairs | 0.0033; five standard deviations are 0.0098 |
| `sine` | double-double at whole-number time | 5.6e-17 of full size, also after 300,000 samples |
| `pink`, its filter | `1 / f` from 1e-5 to 0.5 of the rate | 0.114 dB |
| `band_noise` | a direct transform of one period | equal lines inside; outside at most 4e-34 a line |
| `sweep` | the phase in whole numbers | 2.8e-12 |
| `impulses` | the integral over the stated spectrum | 1.4e-13 |

A low-pass made with the formulas for 100 dB measures 100.5 dB. That fits the
note at `kaiser_beta`: the formula lands about on the figure, not under it.
The figures in this table are those of arm64. The checks themselves use the
standard library, so the last digit of a tiny one can differ on another target.

## The EBU signals

Read in full for this: EBU Tech 3341, version 4, November 2023, and EBU Tech
3342, version 4, November 2023. The tables were typed twice, once in
`src/signal/ebu.rs` and once in the test.

- **Tones** (Tech 3341 cases 1 to 6 and 9 to 14, Tech 3342 cases 1 to 4): 54
  parts at 8, 11.025, 44.1, 48, 88.2, 96, 176.4 and 192 kHz. Every tone begins
  and ends on the sample nearest to its stated time, five milliseconds at each
  end lie within 2e-16 of the formula, and the part ends where it should. At
  48 kHz every frame of every tone is read, 39,427,200 in all, and each level
  is the stated one within 1e-9 dB.
- **Expected readings**: 63 parts with the values and tolerances of the tables.
- **True-peak tones** (cases 15 to 19): equal to the sine of the table under
  the stated fades, within 1e-14.
- **Cases 20 to 23**: the document says "lowpass filtered" and names no filter.
  With the one chosen here the curve through the samples peaks at -0.125 dB in
  all four, inside the tolerance of +0.2 and -0.4 dB; the largest samples are
  -0.16, -0.56, -2.65 and -0.56 dB. These cases have no single right answer.
- Left open by the document and chosen here: the length of cases 15 to 23
  (half a second), the shape of every fade and the length of the "short" one
  (half a cosine wave, 10 ms), the place of the loud period (the middle).
- Cases 7 and 8 of Tech 3341 and 5 and 6 of Tech 3342 are recorded programmes.
  They are refused by name.

## Planted faults

46 wrong versions, every one caught by a check that knows the right answer. A
golden file alone does not count. The two source faults that name fused forms
and features run in 47 and 4 spellings, three others in 3, 7 and 3.

| Fault | Caught by |
|---|---|
| `MulAddInTheKernel` | dot_has_the_written_order, golden_kernel |
| `MulAddInTheKernelSource` | sources_keep_the_rule |
| `FusedIntrinsicInTheKernelSource`, 47 spellings | sources_keep_the_rule |
| `FusedFeatureInTheKernelSource`, 4 spellings | sources_keep_the_rule |
| `SumJoinedInAnotherOrder` | dot_has_the_written_order, golden_kernel |
| `FourPartialSums` | dot_has_the_written_order, golden_kernel |
| `TapsCountedFromTheFirstOneUsed` | apply_is_the_direct_sum, golden_fir |
| `StandardSineInDet` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `StandardSineInDetSource`, 3 spellings | sources_keep_the_rule |
| `MethodOffTheListInTheSource`, 7 spellings | sources_keep_the_rule |
| `FloatMaxInTheSource`, 3 spellings | sources_keep_the_rule |
| `MaxOfTheStandardLibrary` | det_at_the_edges |
| `TurnsInOnePieceOfTau` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `ExponentialSeriesTooShort` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `LogarithmRoundedTwice` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `PowerWithTheLogarithmInOnePiece` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `GainWithTheDecibelsDividedFirst` | det_is_within_one_unit_of_the_reference, golden_det |
| `BesselSeriesTooShort` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `AngleWithoutTheQuadrant` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `SilenceAsMinusInfinity` | det_at_the_edges, det_is_within_one_unit_of_the_reference, golden_det |
| `WindowForAPeriodicFrame` | golden_window, kaiser_window_is_its_formula, low_pass_is_its_formula |
| `BetaByTheFormulaForHighRejection` | golden_window, kaiser_choices_are_their_formulas |
| `LengthRoundedDown` | golden_window, kaiser_choices_are_their_formulas |
| `LowPassNotScaled` | golden_fir, low_pass_is_its_formula |
| `PhasesInRowsOfNeighbours` | golden_fir, polyphase_is_a_split_of_the_prototype |
| `ApplyOneSampleLate` | apply_is_the_direct_sum, golden_fir |
| `ConversionWithoutItsTail` | golden_fir, upfirdn_is_zero_stuffing_filtering_and_picking |
| `GainTurningTheOtherWay` | biquad_gain_is_that_of_its_impulse_response, fir_gain_is_the_direct_sum, golden_fir |
| `FeedbackWithTheWrongSign` | biquad_gain_is_that_of_its_impulse_response, biquad_is_its_difference_equation, golden_iir |
| `MemoryLostBetweenCalls` | biquad_keeps_its_memory_between_calls, golden_iir |
| `OneStreamForAllChannels` | golden_rng, random_streams_are_unlike, random_words_at_ten_keys |
| `NoiseThatRepeats` | golden_rng, random_numbers_are_evenly_spread, random_streams_are_unlike, random_words_at_ten_keys |
| `PhaseAddedUpInAFloat` | golden_signal, sine_is_its_formula_at_every_time |
| `PinkNoiseThatIsWhite` | golden_signal, pink_noise_falls_3_db_an_octave |
| `PinkNoiseThatIsBrown` | golden_signal, pink_noise_falls_3_db_an_octave |
| `BandAThirdTooWide` | band_noise_holds_nothing_outside, golden_signal |
| `SweepAtTwiceItsSlope` | golden_signal, sweep_moves_in_a_straight_line |
| `ImpulsesMovedToTheNearestSample` | golden_signal, impulses_are_their_spectrum |
| `LevelAsRms` | ebu_loud_period_peaks_between_the_samples, ebu_peak_tones_are_their_formulas, ebu_tones_have_their_lengths_and_levels, golden_signal |
| `LevelTenthsLost` | ebu_loud_period_peaks_between_the_samples, ebu_peak_tones_are_their_formulas, ebu_tones_have_their_lengths_and_levels, golden_signal |
| `ToneCutToWholeSeconds` | ebu_parts_read_the_same_in_pieces, ebu_tones_have_their_lengths_and_levels, golden_signal |
| `SurroundLevelsInTheCentre` | ebu_tones_have_their_lengths_and_levels, golden_signal |
| `PhaseOfTheTableLeftOut` | ebu_peak_tones_are_their_formulas, golden_signal |
| `PeakToneWithoutItsFades` | ebu_loud_period_peaks_between_the_samples, ebu_parts_read_the_same_in_pieces, ebu_peak_tones_are_their_formulas, golden_signal |
| `AllFourOffsetsAlike` | ebu_loud_period_peaks_between_the_samples, ebu_refuses_what_it_cannot_make, golden_signal |
| `ReadingsOfTheCaseBefore` | ebu_readings_are_those_of_the_tables |

The whole suite runs once a fault. The spellings of one fault differ in the
source text only, so from the second on only the check of the sources runs.
Without optimisation the run stops at the first check that catches the fault.

## What rests on a second source

- Kaiser's formulas for `beta` and the length are the ones that signal
  processing texts repeat. His paper of 1974 was not opened.
- SplitMix64: the paper of 2014 was not opened. The mixing agrees with the
  usual example list for the state 1234567, typed from memory.

## What was not done

- No real x86-64 processor: Rosetta stands in for it. No Linux.
- No timing of any kind.
- No vector form of the dot product. `dot` calls `dot_scalar`.
- Hann windows, Butterworth, bell and shelf, zero-phase filtering, transforms,
  spectra, correlation, alignment, statistics and `from_gains` come later.
- No comparison with an outside program.
- A host that flushes subnormal numbers to zero was not tried. The promise of
  equal bits does not cover it.
- The source rule reads text without types. It cannot see `%` on floats, sums
  whose order depends on the data, or a call that a macro hides.
- `as_chunks` and `is_multiple_of` are used, as clippy asks, so the crate needs
  Rust 1.88 or later. That was not tried with an older compiler.
- On 30 December somebody else cut `dot` at 2,048 values to see whether the suite
  notices. It does (`every_check_passes`). No wider attack on this crate is on record.
