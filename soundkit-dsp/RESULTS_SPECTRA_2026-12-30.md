# soundkit-dsp: transforms, spectra, correlation, alignment, filter designs

30 December 2026. This document covers what `soundkit-dsp` gained after its
first form: `fft`, `spectral`, `correlate`, `align` and `stats`, the Hann
windows, `iir::{butterworth, bell, shelf, zero_phase}` and `fir::from_gains`.

## What ran, and where

One machine: Apple M4, macOS 27.2, rustc 1.100.0 (0ef1bc386, 2026-11-09).
Three targets:

| Target | How it ran |
|---|---|
| `aarch64-apple-darwin` | natively |
| `x86_64-apple-darwin` | through Rosetta 2, which **stands in for a real x86-64 processor** |
| `wasm32-wasip1` | in Node v26.13.1 with its built-in WASI |

| Command | Result |
|---|---|
| `cargo fmt -p soundkit-dsp --check` | passed |
| `cargo clippy -p soundkit-dsp --all-targets --all-features --no-deps -- -D warnings` | passed |
| `cargo doc -p soundkit-dsp --all-features --no-deps`, warnings as errors | passed |
| `cargo test -p soundkit-dsp` | 31 passed, 0 failed, 3 ignored |
| the same with `--release` | 32 passed, 0 failed, 2 ignored |
| the golden files, the acceptance suite, the refusals, the unit tests and the source rule, in release, on x86-64 and wasm32 | passed; the test that reads the source folder is ignored on wasm32 |
| `cargo build -p soundkit-dsp --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-dsp -e normal` | `soundkit-dsp` and nothing else |
| `cargo test -p soundkit-meter --release` | 67 passed, 0 failed, 9 ignored |

Two ignored tests print the golden files. The third, on 40 s at 48 kHz, runs
only with optimisation. The planted faults ran on arm64 only.

## The same bits on three targets

99 new results are digested over their bits. The digests are met on arm64,
with and without optimisation, on x86-64 and on wasm32. The seven golden files
from before are not touched, and are met too.

| File | Digests | SHA-256 of the file |
|---|---:|---|
| `golden/fft.tsv` | 52 | `8b908253b1eaf55210beec771e02e02d81e07c524ec4c3782f8b336e2d9e5dd7` |
| `golden/hann.tsv` | 10 | `72193f3424853a92027503850033fbd8b6e044af344e509cfd8f9a418535653f` |
| `golden/spectral.tsv` | 7 | `1b9fd22f7f262954e4ebff3a642cfdff4ca9c13055bf0757b24c839389c38e79` |
| `golden/correlate.tsv` | 4 | `6bb1221d35c124085ff193b5e5453ca02dcefd92492ace076dbee0dcf7d7e0fc` |
| `golden/stats.tsv` | 2 | `73ad699ef4a6a3e2ee911fdcc86f1cf2f6a15edca809eeae0bbe0afa62b3639a` |
| `golden/iir_design.tsv` | 18 | `38cca99583d54abf1197c099512cbe9bd561270c3ad8cb097e62dae43ced1d44` |
| `golden/fir_design.tsv` | 3 | `6342d8cf71db71e53d49df54e077539a00fd79096da03a861b86f20db9a6e2cd` |
| `golden/align.tsv` | 3 | `1cdf4bdb1fb1ed88f3fd3400770687b239d67d7cbca645bb359c0921206f787b` |

`window`, `iir` and `fir` had golden files already. What came to them has files
of its own (`hann`, `iir_design`, `fir_design`), so the old ones stay as they
were.

## What was measured

The figures are those of arm64. Signals have values of about 1.

| Part | Checked against | Largest difference |
|---|---|---:|
| Transform, 1 to 256 points | the direct sum in double-double, every bin | 6.2e-15 of a bin |
| Transform, 4,096 points | the same, at 16 bins | 2.9e-14 |
| Transform, 2^14 to 2^17 points | the direct sum in `f64`, 7 bins each | 9.2e-12, which holds the error of that sum |
| Any length, 1 to 1,000, 1,500 and 3,969 | the direct sum, 5 bins each | 1.9e-13 |
| 100,003 (a prime) and 661,500 points | the direct sum, 4 bins each | 1.6e-11; forward and back 2.8e-15 |
| Forward, then inverse, 1 to 2^17 points | the signal | 1.6e-15 |
| Parseval, the same sizes | the energy | 3.9e-15 of it |
| `cross_products` | direct sums at every lag | 1.8e-14 |
| `analytic`, `envelope` | sines and a carrier with a known swing | 2.0e-15, 5.1e-14 |
| Hann windows | the formula in double-double | 1.1e-16 |
| `welch` of a sine of size `A` on a bin | `A^2 / 2`: two thirds in its bin, a sixth on either side | 3.3e-16 of the power |
| `welch`, all bins added | the mean square under the window | 6.7e-16 of it |
| Coherence of a signal with itself, down to -240 dB | 1 | 1.6e-15, never over 1 |
| Coherence of two noises, 7 and 31 segments | `(1 + (K - 1) / (18 K)) / K` | 0.1475 for 0.1497, 0.0339 for 0.0340 |
| Coherence where a half is shared | 0.5 | 0.4993 |
| Transfer with noise on the output | 0.5 | 0.4988 |
| Butterworth, orders 1 to 11 | -3.0103 dB at the edge, `-10 log10(1 + 4^n)` at twice the bent edge | 4.4e-13 dB |
| Butterworth, seven filters at 399 frequencies | `1 / (1 + x^(2 n))` | 6.7e-9 of the pass band, by a corner at 1 Hz |
| Bell, shelves | the cookbook's coefficients; its analogue curves | 8.9e-16; 2.6e-12 dB |
| `zero_phase` on an impulse | its own mirror; the squared gain | 5.7e-16; 9.1e-14 |
| `from_gains` | the sum by hand, 1 to 65 taps; the curve itself, 4,097 taps | 1.4e-15; 7.6e-8 |

**The calibration on seconds that were not seen.** Noise through a low-pass of
second order at 1,200 Hz, a gain of 1.7 and a delay of 17 samples. The transfer
read on the first 7 s foretells seconds 8 to 13 with an error of 0.00076 of
their size; 0.002 was the limit. One sample early or late the error is 0.145.

**Alignment.** All signals are made up.

- Delays of 0, 1, 1,234, -777, 20,000, 12,345 and -7 frames, and a piece cut
  out 70,000 frames into a signal, both ways round: each found to the frame.
- One channel of two turned over: the same lag, and only that channel says so.
  A weaker echo the right way up does not hide it.
- Copies with every frequency turned by -0.4 to 0.35 of a turn: the lag stays.
- A clock slow by one part in 300,000 over 40 s at 48 and 44.1 kHz, with the
  settings of the method: each block of 15 s reads the lag of its middle within
  half a frame (12,346, 12,349 and 12,351 for 12,346.2, 12,348.6 and 12,350.6).
- Blocks that are turned over, silent, or that jump by ten frames are told one
  by one.

## Against the code it was taken from

The tools existed in an older program. That code and this crate were run on the
same made-up signals by a throwaway program, which is not kept here. 1e-9 was
the limit.

| Part | Largest difference |
|---|---:|
| Transforms of 1,024, 65,536, 441 and 100,003 points | 9.5e-16 of the largest bin |
| Products at every lag, 9,000 by 7,000 values | 1.4e-12 |
| Analytic signal | 3.4e-15 |
| Coherence, 4,097 bins | 2.1e-15 |
| Band-pass of order 4, forward and backward, five bands | 1.6e-13 |
| Percentiles, median | none |
| Alignment, five pairs of 31 to 40 s, eleven blocks | the same lags and lengths; envelope 6.4e-14, phase 1.9e-16 turns, coherence 4.4e-16 |

One of the pairs shares only half of its power, one passes a filter that turns
the phase. The older program thinned the signals with its rate converter, which
stays behind; here a low-pass and every sixth frame do it. The lags did not
differ on any pair. On signals where two rough lags are about as strong, they
can.

## Planted faults

100 wrong versions, every one caught by a check that knows the right answer;
the golden files are not asked. Among them are the six that had to be caught:
the sign of the turning factors, bins out of order, a wrong Hann window, no
pre-warp, order 2 for order 4, and coherence from one segment.

| Fault | Caught by |
|---|---|
| `TwiddleWithTheOtherSign` | a_wave_lands_in_its_bin, fft_is_the_direct_sum, large_ffts_are_the_direct_sum, any_length_is_the_direct_sum, long_odd_lengths_are_the_direct_sum |
| `BinsLeftScrambled` | a_wave_lands_in_its_bin, fft_is_the_direct_sum, large_ffts_are_the_direct_sum |
| `BinsLeftScrambledOverTheTable` | a_wave_lands_in_its_bin, large_ffts_are_the_direct_sum |
| `InverseNotScaled` | forward_and_back_and_the_same_energy |
| `ScaleSharedByBothWays` | a_wave_lands_in_its_bin, fft_is_the_direct_sum, large_ffts_are_the_direct_sum, forward_and_back_and_the_same_energy |
| `ChirpAngleOfTheWholeSquare` | a_wave_lands_in_its_bin, fft_is_the_direct_sum, any_length_is_the_direct_sum, long_odd_lengths_are_the_direct_sum |
| `ChirpInAShortRing` | a_wave_lands_in_its_bin, any_length_is_the_direct_sum, long_odd_lengths_are_the_direct_sum |
| `LengthFilledUpToAPowerOfTwo` | a_wave_lands_in_its_bin, any_length_is_the_direct_sum, long_odd_lengths_are_the_direct_sum |
| `MirrorNotTurnedOver` | real_signals_have_the_bins_of_complex_ones |
| `OneBinShortOfHalfTheRate` | real_signals_have_the_bins_of_complex_ones |
| `PairSwapped` | two_real_signals_in_one_transform |
| `PairPowerOfOneSide` | two_real_signals_in_one_transform |
| `PairBackWithOddEnds` | two_real_signals_in_one_transform |
| `LagsTheOtherWay` | cross_products_are_the_sums_by_hand |
| `LagsThatMeetAtTheEnds` | cross_products_are_the_sums_by_hand |
| `ProductsFromOneTransform` | cross_products_are_the_sums_by_hand |
| `AnalyticNotDoubled` | analytic_turns_a_quarter |
| `AnalyticTurnedForward` | analytic_turns_a_quarter |
| `EnvelopeIsTheWaveWithoutItsSign` | envelope_is_the_size_and_not_the_wave |
| `PeriodicHannWithBothEnds` | hann_windows_are_their_formulas |
| `SymmetricHannWithoutItsLastValue` | hann_windows_are_their_formulas |
| `HannWithoutItsZeros` | hann_windows_are_their_formulas |
| `HannBetweenTheFrames` | hann_windows_are_their_formulas |
| `SineForHann` | hann_windows_are_their_formulas |
| `GainOfAnEmptyBin` | spectra_are_those_of_the_plain_form, transfer_is_not_moved_by_noise |
| `EmptyBinsFloored60DbUnderTheStrongest` | spectra_are_those_of_the_plain_form, transfer_is_not_moved_by_noise |
| `BandWithItsUpperEdge` | mean_of_band_by_hand |
| `BandOneBinOff` | mean_of_band_by_hand |
| `BandReadWithTheCountOfTheBins` | mean_of_band_by_hand |
| `PercentileByTheNearestRank` | percentile_and_median_by_hand |
| `PercentileAtTheShareOfAll` | percentile_and_median_by_hand |
| `PercentileThatSkipsWhatIsNoNumber` | percentile_and_median_by_hand |
| `MedianIsTheUpperMiddle` | percentile_and_median_by_hand |
| `NoPreWarp` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere |
| `OrderTwoForFour` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable |
| `OrderOfTheBandPassCountsItsPoles` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable |
| `OneFilterTwiceForTwiceTheOrder` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable |
| `CornersOverHalfTheRateForTheRate` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere |
| `LastSectionForgotten` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable, zero_phase_goes_on_at_the_ends |
| `BellWithTheGainTwice` | bell_has_its_gain_and_its_width, bell_and_shelf_are_the_cookbook |
| `BellWithTheWidthOfItsPoles` | bell_has_its_gain_and_its_width, bell_and_shelf_are_the_cookbook |
| `BellWithoutPreWarp` | bell_has_its_gain_and_its_width, bell_and_shelf_are_the_cookbook |
| `ShelvesSwapped` | shelf_has_its_two_levels, bell_and_shelf_are_the_cookbook |
| `ShelfWithoutTheRootOfTheGain` | bell_and_shelf_are_the_cookbook |
| `ForwardOnly` | zero_phase_is_symmetric, zero_phase_goes_on_at_the_ends |
| `ForwardTwice` | zero_phase_is_symmetric, zero_phase_goes_on_at_the_ends |
| `EndsFromRest` | zero_phase_goes_on_at_the_ends |
| `EndsCutOff` | zero_phase_goes_on_at_the_ends |
| `EndsMirrored` | zero_phase_goes_on_at_the_ends |
| `EndsTooShort` | zero_phase_goes_on_at_the_ends |
| `SharpestSectionFirst` | butterworth_is_stable |
| `TapsNotWindowed` | taps_from_gains_are_the_sum_by_hand, taps_from_gains_follow_the_curve |
| `CurveReadAtAsManyStepsAsTaps` | taps_from_gains_are_the_sum_by_hand, taps_from_gains_follow_the_curve |
| `GainsReadAsDecibels` | taps_from_gains_are_the_sum_by_hand, taps_from_gains_follow_the_curve |
| `TapsOneFrameLate` | taps_from_gains_are_the_sum_by_hand, taps_from_gains_follow_the_curve |
| `StandardSineInTheTransform` | sources_of_step_five_keep_the_rule |
| `SumOfAnIteratorInTheSpectra` | sources_of_step_five_keep_the_rule |
| `MulAddInTheSections` | sources_of_step_five_keep_the_rule |
| `CurveWithTheEnergyAsADifference` | lag_curve_is_the_sums_by_hand |
| `CurveWithTheEnergyOfAll` | lag_curve_is_the_sums_by_hand |
| `CurveOneLagOff` | lag_curve_is_the_sums_by_hand |
| `SymmetricWindow` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one, transfer_is_not_moved_by_noise |
| `NoWindow` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, transfer_foretells_what_it_has_not_seen |
| `ScaledForAmplitudes` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one |
| `HalfThePower` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one |
| `EndsDoubled` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one |
| `MeanKept` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one |
| `LastSegmentLeftOut` | welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, coherence_needs_two_segments, transfer_is_not_moved_by_noise, transfer_foretells_what_it_has_not_seen |
| `PartSegmentsCounted` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, coherence_needs_two_segments, transfer_is_not_moved_by_noise, transfer_foretells_what_it_has_not_seen |
| `HopOfHalfASegment` | welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one |
| `SumAndNotMean` | welch_of_a_sine_is_half_its_square, welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one |
| `ShortSignalEndsBoth` | spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one |
| `OneSegmentOnly` | welch_adds_up_to_the_mean_square, spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, coherence_of_a_mixture_is_its_share, coherence_needs_two_segments, transfer_is_not_moved_by_noise, transfer_foretells_what_it_has_not_seen |
| `OneSegmentIsEnough` | spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, coherence_needs_two_segments |
| `NotSquared` | spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, coherence_of_a_mixture_is_its_share, transfer_is_not_moved_by_noise |
| `PowersOfTheFirstOnly` | spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, coherence_of_two_noises_is_its_known_bias, coherence_of_a_mixture_is_its_share, coherence_needs_two_segments, transfer_is_not_moved_by_noise |
| `TurnedTheOtherWay` | spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one, transfer_foretells_what_it_has_not_seen |
| `NoiseOfTheOutputInTheGain` | spectra_are_those_of_the_plain_form, coherence_of_one_signal_is_one, transfer_is_not_moved_by_noise |
| `GainOfTheSizesOnly` | spectra_are_those_of_the_plain_form, cross_turns_with_the_second_signal, coherence_of_one_signal_is_one, transfer_is_not_moved_by_noise, transfer_foretells_what_it_has_not_seen |
| `LagTheOtherWay` | align_finds_a_planted_delay, align_tells_an_inverted_channel, align_stays_on_the_delay_of_a_turned_copy, align_follows_a_slow_clock, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_keeps_to_its_reach, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `PeakOfTheWaveItself` | align_stays_on_the_delay_of_a_turned_copy, align_is_the_plain_form |
| `PeakOfThePositiveSide` | align_tells_an_inverted_channel, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own, align_is_the_plain_form |
| `RoughLagIsTheAnswer` | align_finds_a_planted_delay, align_stays_on_the_delay_of_a_turned_copy, align_reads_the_middle_of_a_long_signal, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `ThinnedWithoutALowPass` | align_is_not_led_by_what_folds_back |
| `StepForgotten` | align_finds_a_planted_delay, align_stays_on_the_delay_of_a_turned_copy, align_follows_a_slow_clock, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `RoughSearchForwardOnly` | align_finds_a_planted_delay, align_reads_each_block_on_its_own, align_keeps_to_its_reach, align_is_the_plain_form |
| `RoughSearchOfThePositiveSide` | align_tells_an_inverted_channel |
| `ReachForgotten` | align_keeps_to_its_reach |
| `SpanFromTheStart` | align_reads_the_middle_of_a_long_signal |
| `PolarityNeverTold` | align_tells_an_inverted_channel, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own |
| `PolarityOfTheFileInEveryBlock` | align_reads_each_block_on_its_own |
| `PhaseTheOtherWay` | align_stays_on_the_delay_of_a_turned_copy, align_is_the_plain_form |
| `OneLagForAllBlocks` | align_follows_a_slow_clock, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal |
| `BlocksPlacedInTheSecond` | align_finds_a_planted_delay, align_is_the_plain_form |
| `LastBlockLeftOut` | align_finds_a_planted_delay, align_follows_a_slow_clock, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_is_the_plain_form |
| `CoherenceAtTheLagOfTheFile` | align_reads_each_block_on_its_own |
| `CoherenceOfTheFirstBlock` | align_reads_each_block_on_its_own, align_is_the_plain_form |
| `CoherenceOfAllFrequencies` | align_follows_a_slow_clock, align_is_the_plain_form |
| `SilenceReadAnyway` | align_reads_each_block_on_its_own |
| `CommonSpanOfTheShorter` | align_finds_a_planted_delay, align_is_the_plain_form |

Without optimisation the run stops at the first check that catches a fault.

Besides, single lines of a copy of the sources were changed, 55 in all, and the
tests run on each. Eighteen got through at first. Three of them do not matter:
the words of a message, the length up to which a transform is summed directly,
and which of two roots of a quadratic is worked out first. The golden files see
the last two. For the other fifteen checks were added, and each was then caught:

- the highest order and the largest gain that are taken;
- a step of `from_gains` on a frequency that is read;
- silence in the first signal and not in the second;
- an excerpt from further into a signal than the excerpt is long;
- turns just past a quarter;
- the span of the fine search, a large negative sample, the rounding of a time;
- three changes to the thinning of the signals;
- the coherence of the whole, which stands in where no block has one;
- an input of nothing, and a section that never settles.

## Expectations that were wrong

Five checks failed at first because of what they expected, not because of the
crate. The plain second form in the tests, or the formula, gave the same
figures. They were put right as follows.

1. **A Butterworth corner far under the rate.** The check asked for 1e-9 of the
   pass band everywhere. Five numbers in `f64` cannot hold a corner at 1 Hz for
   48 kHz that well. The bound is now 1e-9 plus
   `2e-16 * order / tan(pi hz / rate)^2`, which the documentation of
   `butterworth` had stated before the check ran. Above some 100 Hz it is still
   1e-9.
2. **A slow clock of one part in 10,000.** Over the span of the fine search the
   copy moved by more than one period at 4 kHz. Then the peak goes flat and the
   lag of the whole is not that of the middle. The check now uses one part in
   25,000 at 24 kHz, and the documentation of `align` states the limit: 12 frames
   over the span at 48 kHz. The lags of the blocks hold beyond it.
3. **Noise between spectral lines.** The slow signals are sums of sines with
   gaps between them, so a little noise was all that the coherence saw there.
   The noise was taken out of that test; noise is in others.
4. **A noise that is cut off** holds every frequency at its ends, also those it
   was to stay out of. It now swells and fades.
5. **The ripple of the thinning filter** counts twice in its band, since the
   taps are scaled to 1 at 0 Hz. The bound there is 2.4e-5, not 1.2e-5.

## Where this differs from the design

- `butterworth`, `bell`, `shelf`, `from_gains` and the transforms return a
  `Result`. A corner over half the rate or a wrong length has no answer, and
  the crate does not panic.
- `coherence` is `None` from fewer than two segments, not only from none. From
  one segment it is 1 for any two signals.
- `Alignment` has two more fields: `phase_turns`, the angle that `inverted` is
  read from, and `frames`, the length of what is shared. `LagCurve` and `Peak`
  are public, so that a caller can read one channel or one place by itself.
- `AlignConfig` holds times in whole milliseconds, so that no rounding of a
  time depends on a float.
- The rough search thins the signals with its own low-pass and `upfirdn`. The
  rate converter of the older program was to be left behind.
- More was added than asked: odd orders and low-pass and high-pass for
  `butterworth`, `Sections::biquads`, `real_inverse`, and a pair of real signals
  in one transform with its powers and its inverse.
- The list of methods in `source_rules` knows ten more names, those of the
  public methods of the new types.

Left behind, as asked: the loudness and its weighting, the range, the fourfold
peak, the rate conversion, every threshold and every figure that judges a pair.
`align` refuses no pair for being unlike. A caller has to read `envelope` and
`coherence`.

## What was read, and what was not

- The formulas of the bell and the shelves are those of the "Audio EQ
  Cookbook", W3C Group Note, 8 June 2021. It was read as text taken from the
  page, not as the page itself.
- The papers of Cooley and Tukey, Bluestein, Welch and Carter were **not
  opened**. The methods are written from their definitions, and the bias of the
  coherence is worked out in the test from the overlap of the window.
- No code and no table was copied from another library.

## What was not done

- No real x86-64 processor: Rosetta stands in for it. No Linux.
- No timing of any kind, and no vector form.
- No comparison with ffmpeg or another outside tool. None was asked for here, so
  nothing in this document says that a part is better than theirs.
- No recorded music. The alignment has been tried on made-up signals only.
- `align` takes one channel. It does not choose between the channels of a stereo
  pair and their sum; the older program did, by rules that hold thresholds.
- Lags are whole frames. There is no fraction of a frame.
- A second reader who did not write the code has not attacked it yet.
