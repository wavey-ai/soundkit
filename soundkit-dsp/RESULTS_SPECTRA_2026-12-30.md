# soundkit-dsp: transforms, spectra, correlation, alignment, filter designs

30 December 2026. This document covers what `soundkit-dsp` gained after its
first form: `fft`, `spectral`, `correlate`, `align` and `stats`, the Hann
windows, `iir::{butterworth, bell, shelf, zero_phase}` and `fir::from_gains`.
A second reader then attacked it. What he found and what was done about it has
[a section of its own](#what-a-second-reader-found). The figures here are from
after that. Two parts are from before it and say so: the comparison with the
older code and the 55 changed lines.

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
| `cargo test -p soundkit-dsp` | 33 passed, 0 failed, 4 ignored |
| the same with `--release` | 35 passed, 0 failed, 2 ignored |
| the golden files, the acceptance suite, the refusals, the unit tests and the source rule, in release, on x86-64 and wasm32 | passed; the test that reads the source folder is ignored on wasm32 |
| `cargo build -p soundkit-dsp --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-dsp -e normal` | `soundkit-dsp` and nothing else |
| `cargo test -p soundkit-meter --release` | 73 passed, 0 failed, 10 ignored |

Two ignored tests print the golden files. Two on slow clocks over 40 s at 48 kHz
run only with optimisation. The planted faults ran on arm64 only. The tests of
`soundkit-meter`, of which nothing was changed, ran in release only.

## The same bits on three targets

101 new results are digested over their bits. The digests are met on arm64,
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
| `golden/align.tsv` | 5 | `d9bf2f5898cfd98fad7172fd39b501f14621746413ba10dd875b755130c71b66` |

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
| Butterworth, 1,500 corners down to 0.1 Hz from either end and bands down to 0.01 Hz, orders 1 to 64 | the error at a corner that the documentation states | 0.52 of it, and 0.71 for a band |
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
- An excerpt that is 20 to 110 dB softer than the rest of the long signal, with a
  pause without any sound before it, both ways round: found to the frame. So are
  two signals that share only a soft end of the one, 30 dB down.
- One channel of two turned over: the same lag, and only that channel says so.
  A weaker echo the right way up does not hide it.
- Copies with every frequency turned by -0.46 to 0.35 of a turn: the lag stays,
  and only the turns of 0.05 and -0.46 are called upright and upside down.
- Crossovers of 24 dB an octave with corners from 80 Hz to 9 kHz, upright and
  turned over: no wrong answer. 12 answers are right and 36 stay open. Of a signal
  that is turned over under 1 kHz only, the band under it is called upside down,
  the band over it upright, and the two together get no answer.
- Two signals that share all under 1 kHz and nothing over it: a coherence of over
  0.99 for the band from 100 to 500 Hz, and under 0.05 for that from 2 to 6 kHz.
- A clock slow by one part in 300,000 over 40 s at 48 and 44.1 kHz, with the
  settings of the method: each block of 15 s reads the lag of its middle within
  half a frame (12,346, 12,349 and 12,351 for 12,346.2, 12,348.6 and 12,350.6).
- A clock slow by 17, 40 and 100 parts in a million over 40 s. With the settings
  of the method the blocks of 15 s are off by up to 0.4, 16.8 and 64 frames, and
  every lag that is off by two or more has an envelope under 0.35. With 2 s for the
  span and the blocks each of the 60 blocks is right within one frame.
- Blocks that are turned over, silent, or that jump by ten frames are told one
  by one.

## Against the code it was taken from

The tools existed in an older program. That code and this crate were run on the
same made-up signals by a throwaway program, which is not kept here. 1e-9 was
the limit. It ran on the first form of this crate. Since then the rough search
and the polarity of the alignment have changed, so its last row was not worked
again on what is here now.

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

112 wrong versions, every one caught by a check that knows the right answer;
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
| `NoPreWarp` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_as_exact_as_it_says |
| `OrderTwoForFour` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable |
| `OrderOfTheBandPassCountsItsPoles` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_stable |
| `OneFilterTwiceForTwiceTheOrder` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_as_exact_as_it_says, butterworth_is_stable |
| `CornersOverHalfTheRateForTheRate` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_as_exact_as_it_says |
| `LastSectionForgotten` | butterworth_has_its_edge_and_its_order, butterworth_is_its_formula_everywhere, butterworth_is_as_exact_as_it_says, butterworth_is_stable, zero_phase_goes_on_at_the_ends |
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
| `LagTheOtherWay` | align_finds_a_planted_delay, align_finds_a_quiet_excerpt, align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_follows_a_slow_clock, align_reads_the_coherence_of_its_band, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_keeps_to_its_reach, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `PeakOfTheWaveItself` | align_stays_on_the_delay_of_a_turned_copy, align_is_the_plain_form |
| `PeakOfThePositiveSide` | align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own, align_is_the_plain_form |
| `RoughLagIsTheAnswer` | align_finds_a_planted_delay, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_reads_the_coherence_of_its_band, align_reads_the_middle_of_a_long_signal, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `ThinnedWithoutALowPass` | align_is_not_led_by_what_folds_back |
| `StepForgotten` | align_finds_a_planted_delay, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_follows_a_slow_clock, align_reads_the_coherence_of_its_band, align_is_not_led_by_what_folds_back, align_is_the_plain_form |
| `RoughSearchForwardOnly` | align_finds_a_planted_delay, align_finds_a_quiet_excerpt, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_keeps_to_its_reach, align_is_the_plain_form |
| `RoughSearchOfThePositiveSide` | align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover |
| `ReachForgotten` | align_keeps_to_its_reach |
| `SpanFromTheStart` | align_reads_the_middle_of_a_long_signal |
| `RoughLagOfTheLargestProduct` | align_finds_a_quiet_excerpt |
| `RoughLagOfTheBestFit` | align_finds_a_planted_delay, align_finds_a_quiet_excerpt, align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_follows_a_slow_clock, align_reads_the_coherence_of_its_band, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_is_not_led_by_what_folds_back, align_of_two_strangers_shows_it, align_is_the_plain_form |
| `RoughSearchInTheSilence` | align_finds_a_planted_delay, align_finds_a_quiet_excerpt |
| `RoughSearchDownTo70Decibels` | align_finds_a_quiet_excerpt |
| `RoughSearchAgainstTheWholeOfOne` | align_finds_a_quiet_excerpt |
| `PolarityNeverTold` | align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own, align_is_the_plain_form |
| `PolarityOfTheAngle` | align_tells_an_inverted_channel, align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own, align_is_the_plain_form |
| `PolarityOfMostBins` | align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_reads_each_block_on_its_own, align_is_the_plain_form |
| `PolarityFromTwoThirds` | align_is_not_fooled_by_a_crossover, align_stays_on_the_delay_of_a_turned_copy, align_is_the_plain_form |
| `PolarityFromLongSegments` | align_tells_an_inverted_channel |
| `PolarityOfLongBlocksOnly` | align_tells_an_inverted_channel |
| `PolarityFromTheLowestBin` | align_is_not_fooled_by_a_crossover |
| `PolarityOfTheFileInEveryBlock` | align_tells_an_inverted_channel, align_reads_each_block_on_its_own |
| `PhaseTheOtherWay` | align_stays_on_the_delay_of_a_turned_copy, align_is_the_plain_form |
| `OneLagForAllBlocks` | align_follows_a_slow_clock, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal |
| `BlocksPlacedInTheSecond` | align_finds_a_planted_delay, align_is_the_plain_form |
| `LastBlockLeftOut` | align_finds_a_planted_delay, align_follows_a_slow_clock, align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal, align_is_the_plain_form |
| `CoherenceAtTheLagOfTheFile` | align_reads_each_block_on_its_own, align_reads_the_middle_of_a_long_signal |
| `BlockAtTheEndAtTheLagOfTheFile` | align_reads_the_middle_of_a_long_signal |
| `CoherenceOfTheFirstBlock` | align_reads_each_block_on_its_own, align_is_the_plain_form |
| `CoherenceOfAllFrequencies` | align_reads_the_coherence_of_its_band, align_is_the_plain_form |
| `SilenceReadAnyway` | align_reads_each_block_on_its_own |
| `CommonSpanOfTheShorter` | align_finds_a_planted_delay, align_finds_a_quiet_excerpt, align_is_the_plain_form |

Without optimisation the run stops at the first check that catches a fault.

Besides, single lines of a copy of the first form of the sources were changed, 55
in all, and the tests run on each. Eighteen got through at first. Three of them do
not matter: the words of a message, the length up to which a transform is summed directly,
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
   at 48 kHz within what is read at once. This document said here that the blocks
   hold beyond it. That was wrong: the same limit holds within each block.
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
- `Alignment` has two more fields: `phase_turns`, the angle at the peak, and
  `frames`, the length of what is shared. `LagCurve` and `Peak` are public, so
  that a caller can read one channel or one place by itself.
- `inverted` is an `Option<bool>`, for the whole and for each block, and not read
  from the angle at the peak.
- The rough search holds the sums of the products against the sizes of the
  parts that meet. The older program took the largest sum.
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
- **`align` does not follow a clock by itself.** A caller has to choose short
  blocks, or to see from the low envelopes that they are needed. The rough
  search reads all that is shared: on 40 s of 400 steady waves and a clock off
  by 100 parts in a million it named a lag that was wrong by 20 s, with a
  low envelope.
- The polarity was tried on made-up crossovers of 12, 24, 36 and 48 dB an
  octave, 41 corners and chains of each, on pink and on white noise. No
  recorded chain and no real pair of masters was tried.
- The repairs have not been attacked by a second reader.

## What a second reader found

He read the sources and ran programs of his own against them, without changing
a file. The findings on this crate were worked again here. All are real. Each
repair of the code has a check that failed on the code as it was.

| Finding | What was done |
|---|---|
| **A crossover of 24 dB an octave with its corner near 1 kHz reads as upside down**: the angle of one place stood for the whole channel | `inverted` is read from the band from 250 Hz to 4 kHz: the mean cosine of the angle, from segments of some 20 ms. From 0.9 on it is an answer, else `None`. Of 164 chains with 24 and 48 dB an octave none is wrong; the worst comes to 0.81 on the wrong side. With 12 and 36 dB an octave all above the corner is truly turned over, and the answer says that |
| The blocks do not hold beyond the 12 frames of a slow clock, as was said | the documentation gives the limits, 2 parts in a million for the whole and 17 for a block, and the settings for 125; a test at 48 kHz holds them |
| A soft excerpt is not found: any loud passage gives a larger sum of products | the sums are held against the sizes of the two parts that meet, down to 120 dB under the loudest |
| `block_ms`, `span_ms` and `reach_ms` could be changed without a check that fails | the defaults are held against the numbers in the documentation |
| The stated error of `butterworth` is wrong for narrow bands and near half the rate | two bounds from some 28,000 designs, and a check |
| `LagCurve::new` panics on a reach without a limit and takes a NaN for silence | it returns a `Result` |

One more fault turned up during the repairs. A block whose own lag took it over
the end of the second signal had its coherence read at the lag of the whole. The
part that meets is read now. Only through that fault had the check on the slow
clock caught `CoherenceOfAllFrequencies`, so the band of the coherence has a check
of its own now.

Seven wrong versions were planted for the repairs: the largest sum, the best
fit whatever its length, a search in the silence, the angle for the polarity, the
sign that most bins have, two thirds for the limit, and the block at the end.
Besides, 17 single places of the new code were changed one at a time in a copy, and
the known answers asked. They let six pass at first. One of them changed nothing,
so that branch is gone. The other five are the floor of the rough search, the part
of the first signal that meets, longer segments for the polarity, the whole in
place of blocks that are too short, and the lower edge of the band. Each has a
check now, stands among the planted faults and is caught.
