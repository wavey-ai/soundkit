# soundkit-meter, step 2: the searched true peak, the live figures and plain levels

30 December 2026. Step 1 read integrated loudness, loudness range and the largest value on
a grid of four points a sample. Step 2 adds

- the **searched true peak**, its time, the content above the flat band, whether the
  signal lies inside the band, and an error only when it does: `src/search.rs`,
  `src/residual.rs`, `src/true_peak.rs`;
- **momentary and short-term loudness**, their series and their maxima:
  `src/sliding.rs`, `src/loudness.rs`;
- a store with bins for signals without an end, `Store::Histogram`: `src/histogram.rs`;
- **plain levels**, `LevelMeter`: `src/level.rs`.

Nothing that step 1 computes has changed. Its six golden files pass untouched, and the 24
rows of the comparison with ffmpeg have the same figures for the grid and for ffmpeg as on
29 December, digit for digit.

## In short

| Measured | Found | Asked |
|---|---|---|
| True peak inside the flat band, 117 signals for `Standard` and 155 for `Wide` | -0.000034 to +0.000026 dB | 0.001 dB |
| 17 of them at 11 rates from 1 Hz to 4.29 GHz | the same bits | the same bits |
| Time of the peak, where there is one crest | within 0.001 of a sample | 0.01 |
| Values of the curve that the search asks for, steady tones | at most 5.19 a sample | 12 |
| EBU Tech 3341, cases 15 to 23, at 8 kHz and six rates, both profiles | all inside | +0.2 and -0.4 dB |
| EBU Tech 3341, cases 9 to 14, all parts, at six rates | all inside, 0 to +0.040 LU | 0.1 LU |
| Live figures against a second meter, 591 moments | within 1e-13 LU | |
| Plain levels of a sine | under 1e-12 dB off | 1e-12 dB |

## The true peak

**What the figure is**: the largest absolute value of the continuous curve through the
samples after the meter's first filter, which is flat to `flat_to_hz`, 0.49 of the rate for
`Wide` and 0.4535 for `Standard`.

**How it is found.** On the 4x grid of step 1 the curve holds nothing above a known
frequency. An inequality of Duffin and Schaeffer (1937) then says how high it can rise
between two neighbouring values. A gap that cannot hold the peak is left; any other is
halved, up to seven times, and each half is asked again. The curve in between comes from
a table of 127 rows of 16 taps, which is never interpolated.

**What is stated.** `in_band` says whether what the first filter does not carry is at most
2.5e-5 of the peak. Only then is there an error, `error_db`, of 0.001 dB. Otherwise it is
`None`: for a signal with content up to half the rate no meter can give a bound.

Errors in dB on signals whose peak is a formula: bursts in four bands, impulses to 0.907,
0.95 and 0.98 of half the rate, noise, and steady tones at 12 fractions of the rate, with
crests at 13 places between two samples:

| Profile | Signals | Error | 4x grid alone | Read above the band |
|---|---:|---|---:|---:|
| `Standard` | 117 | -0.000034 to +0.000026 | -0.4359 | 4.1e-6 of the peak |
| `Wide` | 155 | -0.000030 to +0.000026 | -0.4359 | 8.6e-6 of the peak |

- **Rows of impulses**, where the highest point of the grid is not next to the peak: three
  impulses and 100 that rise by half a percent, within 0.000001 dB.
- **Above the band**, 19 signals for each profile, against a slow reference with other
  formulas (a sum over 1,025 points of the curve on 64 points a sample): within 0.00005 dB
  of what the figure says it is, and 0.0012 of a sample.
- **What is let pass**: 52 signals for each profile with content above the band that is just
  small enough to count as nothing are within 0.00005 dB.
- **Near the ends**, with 8 peaks in front of the first sample and 6 behind the last among
  them: within 3.4e-6 of the size.

The search asks for at most 5.19 values of the curve a sample for steady tones and 0.02 for
one level. Counted once and not held by a test: 5.51 for a sine clipped at two thirds of its
size and 0.01 or less for noise, pink noise and both of them clipped. A second bound, from all
16 points around a gap, is what keeps one level cheap: without it such a signal could ask
for 508 values a sample.

## Momentary and short-term loudness

The last 400 ms and the last 3 s are summed after **every frame**, each window from its own
values: the end of one block and the start of the next. Nothing is taken away from a
running sum, so nothing drifts. The maxima are over all windows; the series has a value for
every 100 ms, `None` where there is none yet, and never the same one twice.

- Four tones at three rates and in three layouts: within 0.000005 LU of the formula of the
  standard, whenever they are asked.
- Mono, stereo, 5.1, a weight of its own, five rates of which two do not divide by ten, against
  a second meter that keeps one running sum of about 32 digits: 591 moments within
  7.8e-14 LU.
- A part 90 dB over full scale and after it one at -60 dB: within 3.4e-12 LU.
- A burst as long as the window reads the same at 8 starts between two steps, to 1.4e-14 LU.
  On the grid of 100 ms alone it falls by up to 0.58 LU for 400 ms.

**EBU Tech 3341**, cases 9 to 14, played in pieces of 10 ms and read after each, all 20
parts of cases 10 and 13, at 44.1, 48, 88.2, 96, 176.4 and 192 kHz: every reading is inside
0.1 LU, from 0 to +0.040. The document gives round numbers; a tone that it calls -23.0
is one of -22.9933 LUFS.

**`Store::Histogram`** has 4,096 bins for each factor of two, at most 0.00106 LU wide, with
the sum and the count in each. Over ten hours of noise that jumps over 70 dB: integrated
loudness 0.00014 LU and the ends of the range 0.00032 LU from the exact ones, 3.2 MB in
all, and not one byte more after the first hour. `Exact` holds 5.8 MB by then. The live
figures are the same bits with both.

## Plain levels

Sample peak, mean square, mean, and the share of the samples at the peak, for each channel
and, with two channels, for the middle and the sides. The sums carry what rounding takes
away. A sine over whole periods is under 1e-12 dB off, also at -180 dB.

## Wrong versions that the tests must catch

Each is a mistake that really gets made, built into a second, plain form of the meter that
passes every check when nothing is wrong. **All are caught, each by a check that knows the
right answer**, except one that changes nothing but last bits and is caught by those.

| Part | Wrong versions | Caught |
|---|---:|---:|
| True peak | 41 | 41 |
| Live figures and bins | 29 | 29 |
| Plain levels | 17 | 17 |
| Sources of the peak meter (fused sums, float `max`, standard logarithm) | 5 | 5 |

**True peak**, 41:

| Wrong version | Caught by |
|---|---|
| `NoRefinement` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 7 more |
| `BoundLooseByTenPercent` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 7 more |
| `OnlyTheHighestGap` | the_plain_form_to_the_bit, in_band_peaks_are_right and 3 more |
| `AtMostEightGapsInABlock` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 8 more |
| `BoundOfTheWrongFrequency` | the_plain_form_to_the_bit, above_the_band_the_figure_is_what_it_says |
| `HalvingStoppedAfterThree` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 4 more |
| `PlaceHalfASampleLate` | silence_and_single_samples, each_figure_is_at_least_the_one_before and 5 more |
| `AlwaysInsideTheBand` | silence_and_single_samples, the_plain_form_to_the_bit and 3 more |
| `ParabolaThroughThreePoints` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 6 more |
| `TapsTurnedRound` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 5 more |
| `GapNextToTheRightOne` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 5 more |
| `OneHalfNeverSearched` | each_figure_is_at_least_the_one_before, peaks_near_the_ends_are_found and 5 more |
| `OneSignOfTheCurveOnly` | peaks_near_the_ends_are_found, gain_polarity_and_time and 4 more |
| `SecondBoundLeftOut` | the_search_stays_small |
| `SearchNotFlushed` | peaks_near_the_ends_are_found, gain_polarity_and_time and 5 more |
| `SearchResultAlone` | each_figure_is_at_least_the_one_before |
| `OneBestForAllChannels` | channels_are_independent |
| `TapsOfTheSearchInSinglePrecision` | the_plain_form_to_the_bit |
| `DelayLeftInThePlace` | silence_and_single_samples, each_figure_is_at_least_the_one_before and 5 more |
| `PlaceOnTheGridOnly` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 3 more |
| `PlaceBeforeTheStartCut` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit |
| `PlaceOfTheLargestSample` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 3 more |
| `SecondStageLeftOut` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 7 more |
| `FirstStageCutTo16` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 6 more |
| `SizeTakenBeforeInterpolation` | peaks_near_the_ends_are_found, the_plain_form_to_the_bit and 9 more |
| `PeakOfTheChannelSum` | channels_are_independent, ebu_cases_15_to_23 |
| `StartTreatedAsPeriodic` | peaks_near_the_ends_are_found, gain_polarity_and_time and 9 more |
| `NothingFlushedAtTheEnd` | peaks_near_the_ends_are_found, gain_polarity_and_time and 6 more |
| `HistoryLostBetweenCalls` | silence_and_single_samples, each_figure_is_at_least_the_one_before and 10 more |
| `OneWayThroughTheFilterOnly` | the_plain_form_to_the_bit, in_band_peaks_are_right and 4 more |
| `ReadNextToTheRightSample` | the_plain_form_to_the_bit, in_band_peaks_are_right and 4 more |
| `PositiveSideOnly` | silence_and_single_samples, gain_polarity_and_time and 2 more |
| `ReadFromFrameZero` | gain_polarity_and_time, the_plain_form_to_the_bit and 1 more |
| `ReadTooSeldom` | the_plain_form_to_the_bit, what_lies_above_the_band_is_measured |
| `FlushedForTheGridOnly` | the_plain_form_to_the_bit, what_lies_above_the_band_is_measured |
| `ShareOfFullScale` | silence_and_single_samples, gain_polarity_and_time and 1 more |
| `FirstChannelDecides` | one_channel_outside_the_band_is_enough |
| `ErrorAlwaysStated` | the_plain_form_to_the_bit, above_the_band_the_figure_is_what_it_says and 2 more |
| `EdgeOfTheOtherProfile` | the_plain_form_to_the_bit, the_same_bits_at_every_rate |
| `EdgeInPartsOfTheRate` | the_plain_form_to_the_bit, the_same_bits_at_every_rate |
| `LevelOfTheGrid` | channels_are_independent, the_plain_form_to_the_bit and 1 more |

**Live figures and bins**, 29:

| Wrong version | Caught by |
|---|---|
| `LargestOnTheGridOnly` | bursts_are_found_wherever_they_start, every_figure_as_the_reference and 3 more |
| `LargestAtTheEndOfACallOnly` | bursts_are_found_wherever_they_start, every_figure_as_the_reference and 2 more |
| `LargestOfWholeSecondsOnly` | a_window_must_be_whole, bursts_are_found_wherever_they_start and 5 more |
| `LargestIsGated` | nothing_is_gated |
| `LargestOfPartWindows` | a_window_must_be_whole, every_figure_as_the_reference and 3 more |
| `LargestForgottenBySnapshot` | every_figure_as_the_reference, no_figure_is_over_its_maximum and 1 more |
| `LargestSwapped` | a_window_must_be_whole, bursts_are_found_wherever_they_start and 5 more |
| `WindowsAStepShort` | a_window_must_be_whole, every_figure_as_the_reference and 5 more |
| `WindowsAStepLong` | a_window_must_be_whole, bursts_are_found_wherever_they_start and 7 more |
| `ShortTermOverOneSecond` | a_window_must_be_whole, every_figure_as_the_reference and 4 more |
| `FadingWindow` | a_steady_tone_reads_its_level, every_figure_as_the_reference and 4 more |
| `StartNotToldApart` | a_window_must_be_whole, every_figure_as_the_reference and 4 more |
| `PartWindowsShown` | a_window_must_be_whole, every_figure_as_the_reference and 6 more |
| `LargestShownAsMomentary` | a_steady_tone_reads_its_level, every_figure_as_the_reference and 2 more |
| `RunningSumInSinglePrecision` | a_steady_tone_reads_its_level, every_figure_as_the_reference and 4 more |
| `RunningSumInDoublePrecision` | a_loud_part_leaves_no_trace |
| `SeriesAStepLate` | every_figure_as_the_reference, the_series_has_every_step_once and 1 more |
| `SeriesGivesTheLastValueAgain` | every_figure_as_the_reference, the_series_has_every_step_once and 2 more |
| `SeriesLeavesOutTheMissing` | a_window_must_be_whole, every_figure_as_the_reference and 3 more |
| `SeriesAlwaysFromZero` | every_figure_as_the_reference, the_series_has_every_step_once and 2 more |
| `SeriesShowsSilenceAsMinus70` | a_window_must_be_whole |
| `EndLeftInTheLowPass` | every_figure_as_the_reference, the_end_comes_out_of_the_low_pass |
| `LastStepNotTold` | every_figure_as_the_reference, the_end_comes_out_of_the_low_pass |
| `BinsOfATenth` | bins_read_as_every_value, bins_far_over_full_scale |
| `BinsByTheirLowerEdge` | bins_read_as_every_value, bins_far_over_full_scale |
| `BinsEndAtPlusFive` | bins_read_as_every_value, bins_far_over_full_scale |
| `BinsEndAtPlusFiveAndCountThere` | bins_read_as_every_value, bins_far_over_full_scale |
| `BinsPercentileOneLow` | bins_read_as_every_value |
| `BinsForgetTheBreak` | bins_keep_the_last_minute |

**Plain levels**, 17:

| Wrong version | Caught by |
|---|---|
| `MidAndSideScaledBy07071` | middle_and_sides |
| `MidAndSideAsPlainSums` | middle_and_sides |
| `SumInSinglePrecision` | a_sine_over_whole_periods, small_values_beside_large_ones |
| `SumInDoublePrecision` | a_sine_over_whole_periods |
| `MostNegativeSampleMissed` | counted_by_hand, the_most_negative_sample_counts |
| `PeakInSinglePrecision` | a_sine_over_whole_periods |
| `MeanTakenAway` | a_sine_over_whole_periods, counted_by_hand |
| `OneTooFew` | a_sine_over_whole_periods, counted_by_hand |
| `MeanOfTheSizes` | a_sine_over_whole_periods, counted_by_hand and 1 more |
| `PeaksCountedOnce` | counted_by_hand |
| `PeaksCountedFromTheStart` | counted_by_hand, the_most_negative_sample_counts |
| `PositivePeaksCountedOnly` | counted_by_hand, the_most_negative_sample_counts |
| `SecondChannelReadsTheFirst` | each_channel_on_its_own |
| `ChannelsShareTheirPeak` | each_channel_on_its_own |
| `MiddleOfTheFirstTwoOfMany` | middle_and_sides |
| `EachCallAnew` | any_split_reads_the_same |
| `NotANumberLetThrough` | bad_calls_are_refused |
Three things came up on the way:

- A wrong bound (0.4535 of the rate for 0.5465) is **not** seen on any signal inside the
  band. Only a burst above the band behind an impulse that is a little lower shows it.
- Running sums in double precision pass every EBU case. Only a very loud part in front of a
  quiet one shows them.
- Two faults were taken out of the list because they do no harm: one searched gaps in vain
  and gave the same bits, and one left out both bounds and only took longer.

## Beside ffmpeg

ffmpeg 9.1 is the rival here and nothing else: it runs in ignored tests, on signals made
in the test whose right answer is a formula. "Best settings" are the ones that a search
found, 256 values a sample from the longest filter (`aresample`, `filter_size=512`,
`kaiser_beta=12`) and `astats`. A row is a win or a loss when the two worst errors are more
than 0.001 dB apart.

### True peak, the 24 rows of step 1

The worst error in each row, in dB. The column of the grid holds the figures of step 1.

| Signals | Rate, Hz | `Wide` | `Standard` | grid of step 1 | ffmpeg, defaults | ffmpeg, best settings | `Wide` against defaults / best |
|---|---|---:|---:|---:|---:|---:|---|
| 3 tones up to 20 kHz | 8,000 | -0.00001 | -0.00001 | -0.04193 | +0.04085 | -0.00000 | win / tie |
| 24 tones up to 20 kHz | 44,100 | +0.00002 | +0.00002 | -0.43587 | -0.40677 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 48,000 | +0.00002 | +0.00002 | -0.43587 | -0.40677 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 88,200 | +0.00003 | +0.00003 | -0.10759 | -0.27483 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 96,000 | +0.00003 | +0.00003 | -0.10759 | -0.44597 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 176,400 | +0.00003 | +0.00003 | -0.02682 | -0.17483 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 192,000 | +0.00003 | +0.00003 | -0.02682 | -0.47483 | +0.00000 | win / tie |
| 24 tones up to 20 kHz | 384,000 | +0.00003 | +0.00003 | -0.00670 | -0.07483 | +0.00000 | win / tie |
| 21 tones up to 0.49 of the rate | 8,000 | +0.00062 | -0.00308 | -0.43587 | -0.06121 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 44,100 | +0.00062 | -0.00308 | -0.43587 | -0.06121 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 48,000 | +0.00062 | -0.00308 | -0.43587 | -0.42785 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 88,200 | +0.00062 | -0.00308 | -0.43587 | -0.07483 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 96,000 | +0.00062 | -0.00308 | -0.43587 | -1.22566 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 176,400 | +0.00062 | -0.00308 | -0.43587 | -0.07483 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 192,000 | +0.00062 | -0.00308 | -0.43587 | -3.05915 | +0.00013 | win / tie |
| 21 tones up to 0.49 of the rate | 384,000 | +0.00062 | -0.00308 | -0.43587 | -120.95584 | +0.00013 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 8,000 | -0.00001 | -0.04428 | -0.11110 | -0.71607 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 44,100 | -0.00001 | -0.04428 | -0.11110 | -0.71607 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 48,000 | -0.00001 | -0.04428 | -0.11110 | -0.81607 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 88,200 | -0.00001 | -0.04428 | -0.11110 | -0.81607 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 96,000 | -0.00001 | -0.04428 | -0.11110 | -0.91607 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 176,400 | -0.00001 | -0.04428 | -0.11110 | -1.42785 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 192,000 | -0.00001 | -0.04428 | -0.11110 | -1.45995 | -0.00001 | win / tie |
| 15 impulses, bursts and noises to 0.49 of the rate | 384,000 | -0.00001 | -0.04428 | -0.11110 | -111.51607 | -0.00001 | win / tie |

| Against | `Wide` | `Standard` | Step 1 |
|---|---|---|---|
| ffmpeg, defaults | **24 wins, 0 ties, 0 losses** | 24 wins, 0 ties, 0 losses | 16 wins, 8 losses |
| ffmpeg, best settings | **0 wins, 24 ties, 0 losses** | 0 wins, 8 ties, 16 losses | 24 losses |

The 16 losses of `Standard` are the rows with content to 0.49 of the rate. It is flat to
0.4535, says `in_band: false` there, and reads up to 0.044 dB low.

### True peak, rows chosen to be hard for this crate

Each was run at 48 and 96 kHz with the same figures at both.

| Signals | In band by `Wide` | `Wide` | `Standard` | ffmpeg, defaults | ffmpeg, best settings | `Wide` against defaults / best |
|---|---|---:|---:|---:|---:|---|
| 18 tones, crest half way between two places of the search or between two of ffmpeg's 256 | 18 of 18 | -0.00003 | -0.00004 | -0.42503 | -0.00010 | win / tie |
| 4 rows of impulses, the highest value of the grid far from the peak | 4 of 4 | -0.00000 | -0.00000 | -0.05995 | -0.00000 | win / tie |
| 9 tones at 0.493, 0.496 and 0.499 of the rate | 0 of 9 | -0.00305 | -0.00305 | +0.04085 | -0.00305 | win / tie |
| 9 bursts from 0.47, 0.49 and 0.495 to 0.4999 | 0 of 9 | -1.16298 | -1.22656 | -1.25995 | -1.14788 | win / **loss** |
| 12 times white noise, a third of it clipped | 0 of 12 | +0.24859 | -0.67656 | -1.36084 | +0.18798 | win / **loss** |
| 4 patterns of full scale, up and down in turn, turned round once | 0 of 4 | -2.64856 | -5.20311 | -6.95582 | -2.25811 | win / **loss** |
| 4 square waves of full scale | 0 of 4 | -1.51364 | -2.46300 | -3.03523 | -1.35086 | win / **loss** |

Against the best settings that is 3 ties and **4 losses**, by 0.015 to 0.39 dB. All four are
signals with content up to half the rate, where both programs are far off because each
filter must end somewhere, and ffmpeg's is the longer one. This crate says `in_band: false`
and states no error on every one of them; ffmpeg says nothing.

### Ends of a file

`dbtp()` is right to 0.0001 dB on every file of 1 to 2,000 frames. The best settings of
ffmpeg give no reading for files of 1, 10 and 30 frames, and read 0.064 dB too high where the
crest stands 3.4 samples behind the start, unless silence is put around the file by hand. Its
defaults read up to 54 dB low where the crest stands 5.4 samples before the end.

### Momentary and short-term loudness

EBU Tech 3341, cases 9, 10, 12 and 13, 42 signals at each rate. `ebur128` gives ten values a
second and no maximum, so the largest value it prints is taken, once from one run and once
from ten runs with 0 to 90 ms of silence in front. In LU against the exact level of the
tones:

| Rate, Hz | Case | soundkit | ffmpeg, one run | ffmpeg, ten runs | soundkit against one run / ten runs |
|---|---|---:|---:|---:|---|
| 44,100 | 9 | -0.00001 | +0.00226 | +0.00226 | win / win |
| 44,100 | 10 | -0.00003 | -0.06970 | +0.00230 | win / win |
| 44,100 | 12 | -0.00006 | +0.00238 | +0.00238 | win / win |
| 44,100 | 13 | -0.00023 | -0.45470 | +0.00230 | win / win |
| 48,000 | 9 | -0.00001 | +0.00026 | +0.00026 | tie / tie |
| 48,000 | 10 | -0.00003 | -0.07270 | +0.00030 | win / tie |
| 48,000 | 12 | -0.00006 | +0.00038 | +0.00038 | tie / tie |
| 48,000 | 13 | -0.00023 | -0.45770 | -0.00070 | win / tie |
| 96,000 | 9 | -0.00004 | -0.01774 | -0.01774 | win / win |
| 96,000 | 10 | -0.00006 | -0.09070 | -0.01770 | win / win |
| 96,000 | 12 | -0.00009 | -0.01762 | -0.01762 | win / win |
| 96,000 | 13 | -0.00027 | -0.47570 | -0.01770 | win / win |
| 192,000 | 9 | -0.00002 | -0.02674 | -0.02674 | win / win |
| 192,000 | 10 | -0.00004 | -0.09970 | -0.02670 | win / win |
| 192,000 | 12 | -0.00008 | -0.02662 | -0.02662 | win / win |
| 192,000 | 13 | -0.00025 | -0.48470 | -0.02770 | win / win |

**14 wins and 2 ties against one run, 12 wins and 4 ties against ten.** At 48 kHz ffmpeg run
ten times is as good; at the other rates its readings are 0.002 to 0.028 LU off. One run
fails 16 of the 20 signals of case 13 at every rate, by up to 0.48 LU, because the burst is as
long as the window and falls between two of its steps.

Against the **round** numbers of the document soundkit has 3 losses in these 16 rows: case 9
at 96 kHz (+0.0137 against -0.0040) and case 12 at 96 and 192 kHz (+0.0395 against +0.0220 and
+0.0130). The round number is up to 0.040 LU away from the level of the tones, and the filters
of ffmpeg read low enough at those rates to come closer to it. All is inside the 0.1 LU that
the document allows.

The nine cases 15 to 23 of true peak (+0.2 and -0.4 dB allowed):

| Rate, Hz | `Wide` | `Standard` | ffmpeg, defaults | ffmpeg, 16 points a sample |
|---|---|---|---|---|
| 44,100 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 9 of 9, -0.20000 | 9 of 9, -0.12545 |
| 48,000 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 9 of 9, -0.20000 | 9 of 9, -0.12545 |
| 88,200 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 9 of 9, -0.30000 | 9 of 9, -0.12545 |
| 96,000 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 7 of 9, -0.60000 | 9 of 9, -0.12545 |
| 176,400 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 7 of 9, -1.20000 | 9 of 9, -0.12545 |
| 192,000 | 9 of 9, -0.12492 | 9 of 9, -0.12494 | 2 of 9, -3.00000 | 9 of 9, -0.12545 |

### Plain levels

A sine of 0, -7.03, -60.4, -100 and -140 dB and one on a constant, mean square and peak,
12 figures. This crate is within 1e-12 dB of the formula. `astats` prints six decimals and is
within 5e-7 dB: 12 ties. `volumedetect` rounds to one decimal and to 16 bits: 11 wins and 1
tie. It reads a sine of -140 dB 49 to 52 dB too high.

## The gate

Run on an Apple M4 with macOS 27.2.1, rustc 1.100.0 (0ef1bc386, 2026-11-09), Node v26.13.1.

| Check | `soundkit-dsp` | `soundkit-meter` |
|---|---|---|
| `cargo fmt --check` | clean | clean |
| `cargo clippy --all-targets --all-features --no-deps -- -D warnings` | clean | clean |
| `cargo test --all-features`, debug | 16 passed, 0 failed, 1 ignored | 68 passed, 0 failed, 44 ignored |
| `cargo test --all-features --release` | 16 passed, 0 failed, 1 ignored | 68 passed, 0 failed, 44 ignored |
| `cargo test --release --features testing --tests`, `x86_64-apple-darwin` | 16 passed, 0 failed, 1 ignored | 61 passed, 0 failed, 9 ignored |
| the same on `wasm32-wasip1`, in Node's own WASI | 15 passed, 0 failed, 2 ignored | 60 passed, 0 failed, 10 ignored |
| `cargo tree -e normal` | nothing | `soundkit-dsp` only |
| `cargo build --target wasm32-unknown-unknown --release` | builds | builds |
| `cargo doc --no-deps` with warnings as errors | clean | clean |

All ten golden files hold the same bytes on arm64, x86-64 and wasm32. **The x86-64 runs went
through Rosetta 2 on the same Mac; no real x86-64 processor was used.** Every wrong version is
also caught on x86-64 and wasm32. Without optimisation the suites take a part of the signals.

**The gate found one mistake, in the tests.** On x86-64 nine digests of the live figures
came out different. The meter was not the cause: the test made a level with the
`powf` of the standard library, which is one bit off between the two machines for one power
in 1,000. That signal and two others now come from `soundkit-dsp`. The digests that arm64
gives since then are, for those nine, the ones that x86-64 had given before.

| Golden file | Digests | SHA-256 of the file |
|---|---:|---|
| `golden/k_weighting.tsv` | 28 | `8ca4f466be6fc5d683f6df977af1fbaa913d5a6dbcdd84b3ca9727194925170d` |
| `golden/loudness.tsv` | 32 | `ae466a23d9e1cbc9fe34d82dfc54f34ad22e112abbb308621a21f1bbc17c36db` |
| `golden/position.tsv` | 1 | `b99e2a8a8c094c269fd618ff8472cee39e878e2296fea42e78f67896fe5060a4` |
| `golden/range.tsv` | 12 | `30ea30b5c8e0c38eb1637232cd481dff2e942ec70e541c314eea28c5d611a6ec` |
| `golden/true_peak.tsv` | 16 | `d10e4f5897c486116ad6fb48ab85a5bcf954676e49fef10a0dcd85faff66c2f6` |
| `golden/true_peak_design.tsv` | 3 | `7e5bd9b6afc71272d961f2e72d24cd57039c580106c7c1ad90e98d7d0dfddc49` |
| `golden/search.tsv` | 14 | `e29b4e3f6449a36ebebc1382dd41c11e274558a7d1646a5d9db676f3cd7d0119` |
| `golden/search_design.tsv` | 5 | `cc96c9a14e7aa713b40af93b782ebd03408ae875eca9f10bb16d11340c461054` |
| `golden/live.tsv` | 20 | `2c4ce0e70cba1192b1ca5b200432be9da899775ae0637e5111cdc420321ce509` |
| `golden/level.tsv` | 4 | `2a0f6458fb2254c3e3bad2f7c9ef0c2ae763549d1df4c28ad0226b5e33b0fc8d` |

The six files of step 1 and the seven of `soundkit-dsp` have the bytes that they had.

Of the 44 ignored tests 35 start ffmpeg. All were run in release and passed, and every one of
the 121 lines of the loudness and range tables of 29 December came out again, digit for digit.
Seven print the golden files. The two long ones of step 1, which find the stored filters again
and try every check on every fault, were not run again: nothing that they look at has changed.

## Where the interface is not what was planned

- `error_db` is an `Option`, `None` outside the band, and not a number that is only right
  sometimes.
- `fraction` can be negative: a curve can be highest before its first sample.
- `finish_with_series` is new. `finish` alone would lose the values that come out of the
  low-pass at the end.
- `Loudness` says which `store` it was read from.
- The store with bins takes 3.4 MiB up to +11 LUFS and not about 1 MB, and less than `Exact`
  only from about six hours on. For that its bins are 0.001 LU wide and not 0.1.
- `LevelMeter::new` returns a `Result`: no channels and more than 65,535 are refused.
- The inequality is of 1937, not 1938.

## What was not done

- No real x86-64 processor and no Linux.
- No timing of any kind.
- The paper of Duffin and Schaeffer was not opened. The inequality was read as others quote it
  (Erdélyi, Ganzburg and Nevai, equation 3.1), and the meter was tested against it.
- Cases 7 and 8 of EBU Tech 3341 and 5 and 6 of Tech 3342 are recorded programmes. They are
  not here and were not run.
- No recorded music at all: every signal is made in the tests.
- How far the search goes has no proven limit for every signal. The most seen is 5.51 values a
  sample.
- In four of the seven hard families the longest filter of ffmpeg comes closer to the curve
  through the samples than `Wide`. A third, longer filter was not built. It would come closer
  as well, but no filter reads such signals right, and this meter says so.
- Nobody else has tried to break these meters yet. In step 1 that found eleven wrong versions
  that the suite let pass.
