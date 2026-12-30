# soundkit-meter: loudness and loudness range

29 December 2026. This document covers `loudness`, `range`, `k_weighting` and
`position`: integrated loudness and loudness range by ITU-R BS.1770-6
(December 2026) and EBU Tech 3341 and Tech 3342 (version 4, November 2023).
True peak is another piece of work with a document of its own.

Brought up to date on 30 December 2026, after somebody else had tried to break the
crate. What that found, and the gate of the whole crate as it is now, is in
`RESULTS_STEP_1_2026-12-30.md`.

## What ran, and where

This table is that of commit `a72fba7`, which held this module and not yet the
true-peak meter. The counts of tests are of that commit.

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
| `cargo test -p soundkit-meter --release --all-features`, arm64 | 21 passed, 0 failed, 3 ignored |
| the same on x86-64 | the same |
| the same on wasm32 | 20 passed, 0 failed, 4 ignored: the fourth reads the source folder, which a program cannot see there |
| `cargo test -p soundkit-meter --all-features`, not optimised, arm64 | 21 passed, 0 failed, 3 ignored |
| `all_stored_filters_are_found_again`, one of the ignored, on the three targets | passed on each |
| `every_check_that_catches_a_fault`, one of the ignored, arm64 | passed; it wrote the table of faults below |
| `cargo build -p soundkit-meter --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-meter -e normal` | `soundkit-meter`, `soundkit-dsp` and nothing else |
| `cargo doc -p soundkit-meter --no-deps` with warnings as errors | passed |

Without optimisation the long tests are cut down: six of 31 sines at each rate
and ten seconds of each, the EBU signals at 48 kHz only, three minutes in place
of ten hours, and each fault only up to the first check that catches it.

The third ignored test prints the golden files.

## The same bits on three targets

73 results, each a list of `f64`, are digested over their bits. Six of them came on
30 December; the lines of the other 67 are the ones of 29 December. Each target
printed the same digests, and they are the committed ones. In a build without
optimisation, on arm64 only, they are the same too.

| File | Digests | SHA-256 of the file |
|---|---:|---|
| `golden/k_weighting.tsv` | 28 | `8ca4f466be6fc5d683f6df977af1fbaa913d5a6dbcdd84b3ca9727194925170d` |
| `golden/loudness.tsv` | 32 | `ae466a23d9e1cbc9fe34d82dfc54f34ad22e112abbb308621a21f1bbc17c36db` |
| `golden/position.tsv` | 1 | `b99e2a8a8c094c269fd618ff8472cee39e878e2296fea42e78f67896fe5060a4` |
| `golden/range.tsv` | 12 | `30ea30b5c8e0c38eb1637232cd481dff2e942ec70e541c314eea28c5d611a6ec` |

`examples/design_k.rs` finds the 13 fitted filters again with the same bits on
all three targets.

## The filters

The largest deviation from the response of the standard's filters at 48 kHz, at
1,000 frequencies from 10 Hz to 20 kHz or 0.454 of the rate, and at 1,000 from
there to 0.499 of the rate. The bound for the first is 0.0001 dB.

| Rate, Hz | Where the numbers come from | In the band, dB | Above it, dB | Largest pole |
|---:|---|---:|---:|---:|
| 8,000 | fitted, 3 sections | +0.0000104 | -0.007999 | 0.970511 |
| 11,025 | fitted, 3 sections | +0.0000058 | -0.002076 | 0.978515 |
| 12,000 | fitted, 3 sections | +0.0000043 | -0.001462 | 0.980243 |
| 16,000 | fitted, 3 sections | +0.0000013 | -0.000432 | 0.985145 |
| 22,050 | fitted, 3 sections | -0.0000002 | -0.000076 | 0.989199 |
| 24,000 | fitted, 3 sections | -0.0000003 | +0.000099 | 0.990072 |
| 32,000 | fitted, 2 sections | -0.0000117 | -0.000045 | 0.992545 |
| 44,100 | fitted, 2 sections | -0.0000028 | +0.000003 | 0.994585 |
| 48,000 | BS.1770-6, Tables 1 and 2 | 0 | 0 | 0.995024 |
| 88,200 | fitted, 2 sections | +0.0000126 | -0.000068 | 0.997289 |
| 96,000 | BS.1770-6, Tables 4 and 5 | -0.0000661 | -0.000135 | 0.997509 |
| 176,400 | fitted, 2 sections | +0.0000139 | -0.000129 | 0.998643 |
| 192,000 | fitted, 2 sections | +0.0000140 | -0.000132 | 0.998754 |
| 352,800 | fitted, 2 sections | +0.0000144 | -0.000145 | 0.999321 |
| 384,000 | fitted, 2 sections | -0.0000145 | -0.000145 | 0.999377 |

At 48 kHz the reference in the crate and the table, computed apart, agree within
1.7e-13 dB. Over 24 kHz there is no table. The reference goes on there with the
analogue form of the shelf, and the two meet with a step of 0.00007 dB.

**The other two designs.** `Bilinear` agrees with the formulas that other meters
use within 1.5e-14 on every coefficient at 19 rates. The largest deviation of
`Scaled` in the band is +0.286 dB at 8 kHz, +0.0309 at 22.05, +0.0103 at 32,
+0.0015 at 44.1, -0.0062 at 96, -0.0077 at 192 and -1.35 dB at 4 kHz. That of
`Bilinear` is +0.501 dB at 8 kHz, +0.0053 at 44.1 and -0.0402 at 192. The meter
states this figure in every result.

## The low-pass over 48 kHz

BS.1770-6 says in Attachment 2 to Annex 1 that sound over 24 kHz should not be
counted. That is new in this edition. The meter follows its method 2: a low-pass
and then the K-weighting filters for the higher rate. `Ultrasound::Counted`
switches the low-pass off, for comparing with meters that follow an older
edition. The result names which of the two was done.

- At 96 kHz the 301 taps are those of Table 6 within 3.9e-16.
- **For the other rates the standard gives no filter.** The crate takes the same
  window over the same time. That is a reading of ours.
- At 88.2, 96, 176.4, 192, 384, 705.6 and 768 kHz and at 3.072 MHz, the highest rate,
  it is within 0.00001 dB up to 20 kHz, -0.007 dB at 23 kHz, -6.02 at 24, -62 at 25,
  and under -111 dB from 26 kHz on.
- A tone of 30 kHz (at 88.2 and 96 kHz) or 40 kHz (at 192 kHz) at full scale,
  23 dB over a tone of 1 kHz, changes the reading by at most 1.3e-11 LU. With
  the low-pass left out it changes it by 26 LU.
- It runs on each channel by itself. 997 Hz at -20 dBFS in one channel and 30 kHz at
  -6 dBFS in the other read -23.010 LUFS at 88.2, 96 and 192 kHz whichever way round
  they are, within 0.0003 LU. In one channel together they are right within 0.0068 LU at
  768 kHz and 0.0060 at 3.072 MHz, where the meter states a deviation of 0.0083 dB.
- The delay is taken out and the end of the signal is flushed: at 88.2, 96 and
  192 kHz a signal that is loud up to its last frame agrees with the second
  meter within 5.5e-14 LU.
- One signal with nothing over 20 kHz, 5 s long, sampled at 11 rates. Against its
  reading at 48 kHz:

| Rate, Hz | Loudness, LU | Range, LU |
|---:|---:|---:|
| 44,100 | under 0.000001 | under 0.000001 |
| 48,048 | +0.000002 | -0.000144 |
| 50,000 | -0.000038 | under 0.000001 |
| 64,000 | -0.000229 | -0.000003 |
| 88,200 | +0.000002 | under 0.000001 |
| 96,000 | -0.000040 | under 0.000001 |
| 176,400 to 384,000 | +0.000002 | -0.000001 |

64 kHz and the two odd rates have no stored filters. There the meter takes
`Scaled` and says so.

## The meter against known answers

- **Sines** of one minute at 31 frequencies from 20 Hz to 20 kHz, or to 0.45 of
  the rate, against `-0.691 + 10 log10(A^2 k_reference_gain(f))`. The bound is
  0.001 LU. Largest error: -0.000122 LU at 8 kHz, -0.000115 at 16, -0.000113 at
  22.05, -0.000101 at 44.1, -0.000104 at 48, -0.000130 at 96 and -0.000114 at
  192. Each is at 30 to 50 Hz and comes from the first blocks, in which the
  high-pass settles. **A sine that starts at its crest carries more of that**: at 20 Hz
  +0.0008 LU in one minute at 48 kHz, +0.0012 in 40 s, and +0.0024 in 20 s at 192 kHz.
  The high-pass really swings there: at 48 kHz the second meter reads the same, and the
  100 ms values of ffmpeg hold it at both rates. At 96 and 192 kHz the sine is in one channel and not in two.
- **EBU Tech 3341**, cases 1 to 6, tolerance 0.1 LU. The six rates (44.1, 48,
  88.2, 96, 176.4 and 192 kHz) give the same four decimals:

| Case | Wanted, LUFS | Read |
|---:|---:|---:|
| 1 | -23.0 | -22.9933 |
| 2 | -33.0 | -32.9933 |
| 3 | -23.0 | -23.0139 |
| 4 | -23.0 | -23.0139 |
| 5 | -23.0 | -22.9787 |
| 6 | -23.0 | -23.0163 |

- **EBU Tech 3342**, cases 1 to 4, tolerance 1 LU, at the same six rates:
  10.0000, 5.0000, 20.0000 and 15.0000 LU, as wanted.
- **Two staircases of levels** on which every index and both gates of the range
  count: 27.97640 and 25.85863 LU on exact powers, 27.976401 and 25.858628 LU as
  tones at 8 kHz.
- **Ten hours** of noise at 8 kHz whose level jumps over 70 dB, against the
  second meter: 359,997 blocks, 119,189 over both gates, every figure within
  7.1e-15 LU. The meter took 16,000 bytes in the first minute and 9,600 in each
  of the 599 after it, which is 160 a second.
- **A second meter** lives in the tests. It runs the filters as difference
  equations, keeps one running sum in two `f64`, and follows the text of the
  documents. It shares with the crate the K-weighting coefficients, which have
  checks of their own. On noise and tones that jump in level, at eight rates from
  8 to 44.1 kHz, every figure agrees within 8.9e-15 LU and every count exactly.
- One channel reads 3.010300 LU under the same signal in two. 997 Hz at full
  scale in one channel reads -3.01024 LUFS.
- Any split into calls, separate channels, and `snapshot` on the way give the
  same bits.
- **Up to 300 channels** are fed. A tone in one place alone has the bits of mono, in
  every place up to 16 and in the last of 64 and of 300. Three, six and nine channels
  that differ in content and level read the same bits interleaved, as separate channels,
  as `f32` and in pieces.
- NaN, both infinities and sizes over 2^32 are refused in each of six channels, the LFE
  included, with the right frame and channel, and so is a separate channel of another
  length at each place. Nothing of a refused call is taken.
- **A weight may be 0 to 2^32** (`LARGEST_WEIGHT`). Before there was no upper end, and
  a weight of 1e305 gave a loudness of `None` with a gate at infinity. With the largest
  weight on the largest samples, as a tone and as signs in turn, every figure is finite.

## Planted faults

44 wrong versions of the meter, 16 of them in two places, so 60 in all. Every one
is caught by a check that knows the right answer. Golden files are not counted
and are not in this table. The crate as it is and the second meter without a
fault pass every one of these checks, so a check that catches something has
found the fault.

The list for this step held 18 faults. One of them, the gate of the range at 15 or
25 LU, is two here. Four came with the new edition (`LowPass...`), 11 are
additions. The last 10 were planted on 30 December, because the suite of the day
before let such mistakes through. A 19th on the list, the largest momentary loudness read on the 100 ms
grid, belongs to a figure that this step does not have.

| Fault | Place | Caught by |
|---|---|---|
| `HighPassLeftOut` | k_weighting | fitted_filters_have_the_response_at_48_khz, fitted_filters_above_their_band, bilinear_filters_are_the_published_formulas, scaled_filters_have_the_gain_of_the_table, the_result_names_its_filters |
| `HighPassLeftOut` | the meter | range_through_the_meter, every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, sines_read_their_level, channels_add_as_powers, surround_channels_have_their_weights, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, short_signals, ultrasound_is_left_out, higher_rates_read_as_48_khz, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `BilinearWhereFittedIsClaimed` | k_weighting | fitted_filters_have_the_response_at_48_khz, fitted_filters_above_their_band, the_result_names_its_filters |
| `BilinearWhereFittedIsClaimed` | the meter | range_through_the_meter, every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, sines_read_their_level, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, ultrasound_is_left_out, higher_rates_read_as_48_khz, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass |
| `ThirdSectionLeftOutAt8KHz` | k_weighting | fitted_filters_have_the_response_at_48_khz, fitted_filters_above_their_band |
| `ThirdSectionLeftOutAt8KHz` | the meter | range_through_the_meter, every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, sines_read_their_level, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference |
| `StandInNotNamed` | the meter | the_result_names_its_filters |
| `MemoryLostBetweenCalls` | the meter | every_way_in_gives_the_same_bits, any_split_gives_the_same_bits, what_cannot_be_measured_is_refused |
| `LowPassLeftOutAt96KHz` | low_pass_24_khz | the_low_pass_is_table_6 |
| `LowPassLeftOutAt96KHz` | the meter | every_way_in_gives_the_same_bits, ultrasound_is_left_out, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `LowPassDelayNotCompensated` | the meter | every_way_in_gives_the_same_bits, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `LowPassTailNotFlushed` | the meter | higher_rates_read_as_48_khz, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `LowPassOf96KHzAt192KHz` | low_pass_24_khz | the_low_pass_is_table_6 |
| `LowPassOf96KHzAt192KHz` | the meter | ultrasound_is_left_out, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `LowPassLeftOutOver384KHz` | low_pass_24_khz | the_low_pass_is_table_6 |
| `LowPassLeftOutOver384KHz` | the meter | ultrasound_is_left_out_over_384_khz |
| `LowPassCutTo2048Taps` | low_pass_24_khz | the_low_pass_is_table_6 |
| `LowPassCutTo2048Taps` | the meter | ultrasound_is_left_out_over_384_khz |
| `LowPassOnTheFirstChannelOnly` | the meter | every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass |
| `SecondChannelReadsTheFirstOver48KHz` | the meter | every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass |
| `SurroundWeightOne` | the meter | every_way_in_gives_the_same_bits, surround_channels_have_their_weights |
| `LfeCounted` | the meter | every_way_in_gives_the_same_bits, surround_channels_have_their_weights |
| `BackPairOf71AsSurrounds` | positions_from_mask | positions_and_weights, surround_channels_have_their_weights |
| `MonoCountedTwice` | the meter | every_channel_counts, channels_add_as_powers, blocks_keep_their_place_at_every_rate, ultrasound_is_left_out, the_low_pass_does_not_move_the_signal, ultrasound_is_left_out_over_384_khz |
| `ChannelsAddedBeforeTheFilter` | the meter | every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, channels_add_as_powers, surround_channels_have_their_weights, levels_in_steps_agree_with_the_reference, every_channel_passes_the_low_pass |
| `ChannelsAfterTheEighthLeftOut` | the meter | every_channel_counts, every_way_in_gives_the_same_bits, every_channel_passes_the_low_pass |
| `SeparateChannelsReadTheSecond` | the meter | every_way_in_gives_the_same_bits, bad_samples_are_found_in_every_channel |
| `SeparateLengthsOfTwoCompared` | the meter | bad_samples_are_found_in_every_channel |
| `SinglePrecisionReadsTheFirst` | the meter | every_way_in_gives_the_same_bits, bad_samples_are_found_in_every_channel |
| `BadSampleSeenInTwoChannelsOnly` | the meter | bad_samples_are_found_in_every_channel |
| `HugeWeightTaken` | the meter | weights_have_a_limit |
| `HopOf200Ms` | the meter | every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, sines_read_their_level, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, short_signals, gain_order_and_time_change_nothing_else, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass |
| `PartialLastBlockCounted` | the meter | every_way_in_gives_the_same_bits, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, short_signals |
| `StepsRoundedDown` | the meter | blocks_keep_their_place_at_every_rate |
| `RunningSumInSinglePrecision` | the meter | every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, gain_order_and_time_change_nothing_else, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `ClampedAtFullScale` | the meter | weights_have_a_limit, over_full_scale_nothing_is_cut, ultrasound_is_left_out |
| `OffsetLeftOut` | the meter | range_through_the_meter, every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, sines_read_their_level, channels_add_as_powers, surround_channels_have_their_weights, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, short_signals, ultrasound_is_left_out, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `PartOfARefusedCallTaken` | the meter | bad_samples_are_found_in_every_channel, what_cannot_be_measured_is_refused |
| `RelativeGateAt8Lu` | the gates alone | gates_leave_out_a_block_that_lies_on_them |
| `RelativeGateAt8Lu` | the meter | every_channel_counts, every_way_in_gives_the_same_bits, weights_have_a_limit, each_gate_decides_where_it_should, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, the_low_pass_does_not_move_the_signal, every_channel_passes_the_low_pass, ultrasound_is_left_out_over_384_khz |
| `AbsoluteGateLeftOut` | the gates alone | gates_leave_out_a_block_that_lies_on_them |
| `AbsoluteGateLeftOut` | the meter | each_gate_decides_where_it_should |
| `BlockOnTheGateKept` | the gates alone | gates_leave_out_a_block_that_lies_on_them |
| `RangeIndexOneLow` | range_of_powers | range_of_lists_worked_by_hand, range_of_exact_staircases, range_is_that_of_the_matlab_code |
| `RangeIndexOneLow` | the meter | range_through_the_meter, weights_have_a_limit, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate |
| `RangeIndexOneHigh` | range_of_powers | range_of_lists_worked_by_hand, range_keeps_a_value_on_its_gate, range_of_exact_staircases, range_is_that_of_the_matlab_code |
| `RangeIndexOneHigh` | the meter | range_through_the_meter, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate |
| `RangeHalvesToEven` | range_of_powers | range_of_lists_worked_by_hand, range_is_that_of_the_matlab_code |
| `RangeHalvesToEven` | the meter | range_through_the_meter, levels_in_steps_agree_with_the_reference |
| `RangeWithoutTheAbsoluteGate` | range_of_powers | range_keeps_a_value_on_its_gate, range_of_exact_staircases, range_is_that_of_the_matlab_code, range_of_no_powers |
| `RangeWithoutTheAbsoluteGate` | the meter | range_through_the_meter, each_gate_decides_where_it_should |
| `RangeGateAt15Lu` | range_of_powers | range_keeps_a_value_on_its_gate, range_of_exact_staircases, range_is_that_of_the_matlab_code |
| `RangeGateAt15Lu` | the meter | range_through_the_meter, levels_in_steps_agree_with_the_reference |
| `RangeGateAt25Lu` | range_of_powers | range_keeps_a_value_on_its_gate, range_of_exact_staircases, range_is_that_of_the_matlab_code |
| `RangeGateAt25Lu` | the meter | range_through_the_meter |
| `RangeInterpolated` | range_of_powers | range_of_lists_worked_by_hand, range_keeps_a_value_on_its_gate, range_of_exact_staircases, range_is_that_of_the_matlab_code |
| `RangeInterpolated` | the meter | range_through_the_meter, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate |
| `RangeValueOnTheGateDropped` | range_of_powers | range_keeps_a_value_on_its_gate |
| `RangeEverySecond` | the meter | range_through_the_meter, weights_have_a_limit, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate |
| `RangeAfterAddedSilence` | the meter | range_through_the_meter, weights_have_a_limit, levels_in_steps_agree_with_the_reference, blocks_keep_their_place_at_every_rate, short_signals |

**Small changes by hand.** 22 numbers, comparisons and lines of the source were
changed one at a time, the suite was run, and the source was put back. 17 were
caught by a check with a known answer. The others:

- Two bits of the stored filter at 8 kHz were seen by the golden files only. Such
  a change is far under 0.0001 dB. The ignored test that finds the filters again
  compares them bit for bit.
- A wrong upper end of the band for the stated deviation was seen by the golden
  files only, and a wrong frame number in the error for a bad sample over 48 kHz
  by nothing. Each has a check now, and both changes were tried again.
- One line had no effect at all. It is gone.

## What rests on a second source

- The formulas and constants of the bilinear design in the tests are those that
  `ffmpeg` and `libebur128` are known for. They come from notes on that code. The
  code itself was not opened for this, and no standard prints them.
- The bits of a channel mask are those of the WAVE format as it is commonly
  described. Its text was not opened. A mask names no angles, so which pair is
  the surround pair is a reading of ours, written at `positions_from_mask`.

## What was not done

- No real x86-64 processor: Rosetta stands in for it. No Linux.
- The comparison with an outside program is not here but in
  `RESULTS_AGAINST_FFMPEG_2026-12-29.md`.
- No timing of any kind.
- Momentary and short-term loudness, their largest values, and so cases 9 to 14
  of Tech 3341, come in the next step. Cases 7 and 8 of Tech 3341 and 5 and 6 of
  Tech 3342 are recorded programmes and were not tried.
- Method 1 of BS.1770-6 for rates over 48 kHz, conversion to 48 kHz, is not
  offered. It needs a rate converter.
- No silence is added before the range is read, which Tech 3342 speaks of in a
  remark on files. A steady tone of 12 s reads 0 LU; with 1.5 s of silence after
  it, it reads 0.6214.
- The larger loudspeaker layouts of Annex 3 have no names here;
  `Position::Weight` takes the weight that the annex gives. Object-based audio
  (Annex 4) is not built.
- Blocks are kept as they are. The form with a histogram and fixed memory is not
  there.
- More than 300 channels were not fed.
