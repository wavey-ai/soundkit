# soundkit-psycho: what a listener can hear, as far as published models say it

30 December 2026. The first form of the crate: hearing scales, the threshold in
quiet, equal loudness, the ear's filters, masking, what reaches the ears from
small speakers, and key profiles.

**No part of it was held against people.** Every check below asks whether the
code is the published model. Whether a model fits a piece of music is another
question, and the last section says where it does not.

A second reader then attacked the crate. What he found and what was done about
it has [a section of its own](#what-a-second-reader-found). The figures here are
from after that. Two parts are from before it and say so: the 319 changed versions
and the comparison with older programs.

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
| `cargo fmt -p soundkit-psycho --check` | passed |
| `cargo clippy -p soundkit-psycho --all-targets --all-features --no-deps -- -D warnings` | passed |
| `cargo doc -p soundkit-psycho --all-features --no-deps`, warnings as errors | passed |
| `cargo test -p soundkit-psycho` | 27 passed, 0 failed, 1 ignored |
| the same with `--release` | 27 passed, 0 failed, 1 ignored |
| the known answers, the refusals, the second form and the golden files, in release, on x86-64 and wasm32 | passed; the test that reads the source folder is ignored on wasm32 |
| `cargo build -p soundkit-psycho --target wasm32-unknown-unknown --release` | passed |
| `cargo tree -p soundkit-psycho -e normal` | `soundkit-dsp` and nothing else |
| `cargo test -p soundkit-dsp --release` | 35 passed, 0 failed, 2 ignored |

The ignored test prints the golden files. The planted faults ran on arm64 only.

## The same bits on three targets

63 results are digested over their bits, and the digests are met on all three
targets, on arm64 with and without optimisation. The 61 of the first form are as they
were; one came to `masking` and one to `device`.

| File | Digests | SHA-256 of the file |
|---|---:|---|
| `golden/scales.tsv` | 7 | `c790920cc96586e210a8aa8fa84e3f58a79fb6cf0e58f27190364a3ecf6ee33e` |
| `golden/contour.tsv` | 12 | `a60cd1ce51ef3424bc375efe6fe661c7f1607c8ecbfd404649db01a1226935be` |
| `golden/erb.tsv` | 6 | `3ca8e8a32610812b677baa185d40afa1b5570dcc7700aebfe1dda6acfa3bc5f7` |
| `golden/masking.tsv` | 13 | `7221a278ff5e182d3d75d9e92070164ebac2d9ea1ce87267678b18a74ecde549` |
| `golden/device.tsv` | 23 | `5ff23a92873a27b4839e1e6a8d17d9e41650ceaef62e15bcc4b5a1fd1c5df0c3` |
| `golden/tonal.tsv` | 2 | `0875d0c7ae1cd7ffff29f079b986607b9beac3a10aa50ffa0c78a5695dec9f47` |

## Known answers

78 checks have an answer that was worked out from the source, not from the code.
The ones that say most:

| Part | Known answer | Found |
|---|---|---|
| Bark | the 24 edges of the critical bands are 1 to 24 | the furthest is 0.197 Bark off |
| Equal loudness | 40 phon at 1 kHz is 40.01 dB by equation (1) | 40.01 dB |
| Equal loudness | equation (2) of ISO 226 turns equation (1) back, 29 rows, 6 levels | within 0.0122 phon, which is the rounding of its constants |
| Equal loudness | 50 Hz beside 1 kHz | 22 dB more at 80 phon, 38 dB at 40 phon |
| Ear filters | the area of one is one ERB | within 5.3e-5 |
| Spreading | at home, a Bark up, a Bark down | -0.0014, -10, -25 dB |
| Masking | a tone lies `14.5 + z` dB over its mask, and up to 2 dB more | 15.2 dB in band 0, 22.5 dB in band 6 |
| Masking | a flat spectrum lies 5.5 dB over it | 5.5 dB in every band |
| Forward masking | the decay of equation (21) to (24) | -4.1 dB a frame at 152 Hz, -11.1 dB at 7 kHz |
| Noise to mask | a noise at the mask, and twice its size | 0 and +6.02 dB |
| Head | the far ear at 150 degrees | -20 dB far up |
| Two speakers 14 cm apart at 32 cm | the far one comes later | 109.9 microseconds |
| One speaker | the sides cancel | nothing is left of them |
| A move | cuts by 38, 42, 60, 90 and 200 dB | each within 1e-6 dB |
| A move | a low-pass that comes half way, five tones, `1 / (1 + x^8)` | -0.4, -14.4, -39.2, -67.2 and -97.4 dB, each within 0.05 dB |
| Noise to mask | a voice in the rests of a bass | its frames count |
| Key | 24 plain scales with their chord | 24 right |

A second form of every model, written from the same sources with the maths of the
standard library, agrees on noises that no hand can work out: masks within 1.8e-14,
24 ways of listening, 2,388 steps.

126 wrong versions of that second form (33 of the scales, 42 of the masking, 23 of the
listening, 28 of the changes) are planted one at a time. **Every one is caught by a known
answer.** The ten that the design names:

| Fault | Caught by |
|---|---|
| another Bark formula | `bark_meets_the_critical_bands`, `bark_by_hand` |
| the offsets of tone and noise swapped | `a_tone_in_each_band`, `a_flat_spectrum_is_a_noise` |
| no forward masking | `masking_dies_away`, `masking_builds_up` |
| no threshold in quiet | `silence_leaves_the_threshold_in_quiet` |
| the ear's filter not normalised | `filters_take_one_erb_of_a_flat_spectrum` |
| a row of the contour shifted | `contour_comes_back_by_equation_2` |
| the head in radians | `head_shadow_by_hand`, `two_speakers_meet_at_each_ear` |
| the delay turned over | `head_delay_by_hand` |
| a speaker of second order | `speaker_by_hand` |
| the key profiles rotated | `keys_of_plain_scales`, `profiles_name_their_keys` |

A throwaway program outside the repository also changed one operator or one number of the
first form of the source at a time and asked the known answers alone: every second place, and every third in
`device`, without the rows of the contour's table, which have a check of their own. 319 changed
versions compiled. The known answers caught 250 of them at first. The others showed what
was missing: a second copy of the key profiles, the bins at 0 Hz and at half the rate, the edges
of the ranges and of the 1.5 dB and 40 dB limits, the frame number in an error for stereo.
With checks for these, 283 are caught. The 36 that are left were read one by one: start values
that are overwritten, `<` for `<=` where both give the same, texts of messages, and changes
under the resolution, such as 1 Hz between two bins.
One is a gap: nothing tests that a bank of filters may have 2^24 weights and not more.

## Beside older programs

These comparisons ran once, outside the repository, on the first form of the crate. The total
ratio would come out otherwise now for signals with pauses, because the older model leaves
their frames out, as the first form did.

| Against | On | Largest difference |
|---|---|---:|
| an older equal-loudness weighting in Rust | 2,606 frequencies at 75 phon | 4.1e-15 |
| an older masking model in Rust, single precision at its input: scale and threshold in quiet | the same frequencies | 7e-15 |
| the same, thresholds in the bands | five pairs of generated stereo, 186 frames each | 0.012 dB |
| the same, the total ratio | the same pairs | 0.00017 dB |
| the table of the document of a two-speaker model in Python: 8 frequencies, 3 distances | what a side signal loses | a tenth of a dB, the last digit it prints |

The Python was read and never run. The other figures of its document belong to
recordings that no longer exist, so they could not be worked again.

## Where the sources and the design part

- **The paper on masking counts its bands from 1**, and the design, like the older program,
  from 0. For a tone the threshold is therefore 1 dB higher here than in the paper. The form of
  the design is kept, and the documentation says so.
- "-0.0016 dB at distance 0" for the spreading is -0.0014 dB.
- "14.5 + z dB under a tone" leaves out the division that keeps a flat spectrum flat. It
  takes up to another 2 dB.
- "5.5 dB under a noise" holds for a flat spectrum. White noise has a tonality of 0.04, and
  **a band of noise counts as a tone**, since the flatness is that of the whole frame.
- BS.1387-2 gives forward masking to the excitation. The design gives it to the threshold.
- `noise_to_mask` returns the share of disturbed frames too (BS.1387-2, 4.6).
- **`noise_to_mask` takes the difference of the samples for the noise.** BS.1387-2 takes
  that of the sizes in the spectra (3.4, equation (62)). So a turn of the phase, the polarity
  and a delay count here and not there: pink noise turned upside down gives some +14 dB, and
  one sample late some +4 dB. No figure can be held against one of a PEAQ meter.
- BS.1387-2 finds the first and the last sound by a fixed level (5.2.4.4). Here they are the
  first and the last frame within 50 dB of the loudest one, whatever the level.
- The design's list of bands from 500 Hz is the default of `EarConfig`. The range can be set,
  because the default leaves out the bass.
- `level_change` takes a `Keying`: flags, or the envelope of a move with its ramps.
- The floor of 40 dB asks the version without the move only. The design asked both, and then a
  deeper cut cannot be read.
- `BandChange` also says how many frames count on either side (`frames_on`, `frames_off`) and
  whether nothing is left (`gone`), `Change` how many bands are `gone` at each ear, and `Nmr` how
  many frames lie before and after the sound (`frames_left_out`).
- `push`, `RoexBank::new` and `excitation` return a `Result`, and `key` an `Option`.

## Read, and not opened

Read: ISO 226:2003 in the publisher's preview (clause 4 and table 1 whole; annex B is
not in it), Johnston 1988, ITU-R BS.1387-2, Brown and Duda 1998, and Krumhansl and Kessler
1982, whose profiles are printed there as curves; the numbers are those the literature repeats.

**Not opened**: Glasberg and Moore 1990 (ERB, roex), Terhardt 1979 (threshold in quiet),
Zwicker and Terhardt 1980 (Bark), Zwicker 1961 (the band edges), Schroeder, Atal and Hall 1979
(spreading, taken from Johnston), ISO 389-7, and ISO 226:2023, which has replaced the edition
used here. Their formulas are those the literature repeats, and each module says so.

## What a second reader found

He read the sources and the standard and ran programs of his own, without changing a file. The
findings on this crate were worked again here. All are real. Each repair of the code has a check
that failed on the code as it was.

| Finding | What was done |
|---|---|
| **A cut by more than 40 dB is misread**, 60 dB as 7.5 dB: the frames under the floor fell out, and the few next to the change stood for all | the floor asks the version without the move only. Of a band with nothing left there is no depth, and `gone` says so. Where the signal itself is soft for most of the time, the frames at the edges do not stand for it |
| What sounds in a pause of the reference is in no figure, though the standard counts it | every frame from the first to the last sound counts, and `frames_left_out` gives the others |
| Eight wrong versions pass every known answer: two floors, a change from 0.4 on, 48 and 45 dB for 50, two other places of the speakers, the threshold in quiet fed to the forward masking | checks for each. Three more passed that belong to `align` in `soundkit-dsp` |
| The noise is not the one that the standard takes | the documentation and this document say so |
| "A tone counts in one band only" does not hold at an edge, where it lies in two | said so, with a check |
| `key` promises an order for keys that fit alike, and rounding chose | they are alike within 1e-12, and the order holds for the 62 rows that repeat after six half tones |

**One planted fault was taken off the list, because it was right.** `GateOfOneSide` asked the floor of
the version without the move only. What the crate did instead is planted in its place as
`GateOfBothSides`, and six checks catch it. The check on soft frames had let a depth of -7.5 dB
pass for a cut of 60 dB, since it asked for a depth over -40 dB or none. It asks for -60 dB now.

Besides, 19 single places of the new code were changed one at a time in a copy, and the
known answers asked. They let seven pass at first: four widths of the edge of a time, a step from
nothing to nothing, the frames after the last sound, and keys that are nearly alike. Each has a
check now and is caught.

The repairs themselves have not been attacked by a second reader.

## What the models get wrong

The documentation of each module says it in full. The worst:

- **The masking model says "audible" too soon** for any sound whose spectrum is not flat. It
  is not made for a change of level: for 1 dB more, `noise_to_mask` gives -10 dB for pink
  noise and +10 dB for a bass with some hiss.
- **It is deaf over 15.5 kHz.** The last band has a threshold of 137 dB SPL.
- **It takes any change of the samples for noise**, a turn of the phase as well.
- `level_change` reads no cut that goes under some 130 dB beneath the sound next to it, since
  the window lets that one through. A sound that a move adds to silence is in no figure.
- Its spreading does not grow with the level, so a loud bass covers more in truth.
- The speaker is a plain band from 500 Hz to 10 kHz, and the head a ball in a free field. From
  1 to 8 kHz what is left of the sides belongs to one place of the head.
- **There is no model of roughness**, and none of loudness in sones. The design has none.
