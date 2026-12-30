# soundkit-meter against ffmpeg

29 December 2026. The loudness meter and the true-peak meter of this crate, and
those of an installed ffmpeg, on the same signals. The signals are made in code
and their right answers come from arithmetic; neither program is asked for them.
The test is `tests/against_ffmpeg.rs`.

The other side is **ffmpeg 9.1** as Homebrew builds it for arm64 macOS. It has no
SoX resampler in it.

## What it shows

Each row of the tables below is one comparison: a family of signals at one rate,
and the worst error of each side in it. How many rows there are is a choice of
this test, so read the errors and not only the count.

| | Rows | soundkit wins | Ties | soundkit loses |
|---|---:|---:|---:|---:|
| Loudness and range, against ffmpeg's defaults | 74 | 58 | 9 | 7 |
| Loudness and range, against its best settings | 80 | 61 | 9 | 10 |
| Loudness and range, against its 100 ms values, gated by our test | 80 | 1 | 61 | 18 |
| True peak, against ffmpeg's defaults | 24 | 16 | 0 | 8 |
| True peak, against its best settings | 24 | 0 | 0 | **24** |

The counts of loudness hold four losses at rates that soundkit refuses. The first
line leaves out the six rows with sound over 24 kHz: there the defaults follow an
older edition of the standard, which is no error. One win in each of the three
lines, that for 7.1, rests on a reading of the layout (see there). The tables of
short files, of cases 15 to 23 and of the older editions are not counted.

- **Loudness at the 15 rates with stored filters**: soundkit is within 0.0006 LU
  of the right answer. ffmpeg is up to 0.42 LU off with its defaults and up to
  0.010 LU low at its best settings. That last gap is a tenth of the tolerance in
  EBU Tech 3341.
- **Loudness at other rates: soundkit loses at the six that were tried under
  20 kHz.** It has no stored filters for them and is up to 0.74 LU off at 4 kHz,
  0.24 at 7.35 kHz and 0.14 at 9.6 kHz. ffmpeg with a good conversion to 48 kHz
  stays within 0.010 LU.
- **Loudness range**, tried at five rates: soundkit is within 0.0002 LU. ffmpeg is up to 0.28 LU off
  where levels jump, and gives a steady tone of 3.0 to 3.3 s a range of 20 LU.
- **True peak: soundkit loses to ffmpeg's best settings everywhere.** What this
  crate has now is a reading on four points a sample, and that can be 0.44 dB low.
  ffmpeg can be told to put 256 points into each gap, and is then within
  0.0002 dB. Against ffmpeg's defaults soundkit loses on steady tones at 8, 44.1
  and 48 kHz and at two higher rates, and wins the rest.
- ffmpeg's loudness is held back mostly by what it does with its values and not by
  the values. With its 100 ms values gated by our test it ties with this crate at
  every rate that has stored filters.

## How it was scored

The rule was written before the first run. The worst errors of two sides count
as different when they differ by more than **0.001 dB or LU**; else it is a tie.
That is about as exact as the right answers are: a tone that starts at once makes
the high-pass ring for some milliseconds. No reading where there is a right answer
counts as an endless error.

The rule stayed as it was, but **some signals were changed after first results had
been seen**:

- The crests of the true-peak signals all lay 1/8 of a sample behind a sample. That
  is the worst place for soundkit and a kind one for ffmpeg at 96 and 192 kHz. Now
  they lie at 1/2, 1/4 and 1/8. This makes the errors of ffmpeg larger there.
- Tones of 17,640 and 19,200 Hz came in, because without them the table hid the
  worst case of soundkit. This turned rows into losses.
- The range is measured on levels from -40 to -15 and not from -80 to -10, see the
  last part.
- The files with a crest near an end became longer than ffmpeg's filter, so that
  its best settings give a reading. The tones over 384 kHz became shorter and fewer.

ffmpeg is read in four ways:

- **defaults**: `-af ebur128`, or `-af ebur128=peak=true`, and the summary with its
  one decimal;
- **3 decimals**: the same with `metadata=1` and `ametadata=mode=print`;
- **best settings**: the best that a search found, see the end of each part.
  For loudness
  `aresample=48000:filter_size=256:kaiser_beta=12:cutoff=0.96:phase_shift=12`
  in front of `ebur128=metadata=1`. For true peak `aresample` to 256 times the
  rate with `filter_size=512:kaiser_beta=12`, and the peak level of `astats`;
- **its values, gated here**: the values over 400 ms and 3 s that it prints every
  100 ms at the best settings, with the gates and percentiles done by our test.
  That is no setting of ffmpeg but a program around it. It shows what is left
  without its histogram.

At 48 kHz the best settings are the third column, because there is nothing to
convert. The samples go to ffmpeg through a pipe as `f64`, so none is rounded.
Levels and sizes are drawn at random where nothing else is said, so that the
answers fall anywhere between two decimals. A `+` is a reading that is too high.

`+0.00000` in a table of errors means under 0.000005.

## Loudness

| Rate, Hz | Tones | our filters, their stated deviation | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 8,000 | 6 | Fitted, +0.0000 dB | -0.00029 | +0.42030 | +0.42030 | -0.00987 | +0.00032 | win / win / tie |
| 11,025 | 7 | Fitted, +0.0000 dB | -0.00029 | +0.22483 | +0.23483 | -0.00956 | +0.00041 | win / win / tie |
| 12,000 | 7 | Fitted, +0.0000 dB | -0.00029 | +0.22107 | +0.20107 | -0.00893 | -0.00065 | win / win / tie |
| 16,000 | 7 | Fitted, +0.0000 dB | -0.00029 | +0.09047 | +0.12047 | -0.00953 | -0.00071 | win / win / tie |
| 22,050 | 8 | Fitted, -0.0000 dB | -0.00029 | +0.09135 | +0.06650 | -0.00909 | -0.00055 | win / win / tie |
| 24,000 | 8 | Fitted, -0.0000 dB | -0.00029 | +0.07178 | +0.05637 | -0.00967 | -0.00056 | win / win / tie |
| 32,000 | 9 | Fitted, +0.0000 dB | -0.00028 | +0.04328 | +0.02706 | -0.00938 | -0.00055 | win / win / tie |

| Rate, Hz | Tones | our filters, their stated deviation | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 44,100 | 10 | Fitted, +0.0000 dB | -0.00029 | -0.05187 | -0.00498 | -0.00930 | +0.00047 | win / win / tie |
| 48,000 | 11 | Fitted, +0.0000 dB | -0.00029 | +0.04017 | -0.00983 | -0.00983 | +0.00049 | win / win / tie |
| 88,200 | 11 | Fitted, +0.0000 dB | -0.00028 | -0.07885 | -0.02965 | -0.00978 | -0.00046 | win / win / tie |
| 96,000 | 11 | Fitted, -0.0001 dB | -0.00032 | -0.06483 | -0.03478 | -0.00893 | -0.00062 | win / win / tie |

| Rate, Hz | Tones | our filters, their stated deviation | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 176,400 | 11 | Fitted, +0.0000 dB | -0.00059 | -0.08804 | -0.04115 | -0.00842 | -0.00042 | win / win / tie |
| 192,000 | 11 | Fitted, +0.0000 dB | -0.00059 | -0.08176 | -0.04586 | -0.00993 | -0.00076 | win / win / tie |
| 352,800 | 11 | Fitted, +0.0000 dB | -0.00059 | -0.09196 | -0.04831 | -0.00831 | -0.00048 | win / win / tie |
| 384,000 | 11 | Fitted, +0.0000 dB | -0.00059 | -0.09771 | -0.04773 | -0.00871 | -0.00047 | win / win / tie |

The tones have 20 Hz to 20 kHz, or to 0.45 of the rate, and last 10 s, or 5 s
from 176.4 kHz up; four times as long under 100 Hz.

**Rates without stored filters.** The meter takes `KDesign::Scaled` there and
states its largest deviation in the result, which is the third column:

| Rate, Hz | Tones | our filters, their stated deviation | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 4,000 | 4 | Scaled, -1.3512 dB | -0.73781 | +0.50191 | +0.47191 | -0.00809 | +0.00051 | loss / loss / loss |
| 5,512 | 4 | Scaled, +0.6009 dB | -0.41413 | +0.35341 | +0.32541 | -0.00761 | -0.00042 | loss / loss / loss |
| 6,000 | 4 | Scaled, +0.5088 dB | -0.35500 | +0.32215 | +0.30096 | -0.00904 | -0.00044 | loss / loss / loss |
| 7,350 | 4 | Scaled, +0.3395 dB | -0.23947 | +0.27306 | +0.23478 | -0.00694 | -0.00051 | win / loss / loss |
| 9,600 | 5 | Scaled, +0.1967 dB | -0.13886 | +0.27811 | +0.23811 | -0.00570 | -0.00035 | win / loss / loss |
| 18,900 | 5 | Scaled, +0.0450 dB | -0.03148 | +0.06932 | +0.09336 | -0.00959 | +0.00040 | win / loss / loss |
| 37,800 | 6 | Scaled, +0.0051 dB | -0.00353 | +0.05452 | +0.01206 | -0.00794 | -0.00050 | win / win / loss |
| 44,056 | 6 | Scaled, +0.0015 dB | -0.00108 | -0.05596 | -0.00596 | -0.00985 | -0.00041 | win / win / tie |
| 47,250 | 7 | Scaled, +0.0003 dB | -0.00029 | +0.04080 | -0.00920 | -0.00938 | -0.00057 | win / win / tie |
| 47,952 | 7 | Scaled, +0.0000 dB | -0.00029 | -0.05822 | -0.00848 | -0.00848 | -0.00048 | win / win / tie |
| 48,048 | 7 | Scaled, -0.0000 dB | -0.00029 | +0.04526 | -0.00993 | -0.00993 | +0.00037 | win / win / tie |
| 50,000 | 7 | Scaled, -0.0006 dB | -0.00045 | +0.04624 | -0.01093 | -0.00701 | +0.00039 | win / win / tie |
| 50,400 | 7 | Scaled, -0.0008 dB | -0.00054 | -0.06005 | -0.01149 | -0.00784 | -0.00049 | win / win / tie |
| 64,000 | 7 | Scaled, -0.0036 dB | -0.00253 | -0.06563 | -0.01932 | -0.00932 | -0.00061 | win / win / loss |
| 100,000 | 7 | Scaled, -0.0064 dB | -0.00447 | -0.06702 | -0.03581 | -0.00978 | +0.00038 | win / win / loss |
| 128,000 | 7 | Scaled, -0.0071 dB | -0.00500 | -0.07437 | -0.04075 | -0.00925 | -0.00050 | win / win / loss |

| Rate, Hz | Tones | our filters, their stated deviation | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 705,600 | 3 | Scaled, -0.0082 dB | -0.00584 | -0.03931 | -0.04977 | -0.00977 | -0.00031 | win / win / loss |
| 768,000 | 3 | Scaled, -0.0082 dB | -0.00584 | -0.09497 | -0.05497 | -0.00850 | -0.00036 | win / win / loss |
| 1,536,000 | 3 | Scaled, -0.0082 dB | -0.00586 | -0.08082 | -0.05082 | -0.00788 | +0.00018 | win / win / loss |
| 3,072,000 | 3 | Scaled, -0.0083 dB | -0.00586 | -0.08874 | -0.04874 | -0.00874 | +0.00018 | win / win / loss |

**Rates that only ffmpeg takes.** soundkit refuses a rate under 4 kHz or over
3.072 MHz by name. ffmpeg takes them, and is right when it is told to convert:

| Rate, Hz | Tone, Hz | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here |
|---|---|---|---|---|---|---|
| 2,000 | 400 | refused | +30.03000 | +30.03000 | -0.00100 | +0.00006 |
| 3,000 | 1000 | refused | +30.03000 | +30.03000 | +0.00000 | +0.00024 |
| 3,990 | 1000 | refused | -0.17000 | -0.17000 | -0.00900 | +0.00012 |
| 6,144,000 | 1000 | refused | -0.07000 | -0.04000 | -0.00100 | +0.00000 |

An error of +30.03 is a reading of +10.0 LUFS, the top of its scale: under
3.4 kHz its filter formula no longer holds.

**Printed decimals.** Twelve levels half way between two decimals, and twelve
round ones:

| Levels | Tones | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|
| x.x5 LUFS | 12 | -0.00001 | -0.05000 | -0.01000 | -0.01000 | -0.00000 | win / win / tie |
| x.x0 LUFS | 12 | -0.00001 | +0.00000 | -0.01000 | -0.01000 | +0.00000 | tie / win / tie |

**The signals of EBU Tech 3341**, cases 1 to 6. All readings of both sides are
inside the tolerance of 0.1 LU. The right answer in four digits follows from the
levels of the tones:

| Case | Asked for | Right answer | Inside the tolerance: soundkit / defaults / best settings | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -23.0 | -22.9933 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | -0.00670 | -0.02670 | -0.00670 | +0.00029 | win / win / tie |
| 2 | -33.0 | -32.9933 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | -0.00670 | -0.02670 | -0.00670 | +0.00029 | win / win / tie |
| 3 | -23.0 | -23.0139 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | +0.01387 | -0.02713 | -0.00713 | +0.00029 | win / win / tie |
| 4 | -23.0 | -23.0139 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | +0.01387 | -0.02713 | -0.00713 | +0.00029 | win / win / tie |
| 5 | -23.0 | -22.9787 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | -0.02134 | -0.02634 | -0.00634 | +0.00029 | win / win / tie |
| 6 | -23.0 | -23.0163 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00003 | +0.01627 | -0.02373 | -0.00373 | +0.00027 | win / win / tie |

**Programmes in which the gates decide**: parts of 0.1 to 3 s at random levels.

| Programmes | Rate, Hz | How many | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| Only the gate at -70 leaves something out | 48,000 | 1 | -0.00000 | +0.01869 | -0.00031 | -0.00031 | -0.00000 | win / tie / tie |
| Only the relative gate does | 48,000 | 2 | -0.00001 | -0.03437 | -0.00937 | -0.00937 | -0.00001 | win / win / tie |
| 1 minute, levels from -80 to -10 | 48,000 | 6 | -0.00005 | -0.05173 | -0.00714 | -0.00714 | -0.00015 | win / win / tie |
| 1 minute, levels from -80 to -10 | 96,000 | 6 | -0.00009 | -0.05328 | -0.02464 | -0.00881 | +0.00020 | win / win / tie |
| 5 minutes, levels from -80 to -10 | 11,025 | 6 | -0.00002 | -0.07773 | -0.09633 | -0.00890 | -0.00009 | win / win / tie |

**Channels.** Every channel has a tone of its own, and the LFE a loud one.

| Channels | Right answer, LUFS | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|
| mono | -16.9830 | -0.00000 | -0.01700 | -0.00700 | -0.00700 | -0.00000 | win / win / tie |
| stereo | -12.8497 | -0.00000 | -0.05032 | -0.00032 | -0.00032 | -0.00032 | win / tie / tie |
| 5.0(side) | -15.2114 | -0.00023 | +0.01137 | -0.00863 | -0.00863 | +0.00013 | win / win / tie |
| 5.1 | -11.1230 | -0.00001 | +0.02301 | -0.00699 | -0.00699 | -0.00000 | win / win / tie |
| 5.1(side) | -11.1230 | -0.00001 | +0.02301 | -0.00699 | -0.00699 | -0.00000 | win / win / tie |
| 7.1 | -9.7729 | -0.00001 | +1.17290 | +1.17290 | +1.17290 | +1.17889 | win / win / win |

The 7.1 row rests on a reading of the layout. BS.1770-6, Table 8, gives 1.41 to
loudspeakers at 90 degrees and 1.00 to those at 135. A file names no angles. We
take the side pair to stand at 90 and the back pair at 135. ffmpeg gives 1.41 to
both pairs.

**Very quiet and very loud**, 48 kHz. ffmpeg's histogram ends at +10 LUFS, which a
file of floating-point samples can pass:

| Level, LUFS | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|
| -69.95 | -0.00001 | -0.05000 | +0.00000 | +0.00000 | +0.00000 | win / tie / tie |
| -69.5 | -0.00001 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | tie / tie / tie |
| -60 | -0.00001 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | tie / tie / tie |
| 0 | -0.00001 | +0.00000 | -0.01000 | -0.01000 | +0.00000 | tie / win / tie |
| 9 | -0.00001 | +0.00000 | -0.01000 | -0.01000 | +0.00000 | tie / win / tie |
| 14 | -0.00001 | -4.00000 | -4.00000 | -4.00000 | +0.00000 | win / win / tie |
| 40 | -0.00001 | -30.00000 | -30.00000 | -30.00000 | +0.00000 | win / win / tie |

**Short and silent files.** In each cell loudness and range:

| File, 44.1 kHz, mono | Right | soundkit | ffmpeg, defaults | ffmpeg, best settings |
|---|---|---|---|---|
| no frames | none, none | none, none | -70.0, 0.0 | none, none |
| 1 frame at full scale | none, none | none, none | -70.0, 0.0 | none, none |
| 5 s of silence | none, none | none, none | -70.0, 0.0 | -70.000, 0.000 |
| 5 s of tone at -80 LUFS | none, none | none, none | -70.0, 0.0 | -70.000, 0.000 |
| 399 ms of tone | none, none | none, none | -70.0, 0.0 | -70.000, 0.000 |
| 400 ms of tone | -20.004, none | -20.004, none | -20.0, 0.0 | -20.010, 0.000 |
| 2.9 s of tone | -20.004, none | -20.004, none | -20.0, 0.0 | -20.010, 0.000 |
| 3.0 s of tone | -20.004, 0.000 | -20.004, 0.000 | -20.0, 20.0 | -20.010, 20.000 |
| 3.3 s of tone | -20.004, 0.000 | -20.004, 0.000 | -20.0, 20.0 | -20.010, 20.000 |
| 3.4 s of tone | -20.004, 0.000 | -20.004, 0.000 | -20.0, 0.0 | -20.010, 0.000 |
| 10 s of tone | -20.004, 0.000 | -20.004, 0.000 | -20.0, 0.0 | -20.010, 0.000 |

ffmpeg has no way to say "none". It prints -70.0 for a loudness that does not
exist, and 0.0 for a range that does not exist, which is also the right range of
a steady tone. For 3.0 to 3.3 s of a steady tone it prints a range of 20.

**Sound over 24 kHz.** 1 kHz on the left, and a tone over 24 kHz on the right with
four times the size. BS.1770-6 says that the second one should not be counted.
ffmpeg 9.1 follows the editions before it, so with its defaults it counts it. **That
is a difference between editions and not an error of its meter.** The conversion to
48 kHz in its best settings takes the tone out, which is method 1 of BS.1770-6:

| Rate, Hz | Second tone, Hz | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|
| 88,200 | 30,000 | -0.00000 | +15.51030 | +15.49030 | -0.00970 | +0.00032 | win / win / tie |
| 96,000 | 30,000 | -0.00002 | +15.51030 | +15.48030 | -0.00970 | +0.00033 | win / win / tie |
| 96,000 | 45,000 | -0.00003 | +15.51030 | +15.48030 | -0.00970 | +0.00029 | win / win / tie |
| 176,400 | 50,000 | -0.00001 | +15.51030 | +15.47030 | -0.00970 | +0.00030 | win / win / tie |
| 192,000 | 30,000 | +0.00001 | +15.51030 | +15.47030 | -0.00970 | +0.00035 | win / win / tie |
| 192,000 | 80,000 | -0.00001 | +15.51030 | +15.47030 | -0.00970 | +0.00029 | win / win / tie |

Like for like, with `Ultrasound::Counted` in this crate and no conversion in
ffmpeg. The older editions do not state a gain over 24 kHz, so the right answer
takes the one at 24 kHz:

| Rate, Hz | Second tone, Hz | soundkit, `Counted` | soundkit, `Counted` and `Bilinear` | ffmpeg, 3 decimals | ffmpeg less soundkit with `Bilinear` |
|---|---|---|---|---|---|
| 88,200 | 30,000 | -0.00005 | -0.01961 | -0.02017 | -0.00057 |
| 96,000 | 30,000 | -0.00011 | -0.02152 | -0.03017 | -0.00866 |
| 96,000 | 45,000 | -0.00014 | -0.02150 | -0.03017 | -0.00867 |
| 176,400 | 50,000 | -0.00011 | -0.03134 | -0.04017 | -0.00883 |
| 192,000 | 30,000 | -0.00006 | -0.03233 | -0.04017 | -0.00784 |
| 192,000 | 80,000 | -0.00013 | -0.03230 | -0.04017 | -0.00788 |

With `KDesign::Bilinear` this crate has the filters of ffmpeg. What is left
between the two is then 0.0006 to 0.009 LU, less than one step of ffmpeg's
histogram.

**The search for ffmpeg's best settings.** `aresample=48000` with nothing else is
worse than no conversion: its filter is short and weakens a tone of 3.6 kHz at a
rate of 8 kHz.

| Settings | Integrated loudness | Its values, gated here |
|---|---|---|
| `ebur128 alone` | +0.32377 | +0.32877 |
| `aresample=48000` | -0.37623 | -0.36628 |
| `aresample=48000:filter_size=64:kaiser_beta=9:cutoff=0.96:phase_shift=12` | -0.00623 | +0.00040 |
| `aresample=48000:filter_size=256:kaiser_beta=9:cutoff=0.96:phase_shift=12` | -0.00623 | +0.00040 |
| `aresample=48000:filter_size=256:kaiser_beta=12:cutoff=0.96:phase_shift=12` | -0.00623 | +0.00040 |
| `aresample=48000:filter_size=512:kaiser_beta=12:cutoff=0.98:phase_shift=12` | -0.00623 | +0.00040 |
| `loudnorm=print_format=json` | -0.42623 | not printed |

## Loudness range

**The signals of EBU Tech 3342**, cases 1 to 4. Both sides are exact:

| Case | Asked for | Right answer | Inside the tolerance: soundkit / defaults / best settings | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 10.0 | 10.0000 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | tie / tie / tie |
| 2 | 5.0 | 5.0000 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | tie / tie / tie |
| 3 | 20.0 | 20.0000 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00000 | -0.00000 | -0.00000 | -0.00000 | +0.00000 | tie / tie / tie |
| 4 | 15.0 | 15.0000 | 3 of 3 / 3 of 3 / 3 of 3 | -0.00000 | -0.00000 | -0.00000 | -0.00000 | -0.00000 | tie / tie / tie |

**Two staircases** on which every index of the percentiles and both gates count:

| Signal | Right answer | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|
| 100 levels, 0.02 to 0.8 LU apart | 27.97640 | -0.00000 | +0.02360 | +0.01360 | +0.01360 | -0.00040 | win / win / tie |
| 160 levels after 10 minutes at -75 LUFS | 25.85863 | +0.00000 | +0.04137 | +0.02137 | +0.02137 | +0.00037 | win / win / tie |

**Levels that jump**, in parts of 0.1 to 3 s:

| Programmes | Rate, Hz | How many | soundkit | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | ffmpeg's values, gated here | soundkit against defaults / best settings / values gated here |
|---|---|---|---|---|---|---|---|---|
| 1 minute, levels from -40 to -15 | 48,000 | 6 | +0.00004 | -0.28118 | -0.25118 | -0.25118 | +0.00042 | win / win / tie |
| 1 minute, levels from -40 to -15 | 96,000 | 6 | +0.00019 | +0.20491 | +0.21491 | +0.21491 | -0.00067 | win / win / tie |
| 5 minutes, levels from -40 to -15 | 11,025 | 6 | -0.00007 | -0.12742 | -0.08742 | +0.04094 | -0.00087 | win / win / tie |

## True peak

The reading of this crate is `ChannelPeak::grid4_peak`, the largest value on four
points a sample. It cannot be better than its grid: by BS.1770-6, Attachment 1 to
Annex 2, it can lie 0.44 dB low for a tone at 2/5 of the rate, and it does.

Every signal is made with its crest at 1/2, 1/4 and 1/8 of a sample behind a
sample. Each of these is the worst place for one kind of meter: with 1, 2 or 4
points a sample. So no grid is spared.

**Tones that can be heard**: 1 to 20 kHz, 17,640 and 19,200 Hz among them, which
are 2/5, 1/5 or 1/10 of common rates.

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 8,000 | 3 | -0.04193 | -0.04193 | +0.04085 | +0.00512 | -0.00000 | loss / loss |
| 44,100 | 24 | -0.43587 | -0.43587 | -0.40677 | -0.36517 | +0.00000 | loss / loss |
| 48,000 | 24 | -0.43587 | -0.43587 | -0.40677 | -0.44046 | +0.00000 | loss / loss |
| 88,200 | 24 | -0.10759 | -0.10759 | -0.27483 | -0.29173 | +0.00000 | win / loss |

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 96,000 | 24 | -0.10759 | -0.10759 | -0.44597 | -0.43253 | +0.00000 | win / loss |
| 176,400 | 24 | -0.02682 | -0.02682 | -0.17483 | -0.15364 | +0.00000 | win / loss |
| 192,000 | 24 | -0.02682 | -0.02682 | -0.47483 | -0.43206 | +0.00000 | win / loss |
| 384,000 | 24 | -0.00670 | -0.00670 | -0.07483 | -0.09901 | +0.00000 | win / loss |

**Tones at fractions of the rate**, 1/4 to 49/100:

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 8,000 | 21 | -0.43587 | -0.43587 | -0.06121 | -0.02618 | +0.00013 | loss / loss |
| 44,100 | 21 | -0.43587 | -0.43587 | -0.06121 | -0.02618 | +0.00013 | loss / loss |
| 48,000 | 21 | -0.43587 | -0.43587 | -0.42785 | -0.43946 | +0.00013 | loss / loss |
| 88,200 | 21 | -0.43587 | -0.43587 | -0.07483 | -0.04473 | +0.00013 | loss / loss |

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 96,000 | 21 | -0.43587 | -0.43587 | -1.22566 | -1.24524 | +0.00013 | win / loss |
| 176,400 | 21 | -0.43587 | -0.43587 | -0.07483 | -0.04473 | +0.00013 | loss / loss |
| 192,000 | 21 | -0.43587 | -0.43587 | -3.05915 | -3.00616 | +0.00013 | win / loss |
| 384,000 | 21 | -0.43587 | -0.43587 | -120.95584 | no reading | +0.00013 | win / loss |

**Impulses, bursts and noise** that fill a band up to 0.49 of the rate or less:

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 8,000 | 15 | -0.11110 | -0.11110 | -0.71607 | -0.76811 | -0.00001 | win / loss |
| 44,100 | 15 | -0.11110 | -0.11110 | -0.71607 | -0.76811 | -0.00001 | win / loss |
| 48,000 | 15 | -0.11110 | -0.11110 | -0.81607 | -0.76811 | -0.00001 | win / loss |
| 88,200 | 15 | -0.11110 | -0.11110 | -0.81607 | -0.82822 | -0.00001 | win / loss |

| Rate, Hz | Signals | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 3 decimals | ffmpeg, best settings | soundkit against defaults / best settings |
|---|---|---|---|---|---|---|---|
| 96,000 | 15 | -0.11110 | -0.11110 | -0.91607 | -0.88875 | -0.00001 | win / loss |
| 176,400 | 15 | -0.11110 | -0.11110 | -1.42785 | -1.46866 | -0.00001 | win / loss |
| 192,000 | 15 | -0.11110 | -0.11110 | -1.45995 | -1.42422 | -0.00001 | win / loss |
| 384,000 | 15 | -0.11110 | -0.11110 | -111.51607 | no reading | -0.00001 | win / loss |

- ffmpeg's `ebur128` converts every signal to 192 kHz and takes the largest sample.
  So it has 4 points a sample at 48 kHz, 2 at 96 kHz, 1 at 192 kHz, and at 384 kHz
  it takes away what lies over 96 kHz. At 44.1, 88.2 and 176.4 kHz its points move
  through the gaps, so a steady tone at a fraction of the rate is met well sooner
  or later. That is why it beats this crate there. A tone of 19.2 kHz, a tenth of
  192 kHz, is not met well: that is the 0.37 dB in the row at 44.1 kHz.
- At 48 kHz both sides have the same grid. On tones the summary comes out
  0.008 to 0.029 dB better than soundkit only by the rounding to one decimal: with
  three decimals ffmpeg reads 0.004 to 0.005 dB lower than soundkit.
- Impulses and bursts come out 0.7 to 0.8 dB low in ffmpeg also at 44.1 and 48 kHz.
  soundkit is 0.11 dB low on the same grid at 48 kHz, so the rest is ffmpeg's
  converter, whose 32 taps fall off before 0.49 of the rate.

**EBU Tech 3341**, cases 15 to 23. The document allows +0.2 and -0.4 dB:

| Rate, Hz | soundkit, `Wide` | soundkit, `Standard` | ffmpeg, defaults | ffmpeg, 16 points a sample |
|---|---|---|---|---|
| 44,100 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 9 of 9, -0.20000 | 9 of 9, -0.12545 |
| 48,000 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 9 of 9, -0.20000 | 9 of 9, -0.12545 |
| 88,200 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 9 of 9, -0.30000 | 9 of 9, -0.12545 |
| 96,000 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 7 of 9, -0.60000 | 9 of 9, -0.12545 |
| 176,400 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 7 of 9, -1.20000 | 9 of 9, -0.12545 |
| 192,000 | 9 of 9, -0.15838 | 9 of 9, -0.15839 | 2 of 9, -3.00000 | 9 of 9, -0.12545 |

With its defaults ffmpeg fails two cases at 96 and 176.4 kHz and seven at 192 kHz.
The signals are defined in fractions of the rate, so at 192 kHz their tones lie at
24 to 48 kHz.

**Short files, and crests near the ends.** The right answer is the largest value
of the curve through the samples with silence around them:

| File, 48 kHz, mono | Right | soundkit | ffmpeg, defaults | ffmpeg, best settings | the same with silence put around |
|---|---|---|---|---|---|
| no frames | none | none | 0.0 | none | -inf |
| 100 frames of silence | none | none | -inf | none | -inf |
| 1 frame of 0.9 | -0.9151 | -0.9151 | -inf | none | -0.9152 |
| 10 frames, crest after 4.4 | -0.9291 | -0.9438 | -inf | none | -0.9291 |
| 30 frames, crest after 14.4 | -0.9150 | -0.9290 | -inf | none | -0.9150 |
| 2,000 frames, crest after 3.4 | -0.9099 | -0.9237 | -0.9 | -0.8461 | -0.9099 |
| 2,000 frames, crest 20.4 before the last | -0.9152 | -0.9292 | -0.9 | -0.9152 | -0.9152 |
| 2,000 frames, crest 10.4 before the last | -0.9148 | -0.9288 | -32.6 | -0.9152 | -0.9148 |
| 2,000 frames, crest 5.4 before the last | -0.9157 | -0.9297 | -54.9 | -0.9157 | -0.9157 |

ffmpeg's `ebur128` does not empty its converter at the end, so a peak in the last
16 samples is lost, and a file of 30 samples has no peak at all. For a file with
no samples it prints 0.0 dBFS. Its best settings put a mirror image of the
signal around it, not silence, and give nothing for a file shorter than their
filter. With silence put around by hand they are right.

**The search for ffmpeg's best settings:**

| Settings, before `astats` | Values a sample | Worst error, dB |
|---|---|---|
| `aresample=192000` | 4 | -0.43575 |
| `aresample=192000:filter_size=128:kaiser_beta=9` | 4 | -0.43587 |
| `aresample=192000:filter_size=512:kaiser_beta=12` | 4 | -0.43587 |
| `aresample=192000:filter_size=512:kaiser_beta=16` | 4 | -0.43587 |
| `aresample=768000` | 16 | -0.03713 |
| `aresample=768000:filter_size=128:kaiser_beta=9` | 16 | -0.03713 |
| `aresample=768000:filter_size=512:kaiser_beta=12` | 16 | -0.03713 |
| `aresample=768000:filter_size=512:kaiser_beta=16` | 16 | -0.03713 |
| `aresample=3072000` | 64 | -0.03245 |
| `aresample=3072000:filter_size=128:kaiser_beta=9` | 64 | -0.00239 |
| `aresample=3072000:filter_size=512:kaiser_beta=12` | 64 | -0.00238 |
| `aresample=3072000:filter_size=512:kaiser_beta=16` | 64 | -0.00239 |
| `aresample=12288000` | 256 | -0.03047 |
| `aresample=12288000:filter_size=128:kaiser_beta=9` | 256 | -0.00015 |
| `aresample=12288000:filter_size=512:kaiser_beta=12` | 256 | -0.00015 |
| `aresample=12288000:filter_size=512:kaiser_beta=16` | 256 | -0.00015 |

## Where the gaps come from

Read in FFmpeg's `libavfilter/f_ebur128.c` at the tag `n9.1`, to explain what was
measured. No code and no table was taken from it.

- Loudness and range go through a histogram with steps of 0.01 LU from -70 to
  +10 LUFS (lines 48 to 51). A value falls to the lower edge of its step (line
  598). So a steady reading is 0 to 0.01 LU low.
- The filters are made for each rate by the bilinear transform (lines 392 to 416), so
  their response is not that of 48 kHz: +0.42 LU on these tones at 8 kHz.
- The place of the 10th percentile is `10% of the count + 0.5`, cut to a whole number
  (line 809). With 1 to 4 values that is 0, and then the first step over the gate
  is taken for the lower end of the range, 20 LU under the mean. With more values
  the rule is still another than the one in the code of Tech 3342.
- True peak is taken at a fixed 192 kHz (line 498).

## Two expectations that did not hold

- That no setting of ffmpeg gets within 0.001 dB of a true peak. 256 points a
  sample miss at most `-20 log10(cos(pi 0.49 / 256))` = 0.00016 dB, and 0.00015 was
  measured.
- That `aresample=48000` alone takes away the filter error of its loudness. It
  brings one of its own, -0.38 LU at 0.45 of a rate of 8 kHz.

## What a reader can and cannot say

- "More exact than ffmpeg" holds for **loudness at the 15 stored rates**: 0.0006 LU
  against 0.42 with its defaults and 0.010 at its best settings.
- It holds for **loudness range** at the five rates where that was tried, 8, 11.025,
  44.1, 48 and 96 kHz: 0.0002 LU against 0.28 and 0.25. On the EBU cases it is a tie.
- It does **not** hold for true peak. That needs the search between the points of the
  grid, which this crate does not have yet. When it has it, a tie is the most that
  can be won against ffmpeg's best settings by the rule above.
- It does not hold for loudness at rates without stored filters. More fitted rates,
  or a conversion to 48 kHz, would close that.
- ffmpeg also reads momentary and short-term loudness. This crate does not yet.

## The whole gate, for both crates

Run on the tree that holds the loudness meter and the true-peak meter together:
an Apple M4 with macOS 27.2.1, rustc 1.100.0, Node v26.13.1.

| Check | `soundkit-dsp` | `soundkit-meter` |
|---|---|---|
| `cargo fmt --check` | clean | clean |
| `cargo clippy --all-targets --all-features --no-deps -- -D warnings` | clean | clean |
| `cargo test --all-features`, debug | 16 passed, 1 ignored | 38 passed, 32 ignored |
| `cargo test --all-features --release` | 16 passed, 1 ignored | 38 passed, 32 ignored |
| `cargo tree -e normal` | nothing | `soundkit-dsp` only |
| `cargo build --target wasm32-unknown-unknown --release` | builds | builds |
| golden files on `aarch64-apple-darwin` | the same bytes | the same bytes |
| golden files on `x86_64-apple-darwin` | the same bytes | the same bytes |
| golden files on `wasm32-wasip1`, in Node's own WASI | the same bytes | the same bytes |
| `cargo doc --no-deps` with warnings as errors | clean | clean |

**The x86-64 run went through Rosetta 2 on the same Mac. Rosetta stands in for a
real x86-64 processor here; none was used.** The golden files are those of the two
parts, not written again.

Of the 32 ignored tests of `soundkit-meter`, 27 are the comparison above and were
run, in release:

```
cargo test -p soundkit-meter --release --features outside-rulers \
  --test against_ffmpeg -- --ignored --nocapture --test-threads 1
```

They hold this crate to its own promises and print the tables. They do not fail
where ffmpeg is better. The other five were not run again on this tree: three
print golden files, one finds all stored filters again, and one tries every check
on every planted fault. The planted faults themselves are in the normal run.

The rule for the sources (no maths of the standard library, no fused operation) now
goes over every file of `soundkit-meter/src`. Before, each part looked at its own.

## What was not done

- Only one build of ffmpeg, on one machine. Other versions and other processors
  can read differently.
- The search for the best settings tried what the tables show, and not every
  option.
- The recorded programmes of the EBU, cases 7 and 8 of Tech 3341 and 5 and 6 of
  Tech 3342, were not used. No recording of any kind was. Every signal here is a
  tone, an impulse, a burst or noise.
- Cases 9 to 14 of Tech 3341 ask for momentary and short-term loudness.
- Programmes with drops of 70 LU were tried for the range and left out. Behind such
  a drop the high-pass rings louder than what follows, so the levels no longer say
  what is right. There both meters were off from the arithmetic by the same
  0.02 LU.
- The EBU signals for loudness ran at three rates, 44.1, 48 and 96 kHz, to keep the
  test short. The suite of this crate has them at six.
- No timing of any kind.
- Nobody but the author of the comparison has tried to break it.

## What rests on a second source

- The meaning of the bits of a channel mask, as `RESULTS_LOUDNESS_2026-12-29.md`
  says. The 7.1 row hangs on it.
- That document also lists the constants of the bilinear filters, known then only
  from notes. They have now been read at lines 392 to 410 of the file named above,
  and the six in the tests of this crate are the same.
