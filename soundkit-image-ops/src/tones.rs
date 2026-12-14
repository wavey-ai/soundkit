// Copyright © Wavey Inc
// Licensed under the Wavey Artist Source Licence.
// Patent pending. All patent rights are reserved except as expressly granted by the licence.
// Commercial licensing: label@yl.vin

//! Reading a record's own colours back off the record.
//!
//! The groove is cut in a colour, and there are only two honest answers to
//! which one: a colour the record already has a lot of, so the cut sinks
//! into it, or a colour it has a strong stroke of, so the cut reads against
//! it. Both are readings of the pressed record rather than of the picture
//! that was imported — a look that pushes everything cyan changes the
//! record, and a tone read off the untreated import knows nothing about it.
//!
//! This lived twice: once in the browser and once in Swift, and the two had
//! drifted. The browser had learned to judge loudness against the picture
//! in hand while Swift still judged it absolutely, so a muted record offered
//! one set of tones on the phone and another in a tab. Which is the whole
//! argument for it living here instead: the phone and the browser are not
//! entitled to their own opinion about what colour a record is.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// How wide the square the record is read in: the record's own canvas.
///
/// bitneedle presses over a 288 canvas radius, so a record is 576 across and
/// a reading at 576 is a reading of the record rather than of a thumbnail of
/// it. A bucket's share is then literally the share of the pressed disc.
pub const TONE_SIDE: u32 = 576;

/// Which colour stands for a bucket.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TonePick {
    /// The mean of the bucket — drags a strong stroke toward whatever else
    /// landed in the same cell.
    Mean,
    /// The strongest members, which is what the eye calls the colour of a
    /// stroke.
    Top,
}

/// What counts as fully saturated.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToneCap {
    P99,
    Max,
    Fixed,
}

/// Loudness against this picture, or against an absolute idea of saturation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToneShout {
    Relative,
    Absolute,
}

/// How the bucket grid is sized.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToneGrid {
    /// Derive the three step counts from one number: how far apart two
    /// colours can be and still be called the same colour.
    Tolerance,
    /// Use the step counts as written, which is what the study page's
    /// sliders are for.
    Steps,
}

/// The house reading. The study page is these numbers with a slider on each,
/// and what it settles on lands back here.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToneSettings {
    pub grid_mode: ToneGrid,
    /// How far apart two colours can be and still be one bucket, in OKLab.
    ///
    /// Pixels in a bucket are never identical and should not have to be — a
    /// photograph has sensor noise, JPEG ringing and a gradient across every
    /// flat surface in it. What matters is that they are the same colour to
    /// look at, and this is where that line is drawn. About 0.02 is where
    /// two colours stop being tellable apart side by side; 0.06 is "the same
    /// colour" in the way somebody means it pointing at a wall.
    pub tolerance: f64,
    pub light_steps: u32,
    pub chroma_steps: u32,
    pub hue_steps: u32,
    pub cap_mode: ToneCap,
    pub chroma_cap: f64,
    /// Below this chroma a colour has no hue worth splitting on, so every
    /// grey of one lightness is one bucket rather than twelve.
    pub grey_below: f64,
    pub pick: TonePick,
    /// With `Top`, the fraction of the bucket ignored: 0.85 keeps the
    /// strongest sixth.
    pub percentile: f64,
    /// A share below this is not a colour the record has.
    pub blend_floor: f64,
    /// Far lower: a brush stroke is a colour even when it is a hundredth of
    /// the picture, and standing out is not a popularity contest.
    pub standout_floor: f64,
    /// How solid a colour has to be before it counts. Off by default, and
    /// deliberately: small is not the same as scattered.
    pub coherence_floor: f64,
    pub shout_mode: ToneShout,
    pub chroma_weight: f64,
    pub light_weight: f64,
    /// How the sweep is mixed — how many of each list to take before moving
    /// to the next.
    pub ring_loud_per: u32,
    pub ring_quiet_per: u32,
    /// The tone the groove already wears when nobody has touched it, kept
    /// out of the sweep: offering it as a remix is offering to do nothing.
    pub drop_showing_blend: bool,
    /// Said louder than it was read, on the steps that take it.
    ///
    /// A groove is not a fill. It is a spiral of fine lines with the record
    /// showing between them, and at any distance the eye averages the two —
    /// so a groove cut in a colour read off the record comes back toward the
    /// record it was read from. A lifted tone is not a different colour, it
    /// is the same colour said at the volume it needs to survive being
    /// diluted by the vinyl between the lines.
    pub lift: f64,
    pub light_lift: f64,
    /// One step in every this many is lifted.
    pub lift_every: u32,
}

impl Default for ToneSettings {
    fn default() -> Self {
        Self {
            grid_mode: ToneGrid::Tolerance,
            tolerance: 0.06,
            light_steps: 6,
            chroma_steps: 6,
            hue_steps: 12,
            cap_mode: ToneCap::P99,
            chroma_cap: 0.32,
            grey_below: 0.02,
            pick: TonePick::Top,
            percentile: 0.85,
            blend_floor: 0.02,
            standout_floor: 0.0015,
            coherence_floor: 0.0,
            shout_mode: ToneShout::Relative,
            chroma_weight: 2.4,
            light_weight: 0.35,
            ring_loud_per: 2,
            ring_quiet_per: 1,
            drop_showing_blend: true,
            lift: 0.7,
            light_lift: 0.3,
            lift_every: 2,
        }
    }
}

/// The annulus a reading is taken over, as fractions of the half-side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToneRegion {
    pub inner: f64,
    pub outer: f64,
}

impl ToneRegion {
    fn holds(&self, away: f64) -> bool {
        away > self.inner && away < self.outer
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tone {
    pub key: String,
    pub hex: String,
    pub share: f64,
    pub light: f64,
    pub chroma: f64,
    /// How strong this is for *this* picture: 1 is the strongest colour the
    /// region holds.
    pub relative: f64,
    /// How much of it is stroke rather than speckle.
    pub coherence: f64,
    /// How loud this tone is under the reading it was taken with — how
    /// strong first, how light second. Carried rather than recomputed, so
    /// nothing downstream can rank tones by a different rule than the one
    /// that sorted them.
    pub shout: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToneGridSize {
    pub light_steps: u32,
    pub chroma_steps: u32,
    pub hue_steps: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToneStats {
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub pixels: usize,
    pub cap: f64,
    pub grid: ToneGridSize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionReading {
    pub tones: Vec<Tone>,
    pub stats: Option<ToneStats>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToneSplit {
    pub blend: Vec<Tone>,
    pub standout: Vec<Tone>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepStep {
    #[serde(flatten)]
    pub tone: Tone,
    pub lifted: bool,
    /// What the groove is actually cut in. `tone.hex` stays what was read,
    /// so a swatch can show both and neither is mistaken for the other.
    pub cut: String,
}

// ---- colour ------------------------------------------------------------

/// sRGB to linear, one entry per 8-bit step, worked out once.
///
/// Every pixel a reading touches arrives as three bytes, and the transfer
/// function below is evaluated on those same 256 values hundreds of
/// thousands of times per pass. Tabulating it evaluates each once: the
/// table is filled by the same expression, so what comes out is the exact
/// `f64` the expression would have given, and the wheel reads bit for bit
/// what it read before — only sooner. What costs is the `powf`, not the
/// lookup.
fn srgb_linear(byte: u8) -> f64 {
    static TABLE: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.0f64; 256];
        for (step, slot) in table.iter_mut().enumerate() {
            let c = step as f64 / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })[byte as usize]
}

pub fn oklab_of_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let linear = |c: f64| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    oklab_of_rgb_linear(linear(rgb[0]), linear(rgb[1]), linear(rgb[2]))
}

/// The same conversion from three bytes, through the table above.
pub fn oklab_of_bytes(red: u8, green: u8, blue: u8) -> [f64; 3] {
    oklab_of_rgb_linear(srgb_linear(red), srgb_linear(green), srgb_linear(blue))
}

fn oklab_of_rgb_linear(red: f64, green: f64, blue: f64) -> [f64; 3] {
    let l = (0.412_221_470_8 * red + 0.536_332_536_3 * green + 0.051_445_992_9 * blue).cbrt();
    let m = (0.211_903_498_2 * red + 0.680_699_545_1 * green + 0.107_396_956_6 * blue).cbrt();
    let s = (0.088_302_461_9 * red + 0.281_718_837_6 * green + 0.629_978_700_5 * blue).cbrt();
    [
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s,
    ]
}

pub fn rgb_of_oklab(lab: [f64; 3]) -> [f64; 3] {
    let srgb = |c: f64| {
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    let [big_l, a, b] = lab;
    let l = (big_l + 0.396_337_777_4 * a + 0.215_803_757_3 * b).powi(3);
    let m = (big_l - 0.105_561_345_8 * a - 0.063_854_172_8 * b).powi(3);
    let s = (big_l - 0.089_484_177_5 * a - 1.291_485_548_0 * b).powi(3);
    [
        srgb(4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s),
        srgb(-1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s),
        srgb(-0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s),
    ]
    .map(|c| c.clamp(0.0, 1.0))
}

pub fn hex_of_rgb(rgb: [f64; 3]) -> String {
    format!(
        "#{:02X}{:02X}{:02X}",
        (rgb[0] * 255.0).round() as u8,
        (rgb[1] * 255.0).round() as u8,
        (rgb[2] * 255.0).round() as u8
    )
}

pub fn oklab_of_hex(hex: &str) -> [f64; 3] {
    let digits = hex.trim_start_matches('#');
    let value = u32::from_str_radix(digits, 16).unwrap_or(0);
    // By the byte: the table holds exactly what the expression below would
    // have given for these 256 inputs, so a hex reads as the same colour.
    oklab_of_bytes(
        ((value >> 16) & 255) as u8,
        ((value >> 8) & 255) as u8,
        (value & 255) as u8,
    )
}

/// How loud a tone is: how strong first, how light second.
pub fn shout_of(tone: &Tone, settings: &ToneSettings) -> f64 {
    let strength = match settings.shout_mode {
        ToneShout::Relative => tone.relative,
        ToneShout::Absolute => tone.chroma,
    };
    strength * settings.chroma_weight + tone.light * settings.light_weight
}

// ---- the reading -------------------------------------------------------

struct Pixel {
    lab: [f64; 3],
    chroma: f64,
    alpha: f64,
    x: u32,
    y: u32,
}

/// Every pixel of one region, in OKLab, once.
///
/// `region` decides what belongs, by distance from the centre over the
/// half-side — so the ring and the disc are two calls with two annuli rather
/// than two passes over the whole square.
fn pixels_of(pixels: &[u8], side: u32, region: ToneRegion) -> Vec<Pixel> {
    let mut out = Vec::new();
    let middle = f64::from(side - 1) / 2.0;
    for y in 0..side {
        for x in 0..side {
            let away = ((f64::from(x) - middle).hypot(f64::from(y) - middle)) / middle;
            if !region.holds(away) {
                continue;
            }
            let at = ((y * side + x) * 4) as usize;
            if at + 3 >= pixels.len() {
                continue;
            }
            let alpha = f64::from(pixels[at + 3]) / 255.0;
            if alpha <= 0.01 {
                continue;
            }
            let lab = oklab_of_bytes(pixels[at], pixels[at + 1], pixels[at + 2]);
            // Where it was, as well as what it was: a colour's shape on the
            // record is half of whether it is a colour the record has.
            out.push(Pixel {
                chroma: lab[1].hypot(lab[2]),
                lab,
                alpha,
                x,
                y,
            });
        }
    }
    out
}

/// How much of a bucket is stroke and how much is speckle.
///
/// A share says how much of the record a colour covers. It says nothing
/// about where. Three hundred pixels of one hot red is a brush stroke; the
/// same three hundred scattered as specular glints or JPEG ringing is not a
/// colour the record has, it is a colour the file has — and both pass a
/// share floor identically. So each bucket is asked a second question: of
/// your pixels, how many sit next to your own? A solid stroke is nearly all
/// interior, confetti is nearly all edge, and a thin line lands in the
/// middle, which is right, because a thin line is half stroke and half edge.
fn coherence_of(region: &[Pixel], side: u32, owner_of: &[usize]) -> HashMap<usize, (u32, u32)> {
    let mut owner = vec![-1i32; (side * side) as usize];
    for (at, one) in region.iter().enumerate() {
        owner[(one.y * side + one.x) as usize] = owner_of[at] as i32;
    }
    let mut links: HashMap<usize, (u32, u32)> = HashMap::new();
    for (at, one) in region.iter().enumerate() {
        let mine = owner_of[at] as i32;
        let index = (one.y * side + one.x) as usize;
        let mut same = 0;
        if one.x > 0 && owner[index - 1] == mine {
            same += 1;
        }
        if one.x < side - 1 && owner[index + 1] == mine {
            same += 1;
        }
        if one.y > 0 && owner[index - side as usize] == mine {
            same += 1;
        }
        if one.y < side - 1 && owner[index + side as usize] == mine {
            same += 1;
        }
        let held = links.entry(owner_of[at]).or_insert((0, 0));
        held.0 += same;
        held.1 += 1;
    }
    links
}

struct Bin {
    key: String,
    /// The alpha-weighted sum of the bucket's members, which is what the
    /// mean is taken from — a half-transparent pixel is half a vote.
    sum: [f64; 3],
    weight: f64,
    members: Vec<[f64; 4]>,
}

/// One region's colours, bucketed on lightness, chroma and hue.
///
/// Not a cube of a and b: the two things being asked about a tone are how
/// light it is and how strong, and a cube splits one hue across four cells
/// the moment it drifts in saturation.
pub fn read_region(
    pixels: &[u8],
    side: u32,
    region: ToneRegion,
    settings: &ToneSettings,
) -> RegionReading {
    let held = pixels_of(pixels, side, region);
    if held.is_empty() {
        return RegionReading {
            tones: Vec::new(),
            stats: None,
        };
    }

    let mut sorted: Vec<f64> = held.iter().map(|one| one.chroma).collect();
    sorted.sort_by(|one, two| one.partial_cmp(two).unwrap_or(std::cmp::Ordering::Equal));
    let at = |q: f64| sorted[((q * sorted.len() as f64).floor() as usize).min(sorted.len() - 1)];
    let (p50, p90, p99) = (at(0.5), at(0.9), at(0.99));
    let max = sorted[sorted.len() - 1];
    let cap = match settings.cap_mode {
        ToneCap::Fixed => settings.chroma_cap,
        ToneCap::Max => max.max(0.02),
        ToneCap::P99 => p99.max(0.02),
    };

    // The grid, from the tolerance: each axis is stepped so one step is one
    // tolerance wide. Hue is an angle rather than a distance, so its steps
    // are sized by arc length at the middle of the chroma range — at low
    // chroma a hue step covers almost no distance, which is exactly why
    // greys are collapsed to one hue below.
    let grid = match settings.grid_mode {
        ToneGrid::Steps => ToneGridSize {
            light_steps: settings.light_steps,
            chroma_steps: settings.chroma_steps,
            hue_steps: settings.hue_steps,
        },
        ToneGrid::Tolerance => {
            let step = settings.tolerance.max(0.01);
            let arc = 2.0 * std::f64::consts::PI * (cap / 2.0);
            ToneGridSize {
                light_steps: ((1.0 / step).round() as i64).clamp(2, 40) as u32,
                chroma_steps: ((cap / step).round() as i64).clamp(2, 40) as u32,
                hue_steps: ((arc / step).round() as i64).clamp(4, 72) as u32,
            }
        }
    };

    let mut bins: Vec<Bin> = Vec::new();
    let mut numbered: HashMap<String, usize> = HashMap::new();
    let mut owner_of = vec![0usize; held.len()];
    let mut counted = 0.0;
    for (at, one) in held.iter().enumerate() {
        let hue = if one.chroma < settings.grey_below {
            -1
        } else {
            (((one.lab[2].atan2(one.lab[1]) + std::f64::consts::PI) / (std::f64::consts::PI * 2.0)
                * f64::from(grid.hue_steps))
            .floor() as i64)
                .rem_euclid(i64::from(grid.hue_steps))
        };
        let light = ((one.lab[0].clamp(0.0, 1.0) * f64::from(grid.light_steps)).floor() as u32)
            .min(grid.light_steps - 1);
        let strength = (((one.chroma / cap).min(0.999) * f64::from(grid.chroma_steps)).floor()
            as u32)
            .min(grid.chroma_steps - 1);
        let key = format!("{light}:{strength}:{hue}");
        let index = match numbered.get(&key) {
            Some(index) => *index,
            None => {
                let index = bins.len();
                numbered.insert(key.clone(), index);
                bins.push(Bin {
                    key,
                    sum: [0.0; 3],
                    weight: 0.0,
                    members: Vec::new(),
                });
                index
            }
        };
        owner_of[at] = index;
        let bin = &mut bins[index];
        for axis in 0..3 {
            bin.sum[axis] += one.lab[axis] * one.alpha;
        }
        bin.weight += one.alpha;
        bin.members
            .push([one.lab[0], one.lab[1], one.lab[2], one.chroma]);
        counted += one.alpha;
    }
    let stats = ToneStats {
        p50,
        p90,
        p99,
        max,
        pixels: held.len(),
        cap,
        grid,
    };
    if counted <= 0.0 {
        return RegionReading {
            tones: Vec::new(),
            stats: Some(stats),
        };
    }

    let links = coherence_of(&held, side, &owner_of);

    let mut tones: Vec<Tone> = bins
        .iter()
        .enumerate()
        .map(|(index, bin)| {
            // What colour stands for the bucket. The mean drags a strong
            // stroke toward whatever else fell in the same cell; the
            // strongest members are what the eye calls the colour of it.
            let lab = match settings.pick {
                TonePick::Mean => bin.sum.map(|value| value / bin.weight),
                TonePick::Top => {
                    let mut ranked = bin.members.clone();
                    ranked.sort_by(|one, two| {
                        two[3]
                            .partial_cmp(&one[3])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let take = ((ranked.len() as f64 * (1.0 - settings.percentile)).round()
                        as usize)
                        .max(1);
                    let top = &ranked[..take.min(ranked.len())];
                    let mut sum = [0.0; 3];
                    for member in top {
                        for axis in 0..3 {
                            sum[axis] += member[axis];
                        }
                    }
                    sum.map(|value| value / top.len() as f64)
                }
            };
            let chroma = lab[1].hypot(lab[2]);
            let coherence = links
                .get(&index)
                .map(|(same, count)| f64::from(*same) / (f64::from(*count) * 4.0))
                .unwrap_or(0.0);
            let relative = chroma / max.max(1e-6);
            let strength = match settings.shout_mode {
                ToneShout::Relative => relative,
                ToneShout::Absolute => chroma,
            };
            Tone {
                key: bin.key.clone(),
                hex: hex_of_rgb(rgb_of_oklab(lab)),
                share: bin.weight / counted,
                light: lab[0],
                chroma,
                relative,
                coherence,
                shout: strength * settings.chroma_weight + lab[0] * settings.light_weight,
            }
        })
        .collect();
    tones.sort_by(|one, two| {
        two.share
            .partial_cmp(&one.share)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    RegionReading {
        tones,
        stats: Some(stats),
    }
}

/// One region's tones, split the two ways a groove can be chosen.
///
/// Both readings come off both surfaces. They are different questions asked
/// of the same pixels — what is there most of, and what is there loudest —
/// and keeping them separate is the point: a sweep that mixed them into one
/// ranking could only ever offer a compromise between the two.
pub fn split_tones(tones: &[Tone], settings: &ToneSettings) -> ToneSplit {
    let mut blend: Vec<Tone> = tones
        .iter()
        .filter(|tone| tone.share >= settings.blend_floor)
        .cloned()
        .collect();
    blend.sort_by(|one, two| {
        two.share
            .partial_cmp(&one.share)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // Small counts: the share floor is what keeps single pixels out, and it
    // is low on purpose. The solidity floor is off unless somebody asks.
    let mut standout: Vec<Tone> = tones
        .iter()
        .filter(|tone| {
            tone.share >= settings.standout_floor && tone.coherence >= settings.coherence_floor
        })
        .cloned()
        .collect();
    standout.sort_by(|one, two| {
        two.shout
            .partial_cmp(&one.shout)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ToneSplit { blend, standout }
}

/// Where REMIX steps, in order.
///
/// The ring is the vinyl the groove is cut through and the disc is the label
/// at the middle of it. Both offer both kinds; the mix says how many of each
/// are taken before moving on, so the sweep leans the way the record wants
/// without ever being only one thing.
pub fn sweep_of(ring: &ToneSplit, settings: &ToneSettings) -> Vec<SweepStep> {
    let ring_quiet: Vec<Tone> = if settings.drop_showing_blend {
        ring.blend.iter().skip(1).cloned().collect()
    } else {
        ring.blend.clone()
    };
    let mut lists: Vec<(&[Tone], u32, usize)> = vec![
        (&ring.standout, settings.ring_loud_per, 0),
        (&ring_quiet, settings.ring_quiet_per, 0),
    ];

    let mut order: Vec<Tone> = Vec::new();
    let mut moved = true;
    while moved {
        moved = false;
        for list in lists.iter_mut() {
            for _ in 0..list.1 {
                if list.2 >= list.0.len() {
                    break;
                }
                order.push(list.0[list.2].clone());
                list.2 += 1;
                moved = true;
            }
        }
    }

    let mut seen = std::collections::HashSet::new();
    order
        .into_iter()
        .filter(|tone| seen.insert(tone.hex.clone()))
        .enumerate()
        .map(|(at, tone)| {
            let loud = settings.lift_every > 0 && (at as u32) % settings.lift_every == 1;
            let cut = if loud {
                lifted(&tone.hex, settings.lift, settings.light_lift)
            } else {
                tone.hex.clone()
            };
            SweepStep {
                tone,
                lifted: loud,
                cut,
            }
        })
        .collect()
}

/// The largest chroma this hue can hold at this lightness and still be a
/// colour a screen can show.
///
/// OKLab is bigger than sRGB. Ask for a chroma the display cannot make and
/// the conversion clamps each channel on its own — which does not desaturate
/// the colour, it *changes* it: the channel that overflowed stops rising
/// while the others carry on, and a warm amber slides along to a primary
/// red. So the ceiling is found first.
fn ceiling_chroma(light: f64, a: f64, b: f64) -> f64 {
    let chroma = a.hypot(b);
    if chroma < 1e-6 {
        return 0.0;
    }
    let unit = (a / chroma, b / chroma);
    let inside = |c: f64| {
        rgb_of_oklab([light, unit.0 * c, unit.1 * c])
            .iter()
            .all(|channel| *channel > 0.0005 && *channel < 0.9995)
    };
    if inside(0.4) {
        return 0.4;
    }
    let (mut low, mut high) = (0.0, 0.4);
    for _ in 0..20 {
        let middle = (low + high) / 2.0;
        if inside(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low * 0.98
}

/// The tone as it is cut, after the lift.
///
/// A dark, desaturated photograph has no vivid colour in it — reading harder
/// cannot invent one. The lift is the other half of the answer: it pushes
/// the chosen tone along its own hue, so the groove is that photograph's
/// amber said loudly rather than a colour from somewhere else.
pub fn lifted(hex: &str, lift: f64, light_lift: f64) -> String {
    if lift == 0.0 && light_lift == 0.0 {
        return hex.to_owned();
    }
    let [big_l, a, b] = oklab_of_hex(hex);
    let chroma = a.hypot(b);
    if chroma < 1e-6 {
        return hex.to_owned();
    }
    let light = (big_l + light_lift * (0.72 - big_l)).clamp(0.05, 0.97);
    let ceiling = ceiling_chroma(light, a, b);
    if ceiling <= 0.0 {
        return hex.to_owned();
    }
    // Never quieter than it was read: a lift that lowered the chroma because
    // the new lightness has less room would be a lift that dulled the tone.
    let want = chroma + lift * (ceiling - chroma).max(0.0);
    let scale = want.min(ceiling) / chroma;
    hex_of_rgb(rgb_of_oklab([light, a * scale, b * scale]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: u32 = 64;

    /// A record: a grey disc with one saturated stroke across it.
    fn record(stroke: [u8; 3], stroke_rows: std::ops::Range<u32>) -> Vec<u8> {
        let mut pixels = vec![0u8; (SIDE * SIDE * 4) as usize];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let at = ((y * SIDE + x) * 4) as usize;
                let paint = if stroke_rows.contains(&y) {
                    stroke
                } else {
                    [96, 94, 92]
                };
                pixels[at] = paint[0];
                pixels[at + 1] = paint[1];
                pixels[at + 2] = paint[2];
                pixels[at + 3] = 255;
            }
        }
        pixels
    }

    fn whole() -> ToneRegion {
        ToneRegion {
            inner: -1.0,
            outer: 10.0,
        }
    }

    #[test]
    fn oklab_round_trips_through_srgb() {
        for hex in ["#FF2582", "#000000", "#FFFFFF", "#3A7D44", "#C4121F"] {
            let back = hex_of_rgb(rgb_of_oklab(oklab_of_hex(hex)));
            assert_eq!(back, hex, "{hex} did not survive the round trip");
        }
    }

    #[test]
    fn the_linear_table_is_the_expression_it_replaces() {
        // Every byte, bit for bit: the table may only ever hold what the
        // expression gives for that input, or the wheel reads differently.
        for step in 0..=255u8 {
            let c = f64::from(step) / 255.0;
            let direct = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            assert_eq!(srgb_linear(step), direct, "byte {step} differs");
        }
        // And a byte triple converts as the float triple did.
        for (red, green, blue) in [(0, 0, 0), (255, 255, 255), (200, 30, 40), (16, 120, 200)] {
            assert_eq!(
                oklab_of_bytes(red, green, blue),
                oklab_of_rgb([
                    f64::from(red) / 255.0,
                    f64::from(green) / 255.0,
                    f64::from(blue) / 255.0,
                ]),
                "({red}, {green}, {blue}) differs"
            );
        }
    }

    #[test]
    fn a_region_with_no_pixels_reads_as_nothing() {
        let reading = read_region(
            &record([200, 40, 40], 0..0),
            SIDE,
            ToneRegion {
                inner: 5.0,
                outer: 6.0,
            },
            &ToneSettings::default(),
        );
        assert!(reading.tones.is_empty());
        assert!(reading.stats.is_none());
    }

    #[test]
    fn shares_sum_to_one_record() {
        let reading = read_region(
            &record([200, 40, 40], 20..24),
            SIDE,
            whole(),
            &ToneSettings::default(),
        );
        let total: f64 = reading.tones.iter().map(|tone| tone.share).sum();
        assert!((total - 1.0).abs() < 1e-9, "shares summed to {total}");
    }

    /// The drift that put this module here.
    ///
    /// A muted record has no absolutely-saturated colour in it, so judging
    /// loudness absolutely lets lightness win the ranking and the loudest
    /// answer comes back a near-grey. Judged against the strongest colour
    /// this record actually has, the stroke wins — which is the answer the
    /// browser had and the phone did not.
    #[test]
    fn loudness_is_judged_against_this_record_not_an_absolute() {
        // A dark, barely-tinted brown stroke on near-white paper. The
        // stroke is the only colour on the record, but in absolute terms it
        // is hardly a colour at all — so the near-white, being light, can
        // out-vote it on `chroma * 2.4 + light * 0.35`.
        let mut pixels = vec![0u8; (SIDE * SIDE * 4) as usize];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let at = ((y * SIDE + x) * 4) as usize;
                let paint: [u8; 3] = if (20..24).contains(&y) {
                    [70, 62, 52]
                } else {
                    [242, 242, 242]
                };
                pixels[at] = paint[0];
                pixels[at + 1] = paint[1];
                pixels[at + 2] = paint[2];
                pixels[at + 3] = 255;
            }
        }

        let relative = ToneSettings::default();
        assert_eq!(relative.shout_mode, ToneShout::Relative);
        let absolute = ToneSettings {
            shout_mode: ToneShout::Absolute,
            ..ToneSettings::default()
        };

        // Read twice, because how loudness is judged is part of the
        // reading rather than a later sort: a tone carries the shout it was
        // read with, so nothing downstream can rank it by another rule.
        let loudest_relative = {
            let tones = read_region(&pixels, SIDE, whole(), &relative).tones;
            split_tones(&tones, &relative).standout[0].clone()
        };
        let loudest_absolute = {
            let tones = read_region(&pixels, SIDE, whole(), &absolute).tones;
            split_tones(&tones, &absolute).standout[0].clone()
        };

        // Read relatively, the loudest thing is the stroke: it carries the
        // chroma this record has.
        assert!(
            loudest_relative.chroma > loudest_absolute.chroma,
            "relative picked {} (chroma {:.4}), absolute picked {} (chroma {:.4})",
            loudest_relative.hex,
            loudest_relative.chroma,
            loudest_absolute.hex,
            loudest_absolute.chroma,
        );
        // And the absolute reading comes back with the near-white, which is
        // exactly the bug: the loudest colour on the record is a colour that
        // is not a colour.
        assert!(
            loudest_absolute.chroma < 0.01,
            "absolute picked {} with chroma {:.4}",
            loudest_absolute.hex,
            loudest_absolute.chroma
        );
        assert!(loudest_absolute.light > 0.9);
    }

    #[test]
    fn a_stroke_is_coherent_and_confetti_is_not() {
        let stroke = read_region(
            &record([200, 40, 40], 20..26),
            SIDE,
            whole(),
            &ToneSettings::default(),
        );
        let red = stroke
            .tones
            .iter()
            .find(|tone| tone.chroma > 0.05)
            .expect("the stroke is a tone");
        assert!(red.coherence > 0.6, "a solid band scored {}", red.coherence);

        // The same number of red pixels, scattered.
        let mut pixels = vec![0u8; (SIDE * SIDE * 4) as usize];
        let mut state = 1u32;
        let mut painted = 0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let at = ((y * SIDE + x) * 4) as usize;
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let speck = (state >> 24) < 24 && painted < 6 * SIDE;
                if speck {
                    painted += 1;
                }
                let paint: [u8; 3] = if speck { [200, 40, 40] } else { [96, 94, 92] };
                pixels[at] = paint[0];
                pixels[at + 1] = paint[1];
                pixels[at + 2] = paint[2];
                pixels[at + 3] = 255;
            }
        }
        let dust = read_region(&pixels, SIDE, whole(), &ToneSettings::default());
        let scattered = dust
            .tones
            .iter()
            .find(|tone| tone.chroma > 0.05)
            .expect("the specks are a tone");
        assert!(
            scattered.coherence < red.coherence,
            "confetti scored {} against a band's {}",
            scattered.coherence,
            red.coherence,
        );
    }

    #[test]
    fn the_lift_keeps_the_hue_and_never_dulls_it() {
        for hex in ["#7A5C2E", "#2E4A7A", "#803040"] {
            let raised = lifted(hex, 0.7, 0.3);
            let [_, a, b] = oklab_of_hex(hex);
            let [_, la, lb] = oklab_of_hex(&raised);
            let before = a.atan2(b);
            let after = la.atan2(lb);
            assert!(
                (before - after).abs() < 0.06,
                "{hex} changed hue: {before:.3} -> {after:.3}"
            );
            assert!(
                la.hypot(lb) >= a.hypot(b) - 1e-9,
                "{hex} was dulled by the lift"
            );
        }
    }

    #[test]
    fn a_grey_cannot_be_lifted_into_a_colour() {
        // Reading harder cannot invent a hue that is not there.
        assert_eq!(lifted("#808080", 1.0, 0.5), "#808080");
    }

    #[test]
    fn the_sweep_alternates_lifted_steps_and_never_repeats_a_colour() {
        let tones = read_region(
            &record([200, 40, 40], 12..30),
            SIDE,
            whole(),
            &ToneSettings::default(),
        )
        .tones;
        let split = split_tones(&tones, &ToneSettings::default());
        let sweep = sweep_of(&split, &ToneSettings::default());
        assert!(!sweep.is_empty());

        let mut seen = std::collections::HashSet::new();
        for (at, step) in sweep.iter().enumerate() {
            assert!(seen.insert(step.tone.hex.clone()), "a colour repeated");
            assert_eq!(step.lifted, at % 2 == 1);
            if !step.lifted {
                assert_eq!(step.cut, step.tone.hex);
            }
        }
    }

    #[test]
    fn the_same_record_reads_the_same_way_twice() {
        let pixels = record([200, 40, 40], 18..27);
        let one = read_region(&pixels, SIDE, whole(), &ToneSettings::default());
        let two = read_region(&pixels, SIDE, whole(), &ToneSettings::default());
        assert_eq!(one, two);
    }
}

// ---- the two questions a surface actually asks --------------------------

/// What a record is read against: the groove area, and the reading's dials.
///
/// One annulus, and it is the one the spiral runs through. The reading used
/// to take the label as well, and offer its colours as tones to cut with —
/// but the label is not where the groove is. A tone read off the paper and
/// cut into the vinyl an inch away matches nothing it sits beside, which is
/// the whole thing AUTO TUNE exists to do.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordToneRequest {
    /// The side of the square the buffer is, in pixels.
    pub side: u32,
    /// The vinyl the groove is cut through, held off the label and the rim.
    pub ring: ToneRegion,
    #[serde(default)]
    pub settings: ToneSettings,
}

/// One surface's whole answer: every bucket it holds, and the two orders
/// they can be taken in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SurfaceTones {
    pub tones: Vec<Tone>,
    pub stats: Option<ToneStats>,
    pub blend: Vec<Tone>,
    pub standout: Vec<Tone>,
}

/// One record's tones: the groove area, and where REMIX steps through it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordTones {
    pub ring: SurfaceTones,
    pub sweep: Vec<SweepStep>,
}

/// The whole reading in one call, which is what both platforms want.
///
/// One buffer: the record with its look applied and the groove not yet over
/// it. A tone read after the groove is a tone read off itself.
pub fn record_tones(vinyl: &[u8], request: &RecordToneRequest) -> RecordTones {
    let ring_read = read_region(vinyl, request.side, request.ring, &request.settings);
    let ring = split_tones(&ring_read.tones, &request.settings);
    let sweep = sweep_of(&ring, &request.settings);
    RecordTones {
        ring: SurfaceTones {
            tones: ring_read.tones,
            stats: ring_read.stats,
            blend: ring.blend,
            standout: ring.standout,
        },
        sweep,
    }
}
