//! The signals. Each one can be made again piece by piece, so a long one is
//! never held whole.

use super::truth::{k_gain, power};
use soundkit_dsp::signal::{sine, TestPart};
use soundkit_meter::Position;

type Read<'a> = Box<dyn Fn(u64, usize, &mut Vec<f64>) + Sync + 'a>;

/// Something to be measured, by either side.
pub struct Signal<'a> {
    pub rate: u32,
    /// The name that ffmpeg has for the channels.
    pub layout: &'static str,
    pub positions: Vec<Position>,
    pub frames: u64,
    read: Read<'a>,
}

impl<'a> Signal<'a> {
    /// A signal that is held whole.
    pub fn held(rate: u32, channels: usize, samples: &'a [f64]) -> Self {
        let (layout, positions) = match channels {
            1 => ("mono", vec![Position::Centre]),
            2 => ("stereo", vec![Position::Left, Position::Right]),
            _ => panic!("no layout for {channels} channels"),
        };
        Self {
            rate,
            layout,
            positions,
            frames: (samples.len() / channels) as u64,
            read: Box::new(move |first, frames, output| {
                let from = first as usize * channels;
                let to = Ord::min(from + frames * channels, samples.len());
                output.extend_from_slice(&samples[from..to]);
            }),
        }
    }

    /// One part of a test signal of the EBU.
    pub fn of_the_ebu(rate: u32, channels: usize, part: &'a TestPart) -> Self {
        use Position::{Centre, Left, LeftSurround, Right, RightSurround};
        let (layout, positions) = match channels {
            2 => ("stereo", vec![Left, Right]),
            5 => (
                "5.0(side)",
                vec![Left, Right, Centre, LeftSurround, RightSurround],
            ),
            _ => panic!("no layout for {channels} channels"),
        };
        Self {
            rate,
            layout,
            positions,
            frames: part.frames(),
            read: Box::new(move |first, frames, output| part.read(first, frames, output)),
        }
    }

    /// Hands the whole signal over in pieces of interleaved samples.
    pub fn play<E>(&self, mut take: impl FnMut(&[f64]) -> Result<(), E>) -> Result<(), E> {
        const PIECE: usize = 32_768;
        let mut piece = Vec::new();
        let mut first = 0;
        while first < self.frames {
            piece.clear();
            (self.read)(first, PIECE, &mut piece);
            take(&piece)?;
            first += (piece.len() / self.positions.len()) as u64;
        }
        Ok(())
    }
}

/// The frame nearest to a number of tenths of a second.
fn edge(tenths: u64, rate: u32) -> u64 {
    (2 * tenths * u64::from(rate) + 10) / 20
}

/// Tones, one for each channel, that change their sizes at whole tenths of a
/// second. The K-weighted power of each tenth is known.
pub struct Programme {
    pub rate: u32,
    pub layout: &'static str,
    pub positions: Vec<Position>,
    /// The weight that the standard gives to the power of each channel.
    pub weights: Vec<f64>,
    /// The frequency of each channel. All are whole multiples of 10 Hz, so each
    /// tenth of a second holds whole periods and the powers of two different
    /// tones add up.
    pub hz: Vec<u64>,
    /// Lengths in tenths of a second, with the size of each tone.
    pub parts: Vec<(u64, Vec<f64>)>,
}

/// The size of a tone that has a loudness by itself in `channels` front
/// channels.
pub fn size_for(lufs: f64, hz: u64, channels: usize) -> f64 {
    (2.0 * power(lufs) / (channels as f64 * k_gain(hz as f64))).sqrt()
}

impl Programme {
    /// One tone, the same in one or two channels, that takes these loudnesses
    /// one after the other: tenths of a second, and LUFS.
    pub fn of_one_tone(rate: u32, channels: usize, hz: u64, list: &[(u64, f64)]) -> Self {
        let (layout, positions) = match channels {
            1 => ("mono", vec![Position::Centre]),
            _ => ("stereo", vec![Position::Left, Position::Right]),
        };
        let size = |lufs: f64| vec![size_for(lufs, hz, positions.len()); positions.len()];
        Self {
            rate,
            layout,
            weights: vec![1.0; positions.len()],
            hz: vec![hz; positions.len()],
            parts: list.iter().map(|&(t, lufs)| (t, size(lufs))).collect(),
            positions,
        }
    }

    fn tenths(&self) -> u64 {
        self.parts.iter().map(|(tenths, _)| tenths).sum()
    }

    /// The K-weighted power of every tenth of a second, with `gain` for what
    /// the filters do to the power of a tone.
    pub fn steps_with(&self, gain: impl Fn(f64) -> f64) -> Vec<f64> {
        let gains: Vec<f64> = self
            .hz
            .iter()
            .zip(&self.weights)
            .map(|(hz, weight)| weight * gain(*hz as f64))
            .collect();
        let mut steps = Vec::new();
        for (tenths, sizes) in &self.parts {
            let power: f64 = sizes.iter().zip(&gains).map(|(a, g)| 0.5 * a * a * g).sum();
            steps.extend((0..*tenths).map(|_| power));
        }
        steps
    }

    /// The same by the standard's own filters.
    pub fn steps(&self) -> Vec<f64> {
        self.steps_with(k_gain)
    }

    pub fn signal(&self) -> Signal<'_> {
        let rate = self.rate;
        let frames = edge(self.tenths(), rate);
        let cycles: Vec<Vec<f64>> = self
            .hz
            .iter()
            .map(|&hz| sine(hz, 1, rate, 1.0, 0.0, period(hz, rate)))
            .collect();
        let mut ends = Vec::new();
        let mut tenths = 0;
        for (length, _) in &self.parts {
            tenths += length;
            ends.push(edge(tenths, rate));
        }
        Signal {
            rate,
            layout: self.layout,
            positions: self.positions.clone(),
            frames,
            read: Box::new(move |first, count, output| {
                let last = Ord::min(first + count as u64, frames);
                let mut part = ends.partition_point(|end| *end <= first);
                for n in first..last {
                    while ends[part] <= n {
                        part += 1;
                    }
                    for (cycle, size) in cycles.iter().zip(&self.parts[part].1) {
                        output.push(size * cycle[(n % cycle.len() as u64) as usize]);
                    }
                }
            }),
        }
    }
}

/// The frames after which a tone repeats.
fn period(hz: u64, rate: u32) -> usize {
    let (mut a, mut b) = (hz, u64::from(rate));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (u64::from(rate) / a) as usize
}

/// The K-weighted power of every tenth of a second of a loudness signal of the
/// EBU, from its levels. All its tones have 1 kHz and all its lengths are whole
/// tenths of a second.
pub fn steps_of_the_ebu(rate: u32, part: &TestPart) -> Vec<f64> {
    let mut steps = Vec::new();
    for segment in &part.segments {
        // Left, right, centre and the two surrounds.
        let weights = [1.0, 1.0, 1.0, 1.41, 1.41];
        let levels = segment.peak_dbfs.iter().zip(weights);
        let power: f64 = levels
            .filter_map(|(db, weight)| Some(weight * 0.5 * 10f64.powf((*db)? / 10.0)))
            .sum();
        let tenths = 10.0 * segment.frames as f64 / f64::from(rate);
        assert!((tenths - tenths.round()).abs() < 1e-3);
        steps.extend((0..tenths.round() as u64).map(|_| power * k_gain(1_000.0)));
    }
    steps
}
