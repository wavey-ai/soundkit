//! Starts ffmpeg, sends it a signal through a pipe and reads what it prints.
//! The samples are sent as `f64`, so nothing is rounded on the way.

use super::signals::Signal;
use std::io::Write;
use std::process::{Command, Stdio};

/// What a run printed.
pub struct Output {
    /// The lines of the metadata.
    pub lines: String,
    /// Everything else.
    pub log: String,
    /// Whether it ended without an error and took the whole signal.
    pub accepted: bool,
}

/// The first line of `ffmpeg -version`, up to the copyright.
pub fn version() -> String {
    let output = Command::new("ffmpeg").arg("-version").output();
    let output = output.expect("ffmpeg on the path");
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next().expect("a version");
    line.split(" Copyright").next().unwrap().to_owned()
}

/// Runs `ffmpeg -i signal -af filters -f null -`.
pub fn run(signal: &Signal, filters: &str) -> Output {
    let rate = signal.rate.to_string();
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-nostats", "-f", "f64le"])
        .args(["-ar", &rate, "-ch_layout", signal.layout, "-i", "pipe:0"])
        .args(["-af", filters, "-c:a", "pcm_f64le", "-f", "null", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ffmpeg on the path");
    let mut input = child.stdin.take().expect("a pipe");
    let (output, taken) = std::thread::scope(|scope| {
        let feeder = scope.spawn(move || {
            let mut bytes = Vec::new();
            signal.play(|piece| {
                bytes.clear();
                bytes.extend(piece.iter().flat_map(|x| x.to_le_bytes()));
                input.write_all(&bytes)
            })
        });
        let output = child.wait_with_output().expect("an end of ffmpeg");
        // A program that refuses a signal closes the pipe.
        (output, feeder.join().expect("a feeder").is_ok())
    });
    Output {
        lines: String::from_utf8_lossy(&output.stdout).into_owned(),
        log: String::from_utf8_lossy(&output.stderr).into_owned(),
        accepted: output.status.success() && taken,
    }
}

impl Output {
    /// A figure of the summary that `ebur128` prints at the end: one decimal.
    pub fn summary(&self, name: &str) -> Option<f64> {
        let (_, summary) = self.log.rsplit_once("Summary:")?;
        let line = summary.lines().find_map(|line| {
            let rest = line.trim_start().strip_prefix(name)?;
            rest.strip_prefix(':')
        })?;
        line.split_whitespace().next()?.parse().ok()
    }

    /// Every value of one key of the metadata of `ebur128`: three decimals, one
    /// value every 100 ms.
    pub fn series(&self, key: &str) -> Vec<f64> {
        let start = format!("lavfi.r128.{key}=");
        self.lines
            .lines()
            .filter_map(|line| line.strip_prefix(&start))
            .map(|value| value.trim().parse().expect("a number"))
            .collect()
    }

    /// The last of them.
    pub fn last(&self, key: &str) -> Option<f64> {
        self.series(key).pop()
    }

    /// The overall peak level that `astats` prints: six decimals.
    pub fn stats_peak(&self) -> Option<f64> {
        let (_, value) = self.log.rsplit_once("Peak level dB: ")?;
        value.split_whitespace().next()?.parse().ok()
    }

    /// A figure of the report of `loudnorm`: two decimals.
    pub fn loudnorm(&self, name: &str) -> Option<f64> {
        let (_, value) = self.log.rsplit_once(&format!("\"{name}\" : \""))?;
        value.split('"').next()?.parse().ok()
    }
}
