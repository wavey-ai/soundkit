//! The acceptance suite of the lacquer measures, shared by the tests that run it on the
//! crate and the tests that run it on wrong versions of it.
#![allow(dead_code, clippy::type_complexity)]

pub mod checks;
pub mod golden;
pub mod model;

use soundkit_meter::{Cutting, MeterError};
use std::rc::Rc;

/// The function that is looked at, so that a wrong one can stand in its place.
#[derive(Clone)]
pub struct Subject {
    pub cutting: Rc<dyn Fn(&[f64], u32) -> Result<Cutting, MeterError>>,
}

impl Subject {
    pub fn real() -> Self {
        Self {
            cutting: Rc::new(soundkit_meter::cutting),
        }
    }

    pub fn read(&self, stereo: &[f64], rate: u32) -> Result<Cutting, String> {
        (self.cutting)(stereo, rate).map_err(|e| e.to_string())
    }
}

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The seven figures in their order.
pub fn figures(c: &Cutting) -> [Option<f64>; 7] {
    [
        c.side_share_100,
        c.side_share_150,
        c.side_mid_150_db,
        c.correlation_150,
        c.high_db,
        c.air_db,
        c.sibilance_p99_db,
    ]
}
