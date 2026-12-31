//! Wrong versions of the converter. Each one is a mistake that really gets made, and the
//! acceptance suite must catch every one of them.

mod suite;

use suite::model::{model, Fault};
use suite::{is_about_bits, suite};

/// The faults are planted in a second, plain form of the converter. That form must be right
/// when nothing is planted, or a catch would prove nothing.
#[test]
fn the_plain_form_passes_with_nothing_wrong() {
    let subject = model(None);
    for (name, check) in suite() {
        if let Err(why) = check(&subject) {
            panic!("{name}: {why}");
        }
    }
}

/// Runs the suite on every wrong version. It must fail each time, by a check that knows the
/// right answer: one that only knows that bits have changed does not count. The output names
/// the first check that caught each fault. Without optimisation this takes the faults that the
/// design lists, which stand first, and with it all of them.
#[test]
fn every_fault_is_caught() {
    let mut missed = Vec::new();
    for &fault in suite::some(&Fault::ALL, 15) {
        let subject = model(Some(fault));
        let caught = suite()
            .into_iter()
            .filter(|(name, _)| !is_about_bits(name))
            .find_map(|(name, check)| check(&subject).err().map(|why| (name, why)));
        match caught {
            Some((name, why)) => println!("{fault:?}: {name}\n    {why}"),
            None => missed.push(fault),
        }
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}

/// The same with every check on every fault, which takes long. It writes the table of the
/// result document.
#[test]
#[ignore = "tries every check on every fault"]
fn every_check_on_every_fault() {
    for fault in Fault::ALL {
        let subject = model(Some(fault));
        let caught: Vec<&str> = suite()
            .into_iter()
            .filter(|(_, check)| check(&subject).is_err())
            .map(|(name, _)| name)
            .collect();
        println!("| `{fault:?}` | {} |", caught.join(", "));
        assert!(caught.iter().any(|name| !is_about_bits(name)), "{fault:?}");
    }
}
