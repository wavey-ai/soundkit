//! No maths of the standard library, no fused multiply-add and nothing that differs from run
//! to run: the rule that gives the same bits on every machine.

#[test]
#[cfg_attr(
    target_os = "wasi",
    ignore = "reads the source folder, which a sandbox may hide"
)]
fn the_crate_keeps_the_rule() {
    let found = soundkit_dsp::source_rules::check_crate(env!("CARGO_MANIFEST_DIR"), &[])
        .expect("the sources can be read");
    let text: Vec<String> = found
        .iter()
        .map(|(file, breach)| format!("{file}: {breach}"))
        .collect();
    assert!(found.is_empty(), "{}", text.join("\n"));
}
