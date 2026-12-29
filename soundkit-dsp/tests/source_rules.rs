//! The source rule: what it finds, what it lets through, and that the crate
//! keeps it.

use soundkit_dsp::source_rules::{check, check_with, Breach, Rule, FUSED, FUSED_FEATURES};

fn names(text: &str) -> Vec<String> {
    check(text).into_iter().map(|breach| breach.name).collect()
}

/// Every file under `src`, found by looking into the folder, so that a new
/// file cannot be forgotten.
#[test]
#[cfg_attr(
    target_os = "wasi",
    ignore = "reads the source folder, which a sandbox may hide"
)]
fn the_crate_keeps_the_rule() {
    let known = ["reads"];
    let found = soundkit_dsp::source_rules::check_crate(env!("CARGO_MANIFEST_DIR"), &known)
        .expect("the sources can be read");
    let text: Vec<String> = found
        .iter()
        .map(|(file, breach)| format!("{file}: {breach}"))
        .collect();
    assert!(found.is_empty(), "{}", text.join("\n"));
}

#[test]
fn every_fused_form_is_found_by_name() {
    for name in FUSED {
        let as_call = format!("fn f() {{ let y = {name}(a, b, c); }}");
        assert_eq!(names(&as_call), [*name], "called as a function");
        let as_method = format!("fn f() {{ let y = a.{name}(b, c); }}");
        assert_eq!(names(&as_method), [*name], "called as a method");
        let as_path = format!("use core::arch::any::{name};");
        assert_eq!(names(&as_path), [*name], "brought in by name");
        assert_eq!(check(&as_call)[0].rule, Rule::Fused);
    }
    // Variants that are not in the list by name.
    for name in [
        "vfmaq_laneq_f32",
        "_mm512_mask_fmadd_pd",
        "f16x8_relaxed_madd",
    ] {
        assert_eq!(names(&format!("fn f() {{ {name}(a, b, c); }}")), [name]);
    }
    for feature in FUSED_FEATURES {
        let text = format!("#[target_feature(enable = \"avx2,{feature}\")] fn f() {{}}");
        assert_eq!(names(&text), [*feature], "as a processor feature");
    }
}

#[test]
fn maths_outside_det_is_found_in_every_form() {
    for text in [
        "fn f(x: f64) -> f64 { x.sin() }",
        "fn f(x: f64) -> f64 { f64::sin(x) }",
        "fn f(x: f64) -> f64 { (x * 2.0).sin() }",
        "fn f(x: f64) -> f64 { 1.0.sin() }",
        "fn f(x: f64) -> f64 { 1.0_f64.sin() }",
        "fn f(x: (f64,)) -> f64 { x.0.sin() }",
        "fn f(x: f64) -> f64 { x\n        .sin() }",
        "fn f(x: f64) -> f64 { x./* a remark */sin() }",
        "fn f(x: &[f64]) -> Vec<f64> { x.iter().copied().map(f64::sin).collect() }",
        "type F = f64; fn f(x: f64) -> f64 { F::sin(x) }",
        "fn f(x: f64) -> f64 { <f64>::sin(x) }",
        "fn f(x: f64) -> f64 { r#x.r#sin() }",
        "#[cfg(not(test))] fn f(x: f64) -> f64 { x.sin() }",
        "#[cfg(any(test, feature = \"other\"))] fn f(x: f64) -> f64 { x.sin() }",
        "#[test] fn t() { a.sin() } fn f(x: f64) -> f64 { x.sin() }",
        "fn f() { let quote = '\"'; let y = x.sin(); }",
        "fn f<'a>(x: &'a f64) -> f64 { x.sin() }",
        "fn f() { let s = r#\"a \" quote\"#; let y = x.sin(); }",
    ] {
        assert_eq!(names(text), ["sin"], "in: {text}");
    }
    for name in [
        "powi",
        "hypot",
        "max",
        "min",
        "clamp",
        "round",
        "signum",
        "rem_euclid",
        "sum",
    ] {
        assert_eq!(names(&format!("fn f() {{ a.{name}(b) }}")), [name]);
        assert_eq!(names(&format!("fn f() {{ f64::{name}(a, b) }}")), [name]);
    }
    assert_eq!(names("fn f(v: &[f64]) -> f64 { v.iter().sum() }"), ["sum"]);
    assert_eq!(
        names("fn f(v: &[f64]) -> f64 { v.iter().sum::<f64>() }"),
        ["sum"]
    );
}

#[test]
fn a_method_that_nobody_listed_is_found() {
    let text = "fn f(x: f64) -> f64 { x.brand_new_maths() }";
    let expected = Breach {
        line: 1,
        name: "brand_new_maths".to_owned(),
        rule: Rule::NotOnTheList,
    };
    assert_eq!(check(text), [expected]);
    assert!(check_with(text, &["brand_new_maths"]).is_empty());
    // A name that is banned cannot be let in that way.
    assert_eq!(check_with("fn f() { x.sin() }", &["sin"]).len(), 1);
    assert_eq!(names("fn f() { vaddvq_f64(x) }"), ["vaddvq_f64"]);
    assert_eq!(names("use std::collections::HashMap;"), ["HashMap"]);
    assert_eq!(names("extern \"C\" { fn sin(x: f64) -> f64; }"), ["extern"]);
}

#[test]
fn what_is_allowed_passes() {
    for text in [
        "fn f(x: f64) -> f64 { x.sqrt().abs().floor().ceil().trunc().round_ties_even() }",
        "fn f(x: f64) -> f64 { det::sin_cos_turns(x).0 + det::exp(x) + crate::det::ln(x) }",
        "fn f(a: usize, b: usize) -> usize { Ord::max(a, usize::min(b, 3)) }",
        "fn f(v: &[u32]) -> Option<&u32> { v.iter().max() }",
        "fn f(v: &[u64]) -> u64 { v.iter().sum::<u64>() }",
        "// x.sin()\n/* x.sin() /* x.sin() */ x.sin() */ fn f() {}",
        "/// `x.sin()` is not used.\nfn f() {}",
        "fn f() -> &'static str { \"x.sin() and mul_add\" }",
        "#[cfg(test)] mod tests { fn f(x: f64) -> f64 { x.sin() } }",
        "#[cfg(test)] use a::b; fn f() {}",
        "#[cfg(feature = \"testing\")] pub fn f(x: f64) -> f64 { x.sin() }",
        "#[cfg(any(test, feature = \"testing\"))] mod t { fn f() { x.sin() } }",
        "#[test] fn t() { assert!(x.sin() > 0.5); }",
        "fn f() { for i in 0..len.max { } }",
        "struct S; impl S { fn mine(&self) {} } fn f(s: S) { s.mine() }",
        "use std::f64::consts::PI;",
    ] {
        assert_eq!(names(text), Vec::<String>::new(), "in: {text}");
    }
}

#[test]
fn lines_are_counted_through_everything() {
    let text = "// one\n/* two\nthree */ const S: &str = \"four\nfive\";\nfn f() {\n  x.sin()\n}";
    let breach = &check(text)[0];
    assert_eq!((breach.line, breach.name.as_str()), (6, "sin"));
    assert!(breach
        .to_string()
        .starts_with("line 6: `sin` is not the same"));
}
