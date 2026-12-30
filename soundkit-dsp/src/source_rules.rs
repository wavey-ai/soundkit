#![cfg(any(test, feature = "testing"))]
//! The rule that keeps the measuring crates at the same bits everywhere, as a
//! check on source text.
//!
//! What a crate computes may use `+ - * /`, `sqrt`, `abs`, `floor`, `ceil`,
//! `trunc`, `round_ties_even`, comparisons and exact conversions. Every other
//! maths function comes from [`crate::det`]. The check is an **allow-list**:
//! a method that is not on the list is a breach, whether or not anybody
//! thought of it before. On top of that the fused multiply-adds are named one
//! by one, because an intrinsic is not a method.
//!
//! Text has no types. So a name that means one thing for a whole number and
//! another for a float is refused in the form that a float could take, and
//! the message says which form is open to whole numbers: `Ord::max(a, b)` in
//! place of `a.max(b)`, `sum::<u64>()` in place of `sum()`.
//!
//! Comments, strings and test code are not looked at. Test code is what
//! stands under `#[test]`, `#[cfg(test)]` or `#[cfg(feature = "testing")]`.
//! What the check cannot see: `%` on floats, sums whose order depends on the
//! data, and a crate that hides a call inside a macro of its own.

use core::fmt;
use std::path::Path;

/// Why a piece of source is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// A multiply and an add with one rounding.
    Fused,
    /// A maths function whose result may differ between platforms, or a form
    /// of `max`, `min`, `clamp`, `sum` that floats could take.
    NotInDet,
    /// A method or an intrinsic that is not on the allow-list.
    NotOnTheList,
    /// Something that is not the same on every run or that leaves Rust.
    NotRepeatable,
}

/// One place in the source that breaks the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Breach {
    /// The line, counted from 1.
    pub line: usize,
    /// The name that breaks the rule.
    pub name: String,
    /// Which rule.
    pub rule: Rule,
}

impl fmt::Display for Breach {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self.rule {
            Rule::Fused => "is a fused multiply-add; write the product and the sum apart",
            Rule::NotInDet => match self.name.as_str() {
                "max" | "min" | "clamp" => {
                    "may return either zero for floats; use det::larger and det::smaller, \
                     or Ord::max and Ord::min for whole numbers"
                }
                "sum" | "product" => {
                    "has no written order; write the loop, or name the whole-number type"
                }
                _ => "is not the same on every platform; use soundkit_dsp::det",
            },
            Rule::NotOnTheList => "is not on the allow-list",
            Rule::NotRepeatable => "is not repeatable or not Rust",
        };
        write!(f, "line {}: `{}` {}", self.line, self.name, reason)
    }
}

/// Checks one source text. An empty answer means that it keeps the rule.
pub fn check(text: &str) -> Vec<Breach> {
    check_with(text, &[])
}

/// The same, with further methods that the caller has looked at and allows,
/// such as those of its own types in other files. A name that the rule bans
/// stays banned when it stands here.
pub fn check_with(text: &str, allowed: &[&str]) -> Vec<Breach> {
    let tokens = without_test_code(tokens(text));
    let own = methods_defined(&tokens);
    let mut known: Vec<&str> = own.iter().map(String::as_str).collect();
    known.extend_from_slice(allowed);
    breaches(&tokens, &known)
}

/// Checks every `.rs` file under `src` of the crate at `manifest_dir`, which a
/// test gives as `env!("CARGO_MANIFEST_DIR")`. Methods defined in one file are
/// known in the others. Each breach comes with its file.
pub fn check_crate(manifest_dir: &str, allowed: &[&str]) -> std::io::Result<Vec<(String, Breach)>> {
    let mut files = Vec::new();
    collect(&Path::new(manifest_dir).join("src"), &mut files)?;
    files.sort();
    let sources: Vec<(String, Vec<Token>)> = files
        .into_iter()
        .map(|(name, text)| (name, without_test_code(tokens(&text))))
        .collect();
    let own: Vec<String> = sources
        .iter()
        .flat_map(|(_, tokens)| methods_defined(tokens))
        .collect();
    let mut known: Vec<&str> = own.iter().map(String::as_str).collect();
    known.extend_from_slice(allowed);
    let mut found = Vec::new();
    for (name, tokens) in &sources {
        for breach in breaches(tokens, &known) {
            found.push((name.clone(), breach));
        }
    }
    Ok(found)
}

/// Every source file under a folder, with its text.
fn collect(folder: &Path, files: &mut Vec<(String, String)>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, files)?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push((path.display().to_string(), std::fs::read_to_string(&path)?));
        }
    }
    Ok(())
}

/// The methods of `f32` and `f64` that are not on the allow-list.
const FLOAT_MATHS: &[&str] = &[
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "clamp",
    "copysign",
    "cos",
    "cosh",
    "div_euclid",
    "erf",
    "erfc",
    "exp",
    "exp2",
    "exp_m1",
    "fract",
    "gamma",
    "hypot",
    "lerp",
    "ln",
    "ln_1p",
    "ln_gamma",
    "log",
    "log10",
    "log2",
    "max",
    "maximum",
    "maximum_number",
    "midpoint",
    "min",
    "minimum",
    "minimum_number",
    "mul_add",
    "next_down",
    "next_up",
    "powf",
    "powi",
    "product",
    "recip",
    "rem_euclid",
    "round",
    "signum",
    "sin",
    "sin_cos",
    "sinh",
    "sum",
    "tan",
    "tanh",
    "to_degrees",
    "to_radians",
];

/// Of those, the names that whole numbers share, and that a path may name
/// when it names a whole-number type.
const SHARED_WITH_INTEGERS: &[&str] = &[
    "clamp",
    "div_euclid",
    "max",
    "midpoint",
    "min",
    "product",
    "rem_euclid",
    "signum",
    "sum",
];

const INTEGERS: &[&str] = &[
    "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize",
];

/// The fused forms by name. The patterns in `is_fused` cover their variants.
pub const FUSED: &[&str] = &[
    "mul_add",
    "vfma_f32",
    "vfma_f64",
    "vfmaq_f32",
    "vfmaq_f64",
    "vfmaq_n_f64",
    "vfmaq_lane_f64",
    "vfmaq_laneq_f64",
    "vfmad_lane_f64",
    "vfms_f32",
    "vfms_f64",
    "vfmsq_f32",
    "vfmsq_f64",
    "vfmsq_n_f64",
    "vfmsq_laneq_f64",
    "vmla_f32",
    "vmla_f64",
    "vmlaq_f32",
    "vmlaq_f64",
    "vmls_f32",
    "vmlsq_f32",
    "vmlsq_f64",
    "_mm_fmadd_pd",
    "_mm_fmadd_ps",
    "_mm_fmadd_sd",
    "_mm_fmadd_ss",
    "_mm256_fmadd_pd",
    "_mm256_fmadd_ps",
    "_mm512_fmadd_pd",
    "_mm512_fmadd_ps",
    "_mm_fmsub_pd",
    "_mm256_fmsub_pd",
    "_mm256_fmsub_ps",
    "_mm_fnmadd_pd",
    "_mm256_fnmadd_pd",
    "_mm256_fnmadd_ps",
    "_mm256_fnmsub_pd",
    "_mm256_fmaddsub_pd",
    "_mm256_fmsubadd_pd",
    "f32x4_relaxed_madd",
    "f32x4_relaxed_nmadd",
    "f64x2_relaxed_madd",
    "f64x2_relaxed_nmadd",
    "fmaf64",
    "fmaf32",
    "fmuladdf64",
    "simd_fma",
    "simd_relaxed_fma",
];

/// The processor features that bring fused forms.
pub const FUSED_FEATURES: &[&str] = &["fma", "fma4", "relaxed-simd", "vfp4"];

/// The intrinsics that round each operation once and keep the lanes apart.
const INTRINSICS: &[&str] = &[
    "vld1q_f64",
    "vst1q_f64",
    "vdupq_n_f64",
    "vaddq_f64",
    "vsubq_f64",
    "vmulq_f64",
    "vdivq_f64",
    "vabsq_f64",
    "vnegq_f64",
    "vsqrtq_f64",
    "vgetq_lane_f64",
    "_mm256_loadu_pd",
    "_mm256_storeu_pd",
    "_mm256_set1_pd",
    "_mm256_setzero_pd",
    "_mm256_add_pd",
    "_mm256_sub_pd",
    "_mm256_mul_pd",
    "_mm256_div_pd",
    "_mm256_sqrt_pd",
    "v128_load",
    "v128_store",
    "f64x2_splat",
    "f64x2_add",
    "f64x2_sub",
    "f64x2_mul",
    "f64x2_div",
    "f64x2_abs",
    "f64x2_neg",
    "f64x2_sqrt",
    "f64x2_extract_lane",
];

/// Methods that may be called: the few of floats, and those of whole numbers,
/// slices, strings, iterators, options and results that do no float maths.
#[rustfmt::skip]
const METHODS: &[&str] = &[
    // Floats.
    "sqrt", "abs", "floor", "ceil", "trunc", "round_ties_even", "total_cmp", "partial_cmp",
    "to_bits", "is_finite", "is_nan", "is_infinite", "is_normal", "is_subnormal",
    "is_sign_negative", "is_sign_positive",
    // Whole numbers.
    "abs_diff", "checked_add", "checked_div", "checked_mul", "checked_next_power_of_two",
    "checked_pow", "checked_rem", "checked_shl", "checked_shr", "checked_sub", "count_ones",
    "count_zeros", "div_ceil", "ilog2", "is_multiple_of", "is_power_of_two", "isqrt",
    "leading_zeros", "next_multiple_of", "next_power_of_two", "overflowing_add",
    "overflowing_sub", "pow", "reverse_bits", "rotate_left", "rotate_right", "saturating_add",
    "saturating_mul", "saturating_pow", "saturating_sub", "swap_bytes", "to_be_bytes", "to_le_bytes",
    "to_ne_bytes", "trailing_zeros", "unsigned_abs", "wrapping_add", "wrapping_mul",
    "wrapping_neg", "wrapping_shl", "wrapping_shr", "wrapping_sub",
    // Slices, vectors, strings, queues.
    "append", "as_array", "as_bytes", "as_chunks", "as_chunks_mut", "as_mut_slice", "as_slice", "as_str",
    "binary_search", "binary_search_by", "binary_search_by_key", "bytes", "capacity", "char_indices",
    "chars", "chunks", "chunks_exact", "chunks_exact_mut", "chunks_mut", "clear", "concat",
    "contains", "contains_key", "copy_from_slice", "copy_within", "clone_from_slice", "dedup",
    "drain", "ends_with", "entry", "extend", "extend_from_slice", "extend_from_within", "fill",
    "first", "first_chunk", "first_mut", "get", "get_mut", "insert", "into_boxed_slice",
    "is_empty", "is_sorted", "iter", "iter_mut", "join", "keys", "last", "last_mut", "len",
    "lines", "or_default", "or_insert", "partition_point", "pop", "pop_back", "pop_front",
    "push", "push_back", "push_front", "push_str", "range", "rchunks_exact", "remainder",
    "remove", "repeat", "reserve", "reserve_exact", "resize", "resize_with", "retain", "reverse",
    "rotate", "select_nth_unstable_by", "shrink_to_fit", "sort", "sort_by", "sort_by_key",
    "sort_unstable", "sort_unstable_by", "sort_unstable_by_key", "split", "split_at",
    "split_at_mut", "split_first", "split_last", "split_off", "split_whitespace", "starts_with",
    "strip_prefix", "strip_suffix", "swap", "swap_remove", "swap_with_slice", "to_owned",
    "to_string", "to_vec", "trim", "truncate", "values", "values_mut", "windows",
    // Iterators.
    "all", "any", "by_ref", "chain", "cloned", "collect", "copied", "count", "cycle",
    "enumerate", "filter", "filter_map", "find", "find_map", "flat_map", "flatten", "for_each",
    "inspect", "into_iter", "map", "map_while", "next", "next_back", "nth", "peek", "peekable",
    "position", "rev", "rposition", "scan", "skip", "skip_while", "step_by", "successors",
    "take", "take_while", "try_fold", "try_for_each", "unzip", "zip",
    // Options, results, borrowing, comparing, formatting.
    "and", "and_then", "as_deref", "as_mut", "as_ref", "borrow", "borrow_mut", "clone",
    "cmp", "eq", "expect", "field", "finish", "finish_non_exhaustive", "fmt", "ge",
    "get_or_insert_with", "gt", "into", "into_inner", "is_err", "is_none", "is_none_or",
    "is_ok", "is_ok_and", "is_some", "is_some_and", "le", "lt", "map_err", "map_or",
    "map_or_else", "ne", "ok", "ok_or", "ok_or_else", "or", "or_else", "replace", "reversed",
    "take_if", "then", "then_some", "then_with", "transpose", "try_into", "unwrap_or",
    "unwrap_or_default", "unwrap_or_else", "write_fmt", "write_str",
    // The types of this crate, for the crates that use them.
    "at", "biquads", "forward", "frames", "gain_at", "inverse", "peak", "process", "read",
    "real_forward", "real_inverse", "real_pair_forward", "real_pair_inverse", "real_pair_power",
    "reset", "samples", "size",
];

/// Names that are not the same on every run, or that leave Rust.
const NOT_REPEATABLE: &[&str] = &[
    "HashMap",
    "HashSet",
    "RandomState",
    "Instant",
    "SystemTime",
    "thread",
    "extern",
    "asm",
    "global_asm",
    "naked_asm",
    "intrinsics",
    "libm",
];

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Name(String),
    Text(String),
    Number,
    Sign(char),
}

#[derive(Clone, Debug)]
struct Token {
    line: usize,
    kind: Kind,
}

/// The source as names, strings, numbers and signs. Comments are gone.
fn tokens(text: &str) -> Vec<Token> {
    let letters: Vec<char> = text.chars().collect();
    let at = |i: usize| letters.get(i).copied().unwrap_or('\0');
    let mut found = Vec::new();
    let mut line = 1;
    let mut i = 0;
    while i < letters.len() {
        let letter = letters[i];
        let start_line = line;
        if letter == '\n' {
            line += 1;
            i += 1;
        } else if letter.is_whitespace() {
            i += 1;
        } else if letter == '/' && at(i + 1) == '/' {
            while i < letters.len() && letters[i] != '\n' {
                i += 1;
            }
        } else if letter == '/' && at(i + 1) == '*' {
            let mut depth = 1;
            i += 2;
            while i < letters.len() && depth > 0 {
                if at(i) == '/' && at(i + 1) == '*' {
                    depth += 1;
                    i += 1;
                } else if at(i) == '*' && at(i + 1) == '/' {
                    depth -= 1;
                    i += 1;
                } else if at(i) == '\n' {
                    line += 1;
                }
                i += 1;
            }
        } else if let Some(end) = raw_string(&letters, i) {
            let content: String = letters[i..end].iter().collect();
            line += content.matches('\n').count();
            found.push(Token {
                line: start_line,
                kind: Kind::Text(content),
            });
            i = end;
        } else if letter == '"' || (matches!(letter, 'b' | 'c') && at(i + 1) == '"') {
            i += if letter == '"' { 1 } else { 2 };
            let mut content = String::new();
            while i < letters.len() && letters[i] != '"' {
                if letters[i] == '\\' {
                    i += 1;
                }
                if at(i) == '\n' {
                    line += 1;
                }
                content.push(at(i));
                i += 1;
            }
            i += 1;
            found.push(Token {
                line: start_line,
                kind: Kind::Text(content),
            });
        } else if letter == '\'' {
            // A character, or the name of a lifetime.
            if at(i + 1) == '\\' {
                i += 3;
                while i < letters.len() && letters[i] != '\'' {
                    i += 1;
                }
                i += 1;
            } else if at(i + 2) == '\'' {
                i += 3;
            } else {
                i += 1;
                while at(i).is_alphanumeric() || at(i) == '_' {
                    i += 1;
                }
            }
        } else if letter.is_alphabetic() || letter == '_' {
            if letter == 'r' && at(i + 1) == '#' {
                i += 2;
            }
            let mut name = String::new();
            while at(i).is_alphanumeric() || at(i) == '_' {
                name.push(at(i));
                i += 1;
            }
            found.push(Token {
                line,
                kind: Kind::Name(name),
            });
        } else if letter.is_ascii_digit() {
            while at(i).is_ascii_alphanumeric()
                || at(i) == '_'
                || (at(i) == '.' && at(i + 1).is_ascii_digit())
            {
                let exponent = matches!(at(i), 'e' | 'E') && matches!(at(i + 1), '+' | '-');
                i += if exponent { 2 } else { 1 };
            }
            // `1.` is a number, `1..n` a range, `1.abs()` a call.
            if at(i) == '.' && at(i + 1) != '.' && !(at(i + 1).is_alphabetic() || at(i + 1) == '_')
            {
                i += 1;
            }
            found.push(Token {
                line,
                kind: Kind::Number,
            });
        } else {
            found.push(Token {
                line,
                kind: Kind::Sign(letter),
            });
            i += 1;
        }
    }
    found
}

/// The end of a raw string that starts at `i`, if one does.
fn raw_string(letters: &[char], i: usize) -> Option<usize> {
    let at = |i: usize| letters.get(i).copied().unwrap_or('\0');
    let mut j = i;
    if matches!(at(j), 'b' | 'c') {
        j += 1;
    }
    if at(j) != 'r' {
        return None;
    }
    j += 1;
    let mut marks = 0;
    while at(j) == '#' {
        marks += 1;
        j += 1;
    }
    if at(j) != '"' {
        return None;
    }
    j += 1;
    while j < letters.len() {
        if at(j) == '"' && (1..=marks).all(|k| at(j + k) == '#') {
            return Some(j + 1 + marks);
        }
        j += 1;
    }
    Some(letters.len())
}

fn is_sign(tokens: &[Token], i: usize, sign: char) -> bool {
    tokens.get(i).is_some_and(|t| t.kind == Kind::Sign(sign))
}

fn name_at(tokens: &[Token], i: usize) -> Option<&str> {
    match tokens.get(i) {
        Some(Token {
            kind: Kind::Name(name),
            ..
        }) => Some(name),
        _ => None,
    }
}

/// The index behind the bracket that closes the one at `i`.
fn behind_bracket(tokens: &[Token], i: usize) -> usize {
    let mut depth = 0;
    let mut j = i;
    while j < tokens.len() {
        match tokens[j].kind {
            Kind::Sign('(' | '[' | '{') => depth += 1,
            Kind::Sign(')' | ']' | '}') => depth -= 1,
            _ => {}
        }
        j += 1;
        if depth == 0 {
            break;
        }
    }
    j
}

/// Takes out everything that only a test build holds.
fn without_test_code(tokens: Vec<Token>) -> Vec<Token> {
    let mut kept = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let inner = is_sign(&tokens, i + 1, '!');
        let open = i + 1 + usize::from(inner);
        if !(is_sign(&tokens, i, '#') && is_sign(&tokens, open, '[')) {
            kept.push(tokens[i].clone());
            i += 1;
            continue;
        }
        let behind = behind_bracket(&tokens, open);
        if !is_test_attribute(&tokens[open + 1..behind - 1]) {
            kept.extend_from_slice(&tokens[i..behind]);
            i = behind;
            continue;
        }
        if inner {
            // The whole file is test code.
            return kept;
        }
        // Skip the item: to its `;`, or to the end of its braces.
        i = behind;
        while i < tokens.len() {
            match tokens[i].kind {
                Kind::Sign(';' | ',') => {
                    i += 1;
                    break;
                }
                Kind::Sign('{') => {
                    i = behind_bracket(&tokens, i);
                    break;
                }
                Kind::Sign('(' | '[') => i = behind_bracket(&tokens, i),
                Kind::Sign('}' | ')') => break,
                _ => i += 1,
            }
        }
    }
    kept
}

/// `test`, or a `cfg` that holds in test builds only.
fn is_test_attribute(tokens: &[Token]) -> bool {
    match name_at(tokens, 0) {
        Some("test") => tokens.len() == 1,
        Some("cfg") if tokens.len() > 3 => is_test_only(&tokens[2..tokens.len() - 1]),
        _ => false,
    }
}

fn is_test_only(condition: &[Token]) -> bool {
    match name_at(condition, 0) {
        Some("test") => condition.len() == 1,
        Some("feature") => {
            matches!(condition.get(2), Some(Token { kind: Kind::Text(name), .. }) if name == "testing")
        }
        Some(join @ ("any" | "all")) if condition.len() > 3 => {
            let mut parts = Vec::new();
            let list = &condition[2..condition.len() - 1];
            let (mut from, mut i) = (0, 0);
            while i < list.len() {
                if is_sign(list, i, '(') {
                    i = behind_bracket(list, i);
                } else {
                    if is_sign(list, i, ',') {
                        parts.push(&list[from..i]);
                        from = i + 1;
                    }
                    i += 1;
                }
            }
            if from < list.len() {
                parts.push(&list[from..]);
            }
            if join == "any" {
                parts.iter().all(|part| is_test_only(part))
            } else {
                parts.iter().any(|part| is_test_only(part))
            }
        }
        _ => false,
    }
}

fn methods_defined(tokens: &[Token]) -> Vec<String> {
    (1..tokens.len())
        .filter(|&i| name_at(tokens, i - 1) == Some("fn"))
        .filter_map(|i| name_at(tokens, i).map(str::to_owned))
        .collect()
}

fn is_fused(name: &str) -> bool {
    let arm = ["vfma", "vfms", "vmla", "vmls"]
        .iter()
        .any(|start| name.starts_with(start));
    let intel = name.starts_with("_mm")
        && [
            "_fmadd",
            "_fmsub",
            "_fnmadd",
            "_fnmsub",
            "_fmaddsub",
            "_fmsubadd",
        ]
        .iter()
        .any(|part| name.contains(part));
    let web = name.contains("relaxed_madd") || name.contains("relaxed_nmadd");
    let compiler =
        name.starts_with("fmaf") || name.starts_with("fmuladdf") || name.contains("_fma");
    arm || (intel || web || compiler) || FUSED.contains(&name) || name.starts_with("algebraic_")
}

fn is_intrinsic(name: &str) -> bool {
    let web = [
        "f64x2_", "f32x4_", "i64x2_", "i32x4_", "i16x8_", "i8x16_", "u64x2_", "u32x4_", "v128_",
    ];
    let arm = name.starts_with('v')
        && [
            "_f64", "_f32", "_s64", "_s32", "_s16", "_u64", "_u32", "_u16", "_u8", "_s8",
        ]
        .iter()
        .any(|end| name.ends_with(end));
    name.starts_with("_mm") || arm || web.iter().any(|start| name.starts_with(start))
}

/// The breaches in source that holds no test code any more.
fn breaches(tokens: &[Token], known: &[&str]) -> Vec<Breach> {
    let mut found = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let rule = match &token.kind {
            Kind::Text(text) => text
                .split(',')
                .map(|part| part.trim().trim_start_matches(['+', '-']))
                .find(|part| FUSED_FEATURES.contains(part))
                .map(|part| (part.to_owned(), Rule::Fused)),
            Kind::Name(name) => rule_for(tokens, i, name, known).map(|rule| (name.clone(), rule)),
            _ => None,
        };
        if let Some((name, rule)) = rule {
            found.push(Breach {
                line: token.line,
                name,
                rule,
            });
        }
    }
    found
}

/// What is wrong with the name at `i`, if anything.
fn rule_for(tokens: &[Token], i: usize, name: &str, known: &[&str]) -> Option<Rule> {
    if is_fused(name) {
        return Some(Rule::Fused);
    }
    if NOT_REPEATABLE.contains(&name) {
        return Some(Rule::NotRepeatable);
    }
    if is_intrinsic(name) && !INTRINSICS.contains(&name) {
        return Some(Rule::NotOnTheList);
    }
    let before = |n: usize, sign: char| i >= n && is_sign(tokens, i - n, sign);
    let turbofish =
        is_sign(tokens, i + 1, ':') && is_sign(tokens, i + 2, ':') && is_sign(tokens, i + 3, '<');
    let called = is_sign(tokens, i + 1, '(') || turbofish;
    let is_method = called && before(1, '.') && !before(2, '.');
    let in_path = before(1, ':') && before(2, ':');
    let shared = SHARED_WITH_INTEGERS.contains(&name);
    if FLOAT_MATHS.contains(&name) {
        if is_method {
            // `max()` and `min()` of an iterator ask for `Ord`, which no
            // float has. `sum::<u64>()` names its type.
            let of_iterator = matches!(name, "max" | "min")
                && is_sign(tokens, i + 1, '(')
                && is_sign(tokens, i + 2, ')');
            let named = turbofish && name_at(tokens, i + 4).is_some_and(|t| INTEGERS.contains(&t));
            return (!(of_iterator || (shared && named))).then_some(Rule::NotInDet);
        }
        if in_path {
            let owner = i
                .checked_sub(3)
                .and_then(|k| name_at(tokens, k))
                .unwrap_or("");
            let ours = matches!(owner, "det" | "self" | "super");
            let whole = shared && (INTEGERS.contains(&owner) || matches!(owner, "Ord" | "cmp"));
            // The name of a module of constants is not a call.
            return (!(ours || whole)).then_some(Rule::NotInDet);
        }
        return None;
    }
    (is_method && !METHODS.contains(&name) && !known.contains(&name)).then_some(Rule::NotOnTheList)
}
