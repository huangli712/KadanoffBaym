// Project : KadanoffBaym
// File    : tests/schema/support.rs
// Purpose : shared helpers of the ref-v1 reference-format tests
//

pub(crate) use std::path::Path;

pub(crate) use std::fs::{read, read_to_string, write};

pub(crate) use super::util::{RefData, RefRow};

pub(crate) use super::util::{
    OBSERVABLE_MODELS, REF_CG_SCALARS, REF_OBSERVABLE_META, REF_SELECTED_GREEN_KEYS,
    REF_SERIES_CASE_SETS,
};

use std::ops::Deref;

use super::tutil::{TempDir as Guard, tmpdir};
pub(crate) use super::util::{
    approximations, observable_components, read_ref, series_components, series_generator, write_ref,
};

pub(crate) use kadanoffbaym::complex::Complex;

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Write a file and expect that read_ref rejects it with the message
/// `why`.
pub(crate) fn expect_rejected(
    dir: &Path,
    name: &str,
    kind: &str,
    meta: &[(&str, &str)],
    rows: &[RefRow],
    why: &str,
) {
    expect_rejected_after_edit(dir, name, kind, meta, rows, None, why)
}

/// `expect_rejected` after editing the text of the written file with `edit`.
pub(crate) fn expect_rejected_after_edit(
    dir: &Path,
    name: &str,
    kind: &str,
    meta: &[(&str, &str)],
    rows: &[RefRow],
    edit: Option<fn(String) -> String>,
    why: &str,
) {
    let q = dir.join(name);
    let meta_owned: Vec<(String, String)> = meta
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    write_ref(q.to_str().unwrap(), kind, &meta_owned, rows).expect("write");
    if let Some(f) = edit {
        let text = read_to_string(&q).unwrap();
        write(&q, f(text)).unwrap();
    }
    let r = read_ref(q.to_str().unwrap());
    match r {
        Err(e) if e.msg == why => {}
        other => panic!("{name}: read_ref must reject the file with {why:?}, got {other:?}"),
    }
}

pub(crate) fn reference_row(
    comp: &str,
    i: i64,
    j: i64,
    a: i64,
    b: i64,
    re: f64,
    im: f64,
) -> RefRow {
    RefRow {
        component: comp.to_string(),
        i,
        j,
        a,
        b,
        value: Complex::new(re, im),
    }
}

/// Write/read/rewrite round trip; the two files must be byte identical.
pub(crate) fn roundtrip(
    dir: &Path,
    name: &str,
    kind: &str,
    meta: &[(&str, &str)],
    rows: &[RefRow],
) -> RefData {
    let p = dir.join(name);
    let q = dir.join(format!("re_{name}"));
    let meta_owned: Vec<(String, String)> = meta
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    write_ref(p.to_str().unwrap(), kind, &meta_owned, rows).expect("write");
    let d = read_ref(p.to_str().unwrap()).expect("read");
    assert_eq!(d.metadata["data_kind"], kind);
    for (k, v) in meta {
        assert_eq!(&d.metadata[*k], v, "{name}: metadata {k}");
    }
    assert_eq!(d.rows.len(), rows.len(), "{name}: row count");
    for (r, w) in d.rows.iter().zip(rows) {
        assert_eq!(
            (r.component.as_str(), r.i, r.j, r.a, r.b, r.value),
            (w.component.as_str(), w.i, w.j, w.a, w.b, w.value),
            "{name}: row"
        );
    }
    write_ref(q.to_str().unwrap(), kind, &meta_owned, &d.rows).expect("rewrite");
    assert_eq!(
        read(&p).unwrap(),
        read(&q).unwrap(),
        "{name}: rewrite not byte identical"
    );
    d
}

/// A temporary directory of a schema test: it is removed when dropped,
/// also when the test panics. It behaves as its path.
pub(crate) struct TempDir {
    guard: Guard,
}

impl Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        self.guard.as_ref()
    }
}

pub(crate) fn tempdir(tag: &str) -> TempDir {
    TempDir { guard: tmpdir(tag) }
}

// add one more column to the first data line
pub(crate) fn with_seventh_column(s: String) -> String {
    let mut lines = s.lines();
    let mut out = String::new();
    let mut done = false;
    for line in lines.by_ref() {
        if !done && !line.starts_with('#') && !line.trim().is_empty() {
            out.push_str(line);
            out.push_str(" 0.0\n");
            done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub(crate) fn without_key<'a>(meta: &[(&'a str, &'a str)], key: &str) -> Vec<(&'a str, &'a str)> {
    meta.iter()
        .filter(|(k, _)| *k != key)
        .map(|(k, v)| (*k, *v))
        .collect()
}
