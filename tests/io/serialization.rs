// Project : KadanoffBaym
// File    : tests/io/serialization.rs
// Purpose : the plain-text serialization of the Green's-function types
//

use std::fmt::Display;
use std::str::FromStr;

use std::fs::read_to_string;

use kadanoffbaym::io::IoError;

use kadanoffbaym::io::read_contour;

use super::tutil::{tmpdir, write_file};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, LessComp, LmixComp, MatComp, RetComp};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Helper: read a contour file into an existing contour.
fn read_contour_into(path: &str, c: &mut Contour) -> Result<(), IoError> {
    let text = read_to_string(path).map_err(|e| IoError {
        line: 0,
        msg: format!("cannot read {path}: {e}"),
    })?;
    *c = Contour::from_str(&text)?;
    Ok(())
}

/// The read/write round-trip checks shared by every serialized type.
fn roundtrip_checks<T>(dir: &str, tag: &str, c1: T, mut c2: T)
where
    T: PartialEq + Display + FromStr<Err = IoError>,
{
    assert!(c1 != c2);
    let p = write_file(dir, &format!("{tag}.data"), &c1.to_string());
    let text = read_to_string(&p).unwrap();
    c2 = T::from_str(&text).unwrap();
    assert!(c1 == c2, "{tag} eq2");
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn contour_read_write() {
    let dir = tmpdir("cn");
    let c1 = Contour::new(200, 1000, 1, 1, 5.0, 4.0);
    let mut c2 = Contour::new(3, 3, 1, 1, 2.0, 2.0);
    let mut c3 = Contour::new(4, 4, 1, 1, 3.0, 3.0);
    assert!(c1 != c2 && c1 != c3);
    let p = write_file(&dir, "Cn.data", &(c1).to_string());
    read_contour_into(&p, &mut c2).unwrap();
    let text = read_to_string(&p).unwrap();
    c3 = Contour::from_str(&text).unwrap();
    assert!(c1 == c2);
    assert!(c1 == c3);
    // missing file
    let e = read_contour(&format!("{dir}/Cn.wrong")).err().unwrap();
    assert_eq!(e.line, 0);
    assert!(
        e.msg.starts_with(&format!("cannot read {dir}/Cn.wrong: ")),
        "{}",
        e.msg
    );
}

#[test]
fn gmat_read_write() {
    let dir = tmpdir("gmat");
    let m1 = MatComp::new(1000, 1, 1, Complex::new(1.0, -0.3));
    let m2 = MatComp::new(1000, 1, 1, Complex::new(0.3, 0.3));
    roundtrip_checks(&dir, "Gmat", m1, m2);
    let r1 = MatComp::new(1000, 1, 1, Complex::new(1.0, 0.0));
    let r2 = MatComp::new(1000, 1, 1, Complex::new(0.3, 0.0));
    roundtrip_checks(&dir, "Gmatr", r1, r2);
}

#[test]
fn gret_read_write() {
    let dir = tmpdir("gret");
    let m1 = RetComp::new(200, 1, 1, Complex::new(1.0, -0.3));
    let m2 = RetComp::new(200, 1, 1, Complex::new(0.3, 0.3));
    roundtrip_checks(&dir, "Gret", m1, m2);
    let r1 = RetComp::new(200, 1, 1, Complex::new(1.0, 0.0));
    let r2 = RetComp::new(200, 1, 1, Complex::new(0.3, 0.0));
    roundtrip_checks(&dir, "Gretr", r1, r2);
}

#[test]
fn glmix_read_write() {
    let dir = tmpdir("glmix");
    let m1 = LmixComp::new(200, 1000, 1, 1, Complex::new(1.0, -0.3));
    let m2 = LmixComp::new(200, 1000, 1, 1, Complex::new(0.3, 0.3));
    roundtrip_checks(&dir, "Glmix", m1, m2);
    let r1 = LmixComp::new(200, 1000, 1, 1, Complex::new(1.0, 0.0));
    let r2 = LmixComp::new(200, 1000, 1, 1, Complex::new(0.3, 0.0));
    roundtrip_checks(&dir, "Glmixr", r1, r2);
}

#[test]
fn gless_read_write() {
    let dir = tmpdir("gless");
    let m1 = LessComp::new(200, 1, 1, Complex::new(1.0, -0.3));
    let m2 = LessComp::new(200, 1, 1, Complex::new(0.3, 0.3));
    roundtrip_checks(&dir, "Gless", m1, m2);
    let r1 = LessComp::new(200, 1, 1, Complex::new(1.0, 0.0));
    let r2 = LessComp::new(200, 1, 1, Complex::new(0.3, 0.0));
    roundtrip_checks(&dir, "Glessr", r1, r2);
}
