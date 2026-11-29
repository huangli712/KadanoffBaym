//
// Project : SuDi (苏堤)
// File    : src/io/steady.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : steady-state plain text I/O; the header lines
//           `# SteadyFunction Nft size1` / `# SteadyGreen Nft size1 h dw`,
//           the data lines `domain component index i j re im`
//

//!
//! *Remarks* : *Steady-State Text Format*
//!
//! The steady-state data is written as plain text. The header line is
//!
//! ```text
//! # SteadyFunction Nft size1
//! # SteadyGreen Nft size1 h dw
//! ```
//!
//! and every other line contains `domain component index i j re im`, where
//! `domain` is `time` or `freq`, `component` is `data` (a `SteadyFunction`) or
//! `ret` and `les` (a `SteadyGreen`), `index` is the 1-based storage index, and
//! `i, j` are the orbital indices. All matrix elements are written. The reader
//! checks the header, the number of lines, the ranges of the indices,
//! duplicated entries, and finite values.
//!

use std::collections::HashSet;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem;
use std::str::FromStr;

use crate::complex::Complex;
use crate::types::{SteadyFunction, SteadyGreen, SteadyGrid};

use crate::io::error::IoError;

use crate::io::format::fmt_g17;

// --- string-level serialization ---

// The free helpers stay crate-private; the public surface is the standard
// Display / FromStr traits.

impl Display for SteadyFunction {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&steady_function_to_string(self))
    }
}

impl FromStr for SteadyFunction {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        steady_function_from_str(text)
    }
}

impl Display for SteadyGreen {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&steady_green_to_string(self))
    }
}

impl FromStr for SteadyGreen {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        steady_green_from_str(text)
    }
}

/// Split a steady-state text file into the header fields and the data lines.
fn read_steady_header<'a>(
    text: &'a str,
    ctx: &str,
    kind: &str,
    nfield: usize,
) -> Result<(Vec<&'a str>, Vec<&'a str>), IoError> {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return Err(IoError {
            line: 0,
            msg: format!("{ctx}: empty file"),
        });
    }
    let h: Vec<&str> = lines[0].split_whitespace().collect();
    if !(h.len() == nfield && h[0] == "#" && h[1] == kind) {
        return Err(IoError {
            line: 1,
            msg: format!("{ctx}: bad header, expected `# {kind} ...`"),
        });
    }
    Ok((h, lines[1..].to_vec()))
}

/// Write the time and frequency data of `A` under the component name `comp`.
fn write_fft_rows(out: &mut String, a: &SteadyFunction, comp: &str) {
    let d1 = a.size1;
    let d2 = a.size2;
    for (dom, data) in [("time", &a.time), ("freq", &a.freq)] {
        for n in 1..=(a.nft as usize) {
            for j in 1..=d2 {
                for i in 1..=d1 {
                    let z = data[(n - 1) * d1 * d2 + (i - 1) * d2 + (j - 1)];
                    out.push_str(&format!(
                        "{dom} {comp} {n} {i} {j} {} {}\n",
                        fmt_g17(z.re),
                        fmt_g17(z.im)
                    ));
                }
            }
        }
    }
}

/// Parse the data lines into the given arrays (component name =>
/// SteadyFunction). The lines are the text after the header line.
fn read_fft_rows(
    lines: &[&str],
    arrays: &mut [(&str, &mut SteadyFunction)],
    ctx: &str,
) -> Result<(), IoError> {
    let nft = arrays[0].1.nft;
    let d1 = arrays[0].1.size1;
    let d2 = arrays[0].1.size2;
    let nexp = 2 * arrays.len() * (nft as usize) * d1 * d2;
    if lines.len() != nexp {
        return Err(IoError {
            line: 0,
            msg: format!("{ctx}: expected {nexp} data lines, got {}", lines.len()),
        });
    }
    let mut seen: HashSet<(String, String, i64, i64, i64)> = HashSet::new();
    for (l, line) in lines.iter().enumerate() {
        let bad = |msg: String| IoError { line: l + 2, msg };
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 7 {
            return Err(bad(format!("{ctx}: line {} must have 7 columns", l + 2)));
        }
        let dom = f[0];
        let comp = f[1];
        if dom != "time" && dom != "freq" {
            return Err(bad(format!(
                "{ctx}: unknown domain {dom} at line {}",
                l + 2
            )));
        }
        let slot = arrays.iter_mut().find(|(name, _)| *name == comp);
        let (_, arr) = match slot {
            Some(x) => x,
            None => {
                return Err(bad(format!(
                    "{ctx}: unknown component {comp} at line {}",
                    l + 2
                )));
            }
        };
        let n: i64 = f[2]
            .parse()
            .map_err(|_| bad(format!("{ctx}: bad index at line {}", l + 2)))?;
        let i: i64 = f[3]
            .parse()
            .map_err(|_| bad(format!("{ctx}: bad index at line {}", l + 2)))?;
        let j: i64 = f[4]
            .parse()
            .map_err(|_| bad(format!("{ctx}: bad index at line {}", l + 2)))?;
        if !(1 <= n && n <= nft && 1 <= i && i <= d1 as i64 && 1 <= j && j <= d2 as i64) {
            return Err(bad(format!("{ctx}: index out of range at line {}", l + 2)));
        }
        let re: f64 = f[5]
            .parse()
            .map_err(|_| bad(format!("{ctx}: bad value at line {}", l + 2)))?;
        let im: f64 = f[6]
            .parse()
            .map_err(|_| bad(format!("{ctx}: bad value at line {}", l + 2)))?;
        if !re.is_finite() || !im.is_finite() {
            return Err(bad(format!("{ctx}: bad value at line {}", l + 2)));
        }
        let key = (dom.to_string(), comp.to_string(), n, i, j);
        if !seen.insert(key) {
            return Err(bad(format!("{ctx}: duplicated entry at line {}", l + 2)));
        }
        let q = ((n - 1) as usize) * d1 * d2 + (i as usize - 1) * d2 + (j as usize - 1);
        let z = Complex::new(re, im);
        if dom == "time" {
            arr.time[q] = z;
        } else {
            arr.freq[q] = z;
        }
    }
    Ok(())
}

/// Write a `SteadyFunction` to a plain text file.
fn steady_function_to_string(a: &SteadyFunction) -> String {
    let mut out = String::new();
    out.push_str(&format!("# SteadyFunction {} {}\n", a.nft, a.size1));
    write_fft_rows(&mut out, a, "data");
    out
}

/// Read a `SteadyFunction` from its plain-text representation.
fn steady_function_from_str(text: &str) -> Result<SteadyFunction, IoError> {
    let (h, lines) = read_steady_header(text, "steady_function", "SteadyFunction", 4)?;
    let nft: i64 = h[2].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_function: bad header values".into(),
    })?;
    let size1: i64 = h[3].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_function: bad header values".into(),
    })?;
    if nft < 1 || size1 < 1 {
        return Err(IoError {
            line: 1,
            msg: "steady_function: bad header values".into(),
        });
    }
    let mut a = SteadyFunction::new(nft, size1 as usize);
    read_fft_rows(&lines, &mut [("data", &mut a)], "steady_function")?;
    Ok(a)
}

/// Write a `SteadyGreen` to a plain text file.
fn steady_green_to_string(g: &SteadyGreen) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# SteadyGreen {} {} {} {}\n",
        g.grid.nft,
        g.ret.size1,
        fmt_g17(g.grid.h),
        fmt_g17(g.grid.dw)
    ));
    write_fft_rows(&mut out, &g.ret, "ret");
    write_fft_rows(&mut out, &g.les, "les");
    out
}

/// Read a `SteadyGreen` from the text produced by `steady_green_to_string`.
fn steady_green_from_str(text: &str) -> Result<SteadyGreen, IoError> {
    let (h, lines) = read_steady_header(text, "steady_green", "SteadyGreen", 6)?;
    let nft: i64 = h[2].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_green: bad header values".into(),
    })?;
    let size1: i64 = h[3].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_green: bad header values".into(),
    })?;
    let hh: f64 = h[4].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_green: bad header values".into(),
    })?;
    let dw: f64 = h[5].parse().map_err(|_| IoError {
        line: 1,
        msg: "steady_green: bad header values".into(),
    })?;
    if size1 < 1 || !(nft >= 4 && nft % 2 == 0) {
        return Err(IoError {
            line: 1,
            msg: "steady_green: bad header values".into(),
        });
    }
    let mut g = SteadyGreen::new(SteadyGrid::new_full(nft, hh, dw), size1 as usize);
    let mut ret = mem::replace(&mut g.ret, SteadyFunction::new(4, 1));
    let mut les = mem::replace(&mut g.les, SteadyFunction::new(4, 1));
    read_fft_rows(
        &lines,
        &mut [("ret", &mut ret), ("les", &mut les)],
        "steady_green",
    )?;
    g.ret = ret;
    g.les = les;
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::math::rng::rand_c64_scaled;

    /// The error of reading the corrupted `text` as a steady-state function.
    fn function_error(text: &str) -> IoError {
        steady_function_from_str(text)
            .err()
            .expect("corrupted text must be rejected")
    }

    /// The error of reading the corrupted `text` as a steady-state Green's
    /// function.
    fn green_error(text: &str) -> IoError {
        steady_green_from_str(text)
            .err()
            .expect("corrupted text must be rejected")
    }

    /// The steady-state objects round-trip through the text and the files.
    #[test]
    fn steady_plain_text_io() {
        let mut state = 42u64;
        let mut g = SteadyGreen::new(SteadyGrid::new(8, 0.1), 2);
        for data in [
            &mut g.ret.time,
            &mut g.ret.freq,
            &mut g.les.time,
            &mut g.les.freq,
        ] {
            for z in data.iter_mut() {
                *z = rand_c64_scaled(&mut state, 4.0);
            }
        }
        let text = steady_green_to_string(&g);
        let h = steady_green_from_str(&text).unwrap();
        assert_eq!(h.ret.time, g.ret.time);
        assert_eq!(h.ret.freq, g.ret.freq);
        assert_eq!(h.les.time, g.les.time);
        assert_eq!(h.les.freq, g.les.freq);
        assert!((h.grid.h - g.grid.h).abs() < 1e-15);
        assert!((h.grid.dw - g.grid.dw).abs() < 1e-12);

        let mut a = SteadyFunction::new(4, 2);
        for z in a.time.iter_mut() {
            *z = rand_c64_scaled(&mut state, 4.0);
        }
        for z in a.freq.iter_mut() {
            *z = rand_c64_scaled(&mut state, 4.0);
        }
        let text = steady_function_to_string(&a);
        let b = steady_function_from_str(&text).unwrap();
        assert_eq!(b.time, a.time);
        assert_eq!(b.freq, a.freq);
    }

    /// Corrupted text is rejected with the line number and the cause.
    #[test]
    fn steady_text_rejects_corruption() {
        let a = SteadyFunction::new(4, 2);
        let text = steady_function_to_string(&a);
        let lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
        let bad = |ls: Vec<String>| ls.join("\n");
        // a missing data line
        let trunc = bad(lines[..lines.len() - 1].to_vec());
        assert_eq!(
            function_error(&trunc),
            IoError {
                line: 0,
                msg: "steady_function: expected 32 data lines, got 31".into(),
            }
        );
        // a repeated data line
        let mut dup = lines[..lines.len() - 1].to_vec();
        dup.push(lines[1].clone());
        assert_eq!(
            function_error(&bad(dup)),
            IoError {
                line: 33,
                msg: "steady_function: duplicated entry at line 33".into(),
            }
        );
        // a header of the right length but the wrong kind, and one of the
        // right kind with a missing field
        for hdr in ["# FFTArray 4 2", "# SteadyFunction 4"] {
            let mut t: Vec<String> = vec![hdr.into()];
            t.extend(lines[1..].iter().cloned());
            assert_eq!(
                function_error(&bad(t)),
                IoError {
                    line: 1,
                    msg: "steady_function: bad header, expected `# SteadyFunction ...`".into(),
                }
            );
        }
        // unknown domain
        let mut t = lines.clone();
        t[1] = t[1].replacen("time", "tyme", 1);
        assert_eq!(
            function_error(&bad(t)),
            IoError {
                line: 2,
                msg: "steady_function: unknown domain tyme at line 2".into(),
            }
        );
        // index out of range, non-finite value, short line
        for (l, msg) in [
            (
                "time data 9 1 1 0.0 0.0",
                "steady_function: index out of range at line 2",
            ),
            (
                "time data 1 1 1 NaN 0.0",
                "steady_function: bad value at line 2",
            ),
            (
                "time data 1 1 1 0.0",
                "steady_function: line 2 must have 7 columns",
            ),
        ] {
            let mut t = lines.clone();
            t[1] = l.into();
            assert_eq!(
                function_error(&bad(t)),
                IoError {
                    line: 2,
                    msg: msg.into(),
                }
            );
        }
        // SteadyGreen: unknown component and odd Nft
        let g = SteadyGreen::new(SteadyGrid::new(8, 0.1), 2);
        let text = steady_green_to_string(&g);
        let lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
        let mut t = lines.clone();
        t[1] = t[1].replacen("ret", "adv", 1);
        assert_eq!(
            green_error(&bad(t)),
            IoError {
                line: 2,
                msg: "steady_green: unknown component adv at line 2".into(),
            }
        );
        let mut t: Vec<String> = vec!["# SteadyGreen 7 2 0.1 1.0".into()];
        t.extend(lines[1..].iter().cloned());
        assert_eq!(
            green_error(&bad(t)),
            IoError {
                line: 1,
                msg: "steady_green: bad header values".into(),
            }
        );
    }
}
