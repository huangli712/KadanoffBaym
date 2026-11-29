//
// Project : SuDi (苏堤)
// File    : src/io/green.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : plain-text IO of the standard contour containers
//

//!
//! Layout: formatting helpers, then the writers (section -> whole
//! object; the single components serialize through their `Display`
//! impls), then the readers in the same order (section -> whole
//! object; the single components parse through their `FromStr` impls),
//! then the file wrappers. The per-type order is the same
//! everywhere: mat/ret/lmix/less for the components, then green,
//! timestep, time function, contour for the objects.
//!
//! Format:
//!
//! - Comment lines start with `#`.
//! - Parameter lines read `key : value`.
//! - Every block is introduced by an `index :%4i [%4i] ` line (with a
//!   trailing space) and followed by column-major element lines
//!   `%4i %4i %16.12f %16.12f` (row `n`, column `m`, real, imag).
//! - The ret/less components serialize the FULL time square; the
//!   non-stored triangle is reconstructed via the hermiticity
//!   relations (zeros when the blocks are non-square).
//! - `# Standard Contour-Ordered Green's Function:` + `sign` header,
//!   then the mat/ret/lmix/less sections separated by blank lines.
//!
//! Index translation: the file stores the numbers of points (`ntime`,
//! `ntau`), the in-memory objects the numbers of intervals:
//! `ntime = nt + 1` and `ntau = ntau + 1`.
//!

use std::fmt::{Display, Formatter, Result as FmtResult};
use std::fs;
use std::str::FromStr;

use super::error::IoError;
use super::lines::Lines;
use crate::complex::Complex;
use crate::types::{Contour, Sign};
use crate::types::{ContourGreen, GreenTimeStep, TimeFunction};
use crate::types::{LessComp, LmixComp, MatComp, RetComp};

use crate::types::MATSUBARA;

use crate::io::format::{fmt_f12, fmt_i4};

// --- string-level serialization ---

// The free helpers stay crate-private; the public surface is the standard
// Display / FromStr traits.

impl Display for MatComp {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let mut s = String::new();
        write_mat_section(&mut s, self);
        f.write_str(&s)
    }
}

impl FromStr for MatComp {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        let mut ls = Lines::new(text);
        read_mat_section(&mut ls)
    }
}

impl Display for RetComp {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let mut s = String::new();
        write_ret_section(&mut s, self);
        f.write_str(&s)
    }
}

impl FromStr for RetComp {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        let mut ls = Lines::new(text);
        read_ret_section(&mut ls)
    }
}

impl Display for LmixComp {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let mut s = String::new();
        write_lmix_section(&mut s, self);
        f.write_str(&s)
    }
}

impl FromStr for LmixComp {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        let mut ls = Lines::new(text);
        read_lmix_section(&mut ls)
    }
}

impl Display for LessComp {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let mut s = String::new();
        write_less_section(&mut s, self);
        f.write_str(&s)
    }
}

impl FromStr for LessComp {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        let mut ls = Lines::new(text);
        read_less_section(&mut ls)
    }
}

impl Display for ContourGreen {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&green_to_string(self))
    }
}

impl FromStr for ContourGreen {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        green_from_str(text)
    }
}

impl Display for GreenTimeStep {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&timestep_to_string(self))
    }
}

impl FromStr for GreenTimeStep {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        timestep_from_str(text)
    }
}

impl Display for TimeFunction {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&time_function_to_string(self))
    }
}

impl FromStr for TimeFunction {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        time_function_from_str(text)
    }
}

impl Display for Contour {
    /// Writes the plain-text representation.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&contour_to_string(self))
    }
}

impl FromStr for Contour {
    /// The parse error with the line number.
    type Err = IoError;

    /// Reads the plain-text representation; an error reports its line.
    fn from_str(text: &str) -> Result<Self, IoError> {
        contour_from_str(text)
    }
}

// --- writers ---

/// Stored-or-reconstructed ret block (0-based `(tstp, j)`).
fn ret_block_value(ret: &RetComp, tstp: i64, j: i64) -> Vec<Complex> {
    if tstp >= j {
        ret.block(ret.idx(tstp, j)).to_vec()
    } else {
        let src = ret.block(ret.idx(j, tstp));
        let (s1, s2) = (ret.size1, ret.size2);
        let mut out = vec![Complex::ZERO; s1 * s2];
        for a in 0..s1 {
            for b in 0..s2 {
                out[a * s2 + b] = -src[b * s1 + a].conj();
            }
        }
        out
    }
}

/// Stored-or-reconstructed less block (0-based `(i, tstp)`).
fn less_block_value(less: &LessComp, i: i64, tstp: i64) -> Vec<Complex> {
    if i <= tstp {
        less.block(less.idx(i, tstp)).to_vec()
    } else {
        let src = less.block(less.idx(tstp, i));
        let (s1, s2) = (less.size1, less.size2);
        let mut out = vec![Complex::ZERO; s1 * s2];
        for a in 0..s1 {
            for b in 0..s2 {
                out[a * s2 + b] = -src[b * s1 + a].conj();
            }
        }
        out
    }
}

/// Append the element lines of a block in column-major order (row, column, real
/// and imaginary parts, the indices from 1).
fn write_element_lines(out: &mut String, block: &[Complex], s1: usize, s2: usize) {
    for m in 0..s2 {
        for n in 0..s1 {
            let v = block[n * s2 + m];
            out.push_str(&format!(
                "{} {} {} {}\n",
                fmt_i4(n as i64 + 1),
                fmt_i4(m as i64 + 1),
                fmt_f12(v.re),
                fmt_f12(v.im)
            ));
        }
    }
}

/// Append the `mat` section: the parameters and all blocks.
pub(super) fn write_mat_section(out: &mut String, mat: &MatComp) {
    out.push_str("# Contour-Ordered Green's Function: Matsubara Component (G)\n");
    out.push_str("type  : mat\n");
    out.push_str(&format!("ntau  : {}\n", mat.ntau + 1));
    out.push_str(&format!("ndim1 : {}\n", mat.size1));
    out.push_str(&format!("ndim2 : {}\n", mat.size2));
    out.push_str("data  : \n");
    for i in 0..mat.nblocks() {
        out.push_str(&format!("index :{} \n", fmt_i4(i as i64 + 1)));
        write_element_lines(out, mat.block(i), mat.size1, mat.size2);
    }
}

/// Append the `ret` section: the full time square, the non-stored triangle
/// reconstructed by the hermiticity relations (zeros for non-square blocks).
pub(super) fn write_ret_section(out: &mut String, ret: &RetComp) {
    out.push_str("# Contour-Ordered Green's Function: Retarded Component (G)\n");
    out.push_str("type  : ret\n");
    out.push_str(&format!("ntime : {}\n", ret.nt + 1));
    out.push_str(&format!("ndim1 : {}\n", ret.size1));
    out.push_str(&format!("ndim2 : {}\n", ret.size2));
    out.push_str("data  : \n");
    let square = ret.size1 == ret.size2;
    for i in 0..=ret.nt {
        for j in 0..=ret.nt {
            out.push_str(&format!(
                "index :{} {} \n",
                fmt_i4(j as i64 + 1),
                fmt_i4(i as i64 + 1)
            ));
            if j >= i || square {
                // value ret[j, i] (1-based) via the hermiticity fallback
                let blk = ret_block_value(ret, j as i64, i as i64);
                write_element_lines(out, &blk, ret.size1, ret.size2);
            } else {
                let zeros = vec![Complex::ZERO; ret.size1 * ret.size2];
                write_element_lines(out, &zeros, ret.size1, ret.size2);
            }
        }
    }
}

/// Append the `lmix` section: the parameters and all blocks.
pub(super) fn write_lmix_section(out: &mut String, lmix: &LmixComp) {
    out.push_str("# Contour-Ordered Green's Function: Left-Mixing Component (G)\n");
    out.push_str("type  : lmix\n");
    out.push_str(&format!("ntime : {}\n", lmix.nt + 1));
    out.push_str(&format!("ntau  : {}\n", lmix.ntau + 1));
    out.push_str(&format!("ndim1 : {}\n", lmix.size1));
    out.push_str(&format!("ndim2 : {}\n", lmix.size2));
    out.push_str("data  : \n");
    for i in 0..=lmix.ntau {
        for j in 0..=lmix.nt {
            out.push_str(&format!(
                "index :{} {} \n",
                fmt_i4(j as i64 + 1),
                fmt_i4(i as i64 + 1)
            ));
            let k = lmix.idx(j as i64, i as i64);
            write_element_lines(out, lmix.block(k), lmix.size1, lmix.size2);
        }
    }
}

/// Append the `less` section: the full time square, the non-stored triangle
/// reconstructed by the hermiticity relations (zeros for non-square blocks).
pub(super) fn write_less_section(out: &mut String, less: &LessComp) {
    out.push_str("# Contour-Ordered Green's Function: Lesser Component (G)\n");
    out.push_str("type  : less\n");
    out.push_str(&format!("ntime : {}\n", less.nt + 1));
    out.push_str(&format!("ndim1 : {}\n", less.size1));
    out.push_str(&format!("ndim2 : {}\n", less.size2));
    out.push_str("data  : \n");
    let square = less.size1 == less.size2;
    for i in 0..=less.nt {
        for j in 0..=less.nt {
            out.push_str(&format!(
                "index :{} {} \n",
                fmt_i4(j as i64 + 1),
                fmt_i4(i as i64 + 1)
            ));
            if j <= i || square {
                let blk = less_block_value(less, j as i64, i as i64);
                write_element_lines(out, &blk, less.size1, less.size2);
            } else {
                let zeros = vec![Complex::ZERO; less.size1 * less.size2];
                write_element_lines(out, &zeros, less.size1, less.size2);
            }
        }
    }
}

/// Serialize a `ContourGreen`.
pub(super) fn green_to_string(g: &ContourGreen) -> String {
    let mut out = String::new();
    out.push_str("# Standard Contour-Ordered Green's Function:\n");
    out.push_str(&format!("sign  : {}\n", g.sign.as_i64()));
    out.push('\n');
    write_mat_section(&mut out, &g.mat);
    out.push('\n');
    write_ret_section(&mut out, &g.ret);
    out.push('\n');
    write_lmix_section(&mut out, &g.lmix);
    out.push('\n');
    write_less_section(&mut out, &g.less);
    out.push('\n');
    out
}

/// Serialize a `GreenTimeStep`.
fn timestep_to_string(f: &GreenTimeStep) -> String {
    let mut out = String::new();
    out.push_str("# Standard Contour-Ordered Green's Function:\n");
    out.push_str(&format!("sign  : {}\n", f.sign.as_i64()));
    out.push_str(&format!("tstp  : {}\n", f.tstp));
    out.push('\n');
    write_mat_section(&mut out, &f.mat);
    out.push('\n');
    write_ret_section(&mut out, &f.ret);
    out.push('\n');
    write_lmix_section(&mut out, &f.lmix);
    out.push('\n');
    write_less_section(&mut out, &f.less);
    out.push('\n');
    out
}

/// Serialize a `TimeFunction`: the Matsubara slot is the last block
/// (`index = nt + 2`).
fn time_function_to_string(cf: &TimeFunction) -> String {
    let mut out = String::new();
    out.push_str("# Contour-Based Function\n");
    out.push_str(&format!("ntime : {}\n", cf.nt + 1));
    out.push_str(&format!("ndim1 : {}\n", cf.size1));
    out.push_str(&format!("ndim2 : {}\n", cf.size2));
    out.push_str("data  : \n");
    for i in 0..(cf.nt + 2) {
        out.push_str(&format!("index :{} \n", fmt_i4(i as i64 + 1)));
        let tstp = if i <= cf.nt { i as i64 } else { MATSUBARA };
        write_element_lines(&mut out, cf.block(tstp), cf.size1, cf.size2);
    }
    out
}

/// Serialize a `Contour`; the file keeps the point-count convention.
fn contour_to_string(c: &Contour) -> String {
    format!(
        "# Kadanoff-Baym Contour\nntime : {}\nntau  : {}\nndim1 : {}\nndim2 : {}\ntmax  : {}\nbeta  : {}\ndt    : {}\ndtau  : {}\n",
        c.nt + 1,
        c.ntau + 1,
        c.size1,
        c.size2,
        c.tmax(),
        c.beta,
        c.dt(),
        c.dtau
    )
}

// --- readers ---

/// Read the `mat` section: the parameters and all blocks.
fn read_mat_section(ls: &mut Lines) -> Result<MatComp, IoError> {
    ls.skip_comment()?;
    ls.kv()?; // type
    let ntau = (ls.kv_i64()? - 1) as usize;
    let s1 = ls.kv_i64()? as usize;
    let s2 = ls.kv_i64()? as usize;
    ls.skip_any()?; // "data  : " marker
    let mut mat = MatComp::new(ntau, s1, s2, Complex::ZERO);
    for i in 0..=ntau {
        let blk = ls.block(s1, s2)?;
        mat.block_mut(i).copy_from_slice(&blk);
    }
    Ok(mat)
}

/// Read the `ret` section: the full time square, only the stored triangle
/// is kept.
fn read_ret_section(ls: &mut Lines) -> Result<RetComp, IoError> {
    ls.skip_comment()?;
    ls.kv()?; // type
    let nt = (ls.kv_i64()? - 1) as usize;
    let s1 = ls.kv_i64()? as usize;
    let s2 = ls.kv_i64()? as usize;
    ls.skip_any()?; // "data  : " marker
    let mut ret = RetComp::new(nt, s1, s2, Complex::ZERO);
    // Full square; only the stored triangle is kept.
    for i in 0..=nt {
        for j in 0..=nt {
            let blk = ls.block(s1, s2)?;
            if j >= i {
                let k = ret.idx(j as i64, i as i64);
                ret.block_mut(k).copy_from_slice(&blk);
            }
        }
    }
    Ok(ret)
}

/// Read the `lmix` section: the parameters and all blocks.
fn read_lmix_section(ls: &mut Lines) -> Result<LmixComp, IoError> {
    ls.skip_comment()?;
    ls.kv()?; // type
    let nt = (ls.kv_i64()? - 1) as usize;
    let ntau = (ls.kv_i64()? - 1) as usize;
    let s1 = ls.kv_i64()? as usize;
    let s2 = ls.kv_i64()? as usize;
    ls.skip_any()?; // "data  : " marker
    let mut lmix = LmixComp::new(nt, ntau, s1, s2, Complex::ZERO);
    for i in 0..=ntau {
        for j in 0..=nt {
            let blk = ls.block(s1, s2)?;
            let k = lmix.idx(j as i64, i as i64);
            lmix.block_mut(k).copy_from_slice(&blk);
        }
    }
    Ok(lmix)
}

/// Read the `less` section: the full time square, only the stored triangle
/// is kept.
fn read_less_section(ls: &mut Lines) -> Result<LessComp, IoError> {
    ls.skip_comment()?;
    ls.kv()?; // type
    let nt = (ls.kv_i64()? - 1) as usize;
    let s1 = ls.kv_i64()? as usize;
    let s2 = ls.kv_i64()? as usize;
    ls.skip_any()?; // "data  : " marker
    let mut less = LessComp::new(nt, s1, s2, Complex::ZERO);
    for i in 0..=nt {
        for j in 0..=nt {
            let blk = ls.block(s1, s2)?;
            if j <= i {
                let k = less.idx(j as i64, i as i64);
                less.block_mut(k).copy_from_slice(&blk);
            }
        }
    }
    Ok(less)
}

/// Parse a `ContourGreen`.
pub(super) fn green_from_str(text: &str) -> Result<ContourGreen, IoError> {
    let mut ls = Lines::new(text);
    ls.skip_comment()?;
    let sign = Sign::from_i64(ls.kv_i64()?);
    ls.skip_blank()?;
    let mat = read_mat_section(&mut ls)?;
    ls.skip_blank()?;
    let ret = read_ret_section(&mut ls)?;
    ls.skip_blank()?;
    let lmix = read_lmix_section(&mut ls)?;
    ls.skip_blank()?;
    let less = read_less_section(&mut ls)?;
    Ok(ContourGreen {
        sign,
        nt: ret.nt,
        ntau: mat.ntau,
        size1: mat.size1,
        size2: mat.size2,
        mat,
        ret,
        lmix,
        less,
    })
}

/// Parse a `GreenTimeStep`.
fn timestep_from_str(text: &str) -> Result<GreenTimeStep, IoError> {
    let mut ls = Lines::new(text);
    ls.skip_comment()?;
    let sign = Sign::from_i64(ls.kv_i64()?);
    let tstp = ls.kv_i64()? as usize;
    ls.skip_blank()?;
    let mat = read_mat_section(&mut ls)?;
    ls.skip_blank()?;
    let ret = read_ret_section(&mut ls)?;
    ls.skip_blank()?;
    let lmix = read_lmix_section(&mut ls)?;
    ls.skip_blank()?;
    let less = read_less_section(&mut ls)?;
    Ok(GreenTimeStep {
        sign,
        tstp,
        ntau: mat.ntau,
        size1: mat.size1,
        size2: mat.size2,
        mat,
        ret,
        lmix,
        less,
    })
}

/// Parse a `TimeFunction`.
fn time_function_from_str(text: &str) -> Result<TimeFunction, IoError> {
    let mut ls = Lines::new(text);
    ls.skip_comment()?;
    let ntime = ls.kv_i64()?;
    let size1 = ls.kv_i64()? as usize;
    let size2 = ls.kv_i64()? as usize;
    ls.skip_any()?; // "data  : " marker
    let nt = (ntime - 1) as usize;
    let mut cf = TimeFunction::new(nt, size1, size2, Complex::ZERO);
    for i in 0..(nt + 2) {
        let blk = ls.block(size1, size2)?;
        let tstp = if i <= nt { i as i64 } else { MATSUBARA };
        cf.block_mut(tstp).copy_from_slice(&blk);
    }
    Ok(cf)
}

/// Parse a `Contour` (file keeps the point-count convention).
fn contour_from_str(text: &str) -> Result<Contour, IoError> {
    let mut ls = Lines::new(text);
    ls.skip_comment()?;
    let ntime = ls.kv_i64()?;
    let ntau = ls.kv_i64()?;
    let size1 = ls.kv_i64()?;
    let size2 = ls.kv_i64()?;
    let tmax = ls.kv_f64()?;
    let beta = ls.kv_f64()?;
    let _dt = ls.kv_f64()?;
    let _dtau = ls.kv_f64()?;
    Ok(Contour::new(ntime - 1, ntau - 1, size1, size2, tmax, beta))
}

/// Read the full text but overwrite only the Matsubara component and
/// the independent real-time domain through `tstp` of `g`.
pub fn green_partial_from_str(text: &str, g: &mut ContourGreen, tstp: i64) -> Result<(), IoError> {
    let src = green_from_str(text)?;
    assert!(src.is_compatible(g), "green_partial: incompatible greens");
    assert!((0..=g.nt as i64).contains(&tstp));
    g.mat.memcpy_from(&src.mat);
    for n in 0..=tstp {
        for j in 0..=n {
            let k = g.ret.idx(n, j);
            g.ret.block_mut(k).copy_from_slice(src.ret.block(k));
        }
        for i in 0..=n {
            let k = g.less.idx(i, n);
            g.less.block_mut(k).copy_from_slice(src.less.block(k));
        }
        for m in 0..=(g.ntau as i64) {
            let k = g.lmix.idx(n, m);
            g.lmix.block_mut(k).copy_from_slice(src.lmix.block(k));
        }
    }
    Ok(())
}

// --- file wrappers ---

/// Read a contour from the file `path`.
pub fn read_contour(path: &str) -> Result<Contour, IoError> {
    let text = fs::read_to_string(path).map_err(|e| IoError {
        line: 0,
        msg: format!("cannot read {path}: {e}"),
    })?;
    contour_from_str(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small Green's function with distinct elements in every stored block.
    fn demo_green() -> ContourGreen {
        // all values are exactly representable with 12 decimals (the
        // writer format), so round trips are byte- and value-exact
        let c = Contour::new(3, 4, 2, 2, 1.0, 2.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut v = 1.0;
        for n in 0..=4 {
            g.set_mat(n, 0, 0, Complex::new(v, -v / 2.0));
            v += 1.0;
        }
        for i in 0..=3 {
            for j in 0..=i {
                g.set_ret(i, j, 1, 0, Complex::new(i as f64, j as f64));
                g.set_less(j, i, 0, 1, Complex::new(-(i as f64), j as f64 * 0.25));
            }
        }
        for t in 0..=3 {
            for m in 0..=4 {
                g.set_lmix(t, m, 1, 1, Complex::new(t as f64, m as f64));
            }
        }
        g
    }

    /// A written Green's function reads back exactly.
    #[test]
    fn green_round_trip_exact() {
        let g = demo_green();
        let text = green_to_string(&g);
        let back = green_from_str(&text).expect("parse");
        assert!(back.equal(&g));
        // byte-identical rewrite
        assert_eq!(green_to_string(&back), text);
    }

    /// A block written through the hermiticity fallback reads back into the
    /// stored triangle.
    #[test]
    fn hermiticity_reconstruction_survives_round_trip() {
        let mut g = demo_green();
        // upper-triangle ret values are reconstructed on write and
        // discarded on read; the stored data still round-trips
        g.set_ret(2, 0, 0, 0, Complex::new(0.25, 0.5));
        let text = green_to_string(&g);
        let back = green_from_str(&text).unwrap();
        assert!(back.equal(&g));
        // the file carries the full square; the mirror blocks hold
        // -[G^R(t', t)]^dagger (1-based indices)
        let lines: Vec<&str> = text.lines().collect();
        let block = |header: &str| -> Vec<f64> {
            let at = lines.iter().position(|l| l.contains(header)).unwrap();
            lines[at + 1..at + 5]
                .iter()
                .flat_map(|l| l.split_whitespace().skip(2))
                .map(|x| x.parse::<f64>().unwrap())
                .collect()
        };
        // G^R(2, 1) = [[0, 0], [1, 0]] and G^R(3, 1) has (0.25, 0.5) at
        // (1, 1); element order (1,1), (2,1), (1,2), (2,2)
        assert_eq!(
            block("index :   1    2 "),
            vec![0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            block("index :   1    3 "),
            vec![-0.25, 0.5, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0]
        );
    }

    /// A single-time function round-trips, including the Matsubara slot.
    #[test]
    fn time_function_round_trip_with_matsubara_slot() {
        let mut cf = TimeFunction::new(2, 2, 1, Complex::ZERO);
        cf.set(0, 0, 0, Complex::new(1.0, 1.0));
        cf.set(2, 1, 0, Complex::new(2.0, -1.0));
        cf.set(MATSUBARA, 0, 0, Complex::new(9.0, 0.5));
        let text = time_function_to_string(&cf);
        let back = time_function_from_str(&text).unwrap();
        assert_eq!(back.get(0, 0, 0), Complex::new(1.0, 1.0));
        assert_eq!(back.get(2, 1, 0), Complex::new(2.0, -1.0));
        assert_eq!(back.get(MATSUBARA, 0, 0), Complex::new(9.0, 0.5));
        assert_eq!(time_function_to_string(&back), text);
    }

    /// A contour round-trips; the file carries the numbers of points.
    #[test]
    fn contour_round_trip_and_index_translation() {
        let c = Contour::new(10, 20, 2, 3, 5.0, 8.0);
        let text = contour_to_string(&c);
        // the file stores the point-count convention
        assert!(text.contains("ntime : 11"));
        assert!(text.contains("ntau  : 21"));
        let back = contour_from_str(&text).unwrap();
        assert_eq!(back, c);
    }

    /// A single-time-step object round-trips exactly.
    #[test]
    fn timestep_round_trip() {
        let c = Contour::new(3, 4, 1, 1, 1.0, 1.0);
        let mut f = GreenTimeStep::new(&c, 2, Sign::Bose, Complex::ZERO);
        f.set_ret(2, 1, 0, 0, Complex::new(3.0, 0.0));
        f.set_less(0, 2, 0, 0, Complex::new(-1.0, 0.5));
        let text = timestep_to_string(&f);
        let back = timestep_from_str(&text).unwrap();
        assert_eq!(back.tstp, 2);
        assert_eq!(back.sign, Sign::Bose);
        assert!(back.equal(&f));
    }

    /// A partial read overwrites only its domain and leaves the other
    /// components.
    #[test]
    fn partial_read_overwrites_domain_only() {
        let mut g = demo_green();
        // junk everywhere, so every overwritten and every spared block is
        // told apart from the clean values
        let junk = Complex::new(77.0, -77.0);
        for m in 0..=4 {
            g.mat_raw_block_mut(m).fill(junk);
        }
        for n in 0..=3 {
            for j in 0..=n {
                g.ret_raw_block_mut(n, j).fill(junk);
            }
            for i in 0..=n {
                g.less_raw_block_mut(i, n).fill(junk);
            }
            for m in 0..=4 {
                g.lmix_raw_block_mut(n, m).fill(junk);
            }
        }
        let clean = demo_green();
        let text = green_to_string(&clean);
        green_partial_from_str(&text, &mut g, 1).unwrap();
        // the Matsubara component and the rows <= 1 were overwritten
        assert!(g.mat.equal(&clean.mat));
        for n in 0..=1 {
            for j in 0..=n {
                assert_eq!(
                    g.ret_raw_block(n, j),
                    clean.ret_raw_block(n, j),
                    "ret ({n}, {j})"
                );
            }
            for i in 0..=n {
                assert_eq!(
                    g.less_raw_block(i, n),
                    clean.less_raw_block(i, n),
                    "less ({i}, {n})"
                );
            }
            for m in 0..=4 {
                assert_eq!(
                    g.lmix_raw_block(n, m),
                    clean.lmix_raw_block(n, m),
                    "lmix ({n}, {m})"
                );
            }
        }
        // the rows beyond tstp = 1 keep the junk
        for n in 2..=3 {
            for j in 0..=n {
                assert!(
                    g.ret_raw_block(n, j).iter().all(|z| *z == junk),
                    "ret ({n}, {j})"
                );
            }
            for i in 0..=n {
                assert!(
                    g.less_raw_block(i, n).iter().all(|z| *z == junk),
                    "less ({i}, {n})"
                );
            }
            for m in 0..=4 {
                assert!(
                    g.lmix_raw_block(n, m).iter().all(|z| *z == junk),
                    "lmix ({n}, {m})"
                );
            }
        }
    }

    /// Element lines without an imaginary part are accepted.
    #[test]
    fn real_valued_lines_are_accepted() {
        // Real-valued lines have 3 tokens; accept them (im = 0)
        let text = "# Contour-Based Function\nntime : 1\nndim1 : 1\nndim2 : 1\ndata  : \nindex :   1 \n   1    1     1.500000000000\nindex :   2 \n   1    1     2.500000000000\n";
        let cf = time_function_from_str(text).unwrap();
        assert_eq!(cf.get(0, 0, 0), Complex::new(1.5, 0.0));
        assert_eq!(cf.get(MATSUBARA, 0, 0), Complex::new(2.5, 0.0));
    }

    /// Corrupted input reports the line number and the cause.
    #[test]
    fn bad_input_reports_line_numbers() {
        // (text, line, message)
        let long = "# Kadanoff-Baym Contour\nntime : 3\nntau  : 4\nndim1 : 2\nndim2 : 2\ntmax  : 1.0\nbeta  : warm\n";
        for (text, line, msg) in [
            (
                "# Kadanoff-Baym Contour\nntime : X\n",
                2,
                "bad integer value",
            ),
            (long, 7, "bad float value"),
            (
                "# Kadanoff-Baym Contour\nntime : 3\n",
                3,
                "unexpected end of file",
            ),
        ] {
            assert_eq!(
                contour_from_str(text).unwrap_err(),
                IoError {
                    line,
                    msg: msg.into()
                },
                "{text:?}"
            );
        }
    }
}
