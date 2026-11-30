//
// Project : SuDi (苏堤)
// File    : src/storage/submatrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : selection of orbital rows and columns of a contour object into a
//           new one, and its write-back
//

use crate::complex::Complex;
use crate::types::{Contour, ContourGreen};

use crate::storage::elemcpy::elemcpy_green_map;

/// Build a new contour object with the selected orbital rows and columns of
/// `g`: in every component `out[k, l] = g[rows[k], cols[l]]`.
pub fn submatrix(g: &ContourGreen, rows: &[i64], cols: &[i64]) -> ContourGreen {
    // The green container keeps no contour metadata (tmax/beta); only the
    // grid sizes are read back by `ContourGreen::new`, so placeholders do.
    let c = Contour::new(
        g.nt as i64,
        g.ntau as i64,
        rows.len() as i64,
        cols.len() as i64,
        1.0,
        1.0,
    );
    let mut out = ContourGreen::new(&c, g.sign, Complex::ZERO);
    let mut rows1 = Vec::with_capacity(rows.len() * cols.len());
    let mut cols1 = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        for &cl in cols {
            rows1.push(r);
            cols1.push(cl);
        }
    }
    let mut rows2 = Vec::with_capacity(rows.len() * cols.len());
    let mut cols2 = Vec::with_capacity(rows.len() * cols.len());
    for r in 0..rows.len() as i64 {
        for cl in 0..cols.len() as i64 {
            rows2.push(r);
            cols2.push(cl);
        }
    }
    elemcpy_green_map(&rows1, &cols1, g, &rows2, &cols2, &mut out);
    out
}

/// Write the orbital rows `rows` and the columns `cols` of `x` into `g`: in
/// every component `g[rows[k], cols[l]] = x[k, l]`. `x` must have `rows.len()`
/// rows and `cols.len()` columns.
pub fn set_submatrix(g: &mut ContourGreen, rows: &[i64], cols: &[i64], x: &ContourGreen) {
    assert_eq!(x.size1, rows.len(), "row count mismatch");
    assert_eq!(x.size2, cols.len(), "col count mismatch");
    // dst index maps enumerate the cross product rows x cols
    let mut rows2 = Vec::with_capacity(rows.len() * cols.len());
    let mut cols2 = Vec::with_capacity(rows.len() * cols.len());
    let mut rows1 = Vec::with_capacity(rows.len() * cols.len());
    let mut cols1 = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        for &c in cols {
            rows2.push(r);
            cols2.push(c);
        }
    }
    for r in 0..rows.len() as i64 {
        for c in 0..cols.len() as i64 {
            rows1.push(r);
            cols1.push(c);
        }
    }
    elemcpy_green_map(&rows1, &cols1, x, &rows2, &cols2, g);
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::Sign;

    /// A deterministically filled 2 x 2 source object and an empty target.
    fn two_greens() -> (ContourGreen, ContourGreen) {
        let c = Contour::new(2, 2, 2, 2, 1.0, 1.0);
        let mut src = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // deterministic fill: value = component tag + 10*i + j etc.
        for n in 0..=2 {
            src.set_mat(n, 0, 0, Complex::new(n as f64 + 100.0, 0.0));
            src.set_mat(n, 1, 1, Complex::new(n as f64 + 101.0, 0.0));
        }
        for tstp in 0..=2 {
            for j in 0..=tstp {
                let v = Complex::new(10.0 * tstp as f64 + j as f64, 0.5);
                src.set_ret(tstp, j, 0, 0, v);
                src.set_less(j, tstp, 0, 0, v);
            }
            for n in 0..=2 {
                src.set_lmix(
                    tstp,
                    n,
                    0,
                    0,
                    Complex::new(1000.0 + 10.0 * tstp as f64 + n as f64, 0.0),
                );
            }
        }
        let dst = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        (src, dst)
    }

    /// A 1 x 2 selection is extracted and written back with reversed columns;
    /// the other orbital keeps its values.
    #[test]
    fn submatrix_selection() {
        let (mut src, _) = two_greens();
        // additionally fill the (1,0) and (1,1) elements so that both
        // columns of the selection are visible
        for n in 0..=2 {
            src.set_mat(n, 1, 0, Complex::new(-(n as f64), 0.0));
            src.set_lmix(n, n, 1, 0, Complex::new(-(1000.0 + n as f64), 0.0));
            src.set_lmix(n, n, 1, 1, Complex::new(2000.0 + n as f64, 0.0));
        }
        for tstp in 0..=2 {
            for j in 0..=tstp {
                let v = Complex::new(-(10.0 * tstp as f64 + j as f64), -0.5);
                let w = Complex::new(20.0 * tstp as f64 + j as f64, 0.25);
                src.set_ret(tstp, j, 1, 0, v);
                src.set_ret(tstp, j, 1, 1, w);
                src.set_less(j, tstp, 1, 0, v);
                src.set_less(j, tstp, 1, 1, w);
            }
        }
        // row 0 of the selection is orbital 1, its columns are the
        // orbitals 0 and 1 in this order
        let sub = submatrix(&src, &[1], &[0, 1]);
        assert_eq!((sub.size1, sub.size2), (1, 2));
        assert_eq!(sub.get_mat(2, 0, 0), Complex::new(-2.0, 0.0));
        assert_eq!(sub.get_mat(2, 0, 1), Complex::new(103.0, 0.0));
        assert_eq!(sub.get_ret(2, 1, 0, 0), Complex::new(-21.0, -0.5));
        assert_eq!(sub.get_ret(2, 1, 0, 1), Complex::new(41.0, 0.25));
        assert_eq!(sub.get_less(1, 2, 0, 0), Complex::new(-21.0, -0.5));
        assert_eq!(sub.get_less(1, 2, 0, 1), Complex::new(41.0, 0.25));
        assert_eq!(sub.get_lmix(2, 2, 0, 0), Complex::new(-1002.0, 0.0));
        assert_eq!(sub.get_lmix(2, 2, 0, 1), Complex::new(2002.0, 0.0));
        // set_submatrix into a pre-filled object with the columns reversed
        let sentinel = Complex::new(7.0, -7.0);
        let mut back =
            ContourGreen::new(&Contour::new(2, 2, 2, 2, 1.0, 1.0), Sign::Fermi, sentinel);
        set_submatrix(&mut back, &[1], &[1, 0], &sub);
        assert_eq!(back.get_mat(2, 1, 1), Complex::new(-2.0, 0.0));
        assert_eq!(back.get_mat(2, 1, 0), Complex::new(103.0, 0.0));
        assert_eq!(back.get_ret(2, 1, 1, 1), Complex::new(-21.0, -0.5));
        assert_eq!(back.get_ret(2, 1, 1, 0), Complex::new(41.0, 0.25));
        assert_eq!(back.get_less(1, 2, 1, 1), Complex::new(-21.0, -0.5));
        assert_eq!(back.get_less(1, 2, 1, 0), Complex::new(41.0, 0.25));
        assert_eq!(back.get_lmix(2, 2, 1, 1), Complex::new(-1002.0, 0.0));
        assert_eq!(back.get_lmix(2, 2, 1, 0), Complex::new(2002.0, 0.0));
        // the other orbital keeps the sentinel everywhere
        for z in [
            back.get_mat(2, 0, 0),
            back.get_ret(2, 1, 0, 0),
            back.get_less(1, 2, 0, 0),
            back.get_lmix(2, 2, 0, 0),
        ] {
            assert_eq!(z, sentinel);
        }
    }
}
