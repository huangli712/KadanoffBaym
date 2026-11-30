//
// Project : SuDi (苏堤)
// File    : src/linalg/lu.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : LU factorization with partial pivoting (solve/inverse)
//

use crate::complex::Complex;
use crate::linalg::DenseMat;

/// In-place LU factorization with partial (row) pivoting. `a` is
/// overwritten with the compact L\U storage; the returned vector is the
/// pivot table (`piv[k]` = row swapped with row `k` at step `k`).
///
/// # Panics
/// Panics on an exactly singular matrix (programming error).
pub(crate) fn lu_factor(a: &mut DenseMat) -> Vec<usize> {
    let mut piv = Vec::with_capacity(a.size());
    lu_factor_into(a, &mut piv);
    piv
}

/// In-place LU factorization into a reused pivot buffer; `a` is overwritten
/// with the compact L\U storage.
pub(crate) fn lu_factor_into(a: &mut DenseMat, piv: &mut Vec<usize>) {
    let n = a.size();
    piv.clear();
    piv.reserve(n);
    for k in 0..n {
        // Pivot: largest |a[i][k]| in column k, rows i >= k.
        let mut p = k;
        let mut pmax = a.get(k, k).abs();
        for i in (k + 1)..n {
            let v = a.get(i, k).abs();
            if v > pmax {
                pmax = v;
                p = i;
            }
        }
        piv.push(p);
        assert!(pmax > 0.0, "lu_factor: singular matrix at step {k}");
        if p != k {
            for j in 0..n {
                let tmp = a.get(k, j);
                a.set(k, j, a.get(p, j));
                a.set(p, j, tmp);
            }
        }
        for i in (k + 1)..n {
            let l = a.get(i, k) / a.get(k, k);
            a.set(i, k, l);
            for j in (k + 1)..n {
                let v = a.get(i, j) - l * a.get(k, j);
                a.set(i, j, v);
            }
        }
    }
}

/// Solve `A x = b` given the factorization `lu` (L\U storage) and its
/// pivot table; the solution is returned.
pub(crate) fn lu_solve(lu: &DenseMat, piv: &[usize], b: &[Complex]) -> Vec<Complex> {
    let n = lu.size();
    assert_eq!(b.len(), n, "lu_solve: rhs length mismatch");
    let mut x: Vec<Complex> = b.to_vec();
    apply_piv(&mut x, piv);
    // Forward substitution (L has unit diagonal).
    for i in 0..n {
        let mut s = x[i];
        for (j, xj) in x.iter().enumerate().take(i) {
            s -= lu.get(i, j) * *xj;
        }
        x[i] = s;
    }
    // Backward substitution.
    for i in (0..n).rev() {
        let mut s = x[i];
        for (j, xj) in x.iter().enumerate().skip(i + 1) {
            s -= lu.get(i, j) * *xj;
        }
        x[i] = s / lu.get(i, i);
    }
    x
}

/// Solve `A X = B` with a matrix right-hand side (column-wise; `b` may
/// be rectangular `n x m`).
pub(crate) fn lu_solve_mat(lu: &DenseMat, piv: &[usize], b: &DenseMat) -> DenseMat {
    let mut out = DenseMat::zeros_shape(lu.size(), b.ncols());
    let mut col = Vec::new();
    lu_solve_mat_into(lu, piv, b, &mut out, &mut col);
    out
}

/// `lu_solve_mat` into a reused `out`; `col` is the scratch that holds
/// the current right-hand-side column.
pub(crate) fn lu_solve_mat_into(
    lu: &DenseMat,
    piv: &[usize],
    b: &DenseMat,
    out: &mut DenseMat,
    col: &mut Vec<Complex>,
) {
    let n = lu.size();
    assert_eq!(b.nrows(), n, "lu_solve_mat: rhs size mismatch");
    let m = b.ncols();
    col.clear();
    col.resize(n, Complex::ZERO);
    for j in 0..m {
        for (ci, c) in col.iter_mut().enumerate() {
            *c = b.get(ci, j);
        }
        let mut sol = lu_solve(lu, piv, col);
        for (i, v) in sol.drain(..).enumerate() {
            out.set(i, j, v);
        }
    }
}

/// Matrix inverse via LU.
///
/// `a` is the matrix to invert.
pub fn mat_inv(a: &DenseMat) -> DenseMat {
    let mut lu = a.clone();
    let piv = lu_factor(&mut lu);
    lu_solve_mat(&lu, &piv, &DenseMat::identity(a.size()))
}

/// Apply the pivot table to a right-hand-side vector (in place):
/// performs the same row interchanges the factorization did.
fn apply_piv(b: &mut [Complex], piv: &[usize]) {
    for (k, &p) in piv.iter().enumerate() {
        if p != k {
            b.swap(k, p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic, moderately conditioned complex matrix with the real
    /// part `1/(i+j+1)` and the imaginary part `1/(i+j+2)` of entry `(i, j)`.
    fn complex_hilbert_like(n: usize) -> DenseMat {
        let mut m = DenseMat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let re = 1.0 / ((i + j + 1) as f64);
                let im = 1.0 / ((i + j + 2) as f64);
                m.set(i, j, Complex::new(re, im));
            }
        }
        m
    }

    /// Well-conditioned variant `I + H` for tight residual tests.
    fn hilbert_plus_identity(n: usize) -> DenseMat {
        let mut m = complex_hilbert_like(n);
        for i in 0..n {
            *m.get_mut(i, i) += Complex::ONE;
        }
        m
    }

    /// The inverse of the ill-conditioned 3 x 3 Hilbert matrix is recovered
    /// to a relative error below 1e-10.
    #[test]
    fn hilbert3_relative_error() {
        // Classic ill-conditioned Hilbert 3x3: the inverse entries are
        // exact integers; every entry is recovered relatively to 1e-10
        let mut h = DenseMat::zeros(3);
        for i in 0..3 {
            for j in 0..3 {
                h.set(i, j, Complex::new(1.0 / ((i + j + 1) as f64), 0.0));
            }
        }
        let inv = mat_inv(&h);
        let want = [
            [9.0, -36.0, 30.0],
            [-36.0, 192.0, -180.0],
            [30.0, -180.0, 180.0],
        ];
        for (i, row) in want.iter().enumerate() {
            for (j, w) in row.iter().enumerate() {
                let got = inv.get(i, j);
                let err = (got - Complex::new(*w, 0.0)).abs() / w.abs();
                assert!(err < 1e-10, "({i}, {j}): {got} vs {w}");
            }
        }
    }

    /// `A * A^-1` is the identity for a well-conditioned matrix.
    #[test]
    fn inverse_roundtrip() {
        let a = hilbert_plus_identity(5);
        let inv = mat_inv(&a);
        let id = a.mat_mul(&inv);
        for i in 0..5 {
            for j in 0..5 {
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                assert!(
                    (id.get(i, j) - want).abs() < 1e-12,
                    "A*A^-1[{i}][{j}] = {:?}",
                    id.get(i, j)
                );
            }
        }
    }

    /// The solve residual is below 1e-13 for the sizes 1 to 8.
    #[test]
    fn solve_residual_small_dimensions() {
        for n in 1..=8 {
            let a = hilbert_plus_identity(n);
            let b: Vec<Complex> = (0..n).map(|i| Complex::new(i as f64 + 1.0, 0.5)).collect();
            let mut lu = a.clone();
            let piv = lu_factor(&mut lu);
            let x = lu_solve(&lu, &piv, &b);
            // Residual ||Ax - b|| / ||b||
            let mut ax = vec![Complex::ZERO; n];
            for (i, axi) in ax.iter_mut().enumerate() {
                for (j, xj) in x.iter().enumerate() {
                    *axi += a.get(i, j) * *xj;
                }
            }
            let bn: f64 = b.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
            let rn: f64 = ax
                .iter()
                .zip(&b)
                .map(|(u, v)| (*u - *v).abs_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(rn / bn < 1e-13, "n={n}: residual {rn}/{bn}");
        }
    }

    /// The matrix right-hand-side solve equals the column-wise vector solves.
    #[test]
    fn solve_mat_matches_solve() {
        let a = complex_hilbert_like(4);
        let mut lu = a.clone();
        let piv = lu_factor(&mut lu);
        // distinct, non-zero right-hand side columns
        let mut b = DenseMat::zeros(4);
        for i in 0..4 {
            for j in 0..4 {
                b.set(
                    i,
                    j,
                    Complex::new(i as f64 + 0.5 * j as f64, 1.0 + j as f64),
                );
            }
        }
        let x = lu_solve_mat(&lu, &piv, &b);
        // A X = B for every column
        let ax = a.mat_mul(&x);
        for i in 0..4 {
            for j in 0..4 {
                assert!((ax.get(i, j) - b.get(i, j)).abs() < 1e-10, "({i}, {j})");
            }
        }
        // and column 2 equals the vector solve of that column
        let col: Vec<Complex> = (0..4).map(|i| b.get(i, 2)).collect();
        let x2 = lu_solve(&lu, &piv, &col);
        for (i, x2i) in x2.iter().enumerate() {
            assert!((x.get(i, 2) - *x2i).abs() < 1e-14, "row {i}");
        }
    }

    /// A singular matrix is rejected by the factorization.
    #[test]
    #[should_panic(expected = "singular")]
    fn rejects_singular_matrix() {
        let mut s = DenseMat::zeros(2);
        s.set(0, 0, Complex::new(1.0, 0.0));
        // row 1 left zero -> singular
        lu_factor(&mut s);
    }
}
