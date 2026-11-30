//
// Project : SuDi (苏堤)
// File    : src/linalg/mat.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dense complex matrix type: storage, constructors, element
//           access, products, adjoint and norms
//

use crate::complex::Complex;

/// Adjoint switch for matrix multiplications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adjoint {
    /// Use the matrix as it is.
    No,

    /// Use the adjoint (conjugate transpose) of the matrix.
    Yes,
}

/// Small dense complex matrix, row-major `Vec<Complex>`. Rectangular shapes
/// are supported; orbital blocks are square (`size()` asserts this).
#[derive(Clone, PartialEq, Debug)]
pub struct DenseMat {
    /// Number of rows.
    rows: usize,

    /// Number of columns.
    cols: usize,

    /// Row-major storage of `rows * cols` elements.
    pub(crate) data: Vec<Complex>,
}

impl DenseMat {
    /// Raw row-major element slice.
    #[inline]
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// Mutable raw row-major element slice.
    #[inline]
    pub fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// Zero **square** matrix.
    ///
    /// `size` is the matrix size (rows = columns).
    pub fn zeros(size: usize) -> DenseMat {
        DenseMat::zeros_shape(size, size)
    }

    /// Zero matrix of the given shape (row-major).
    ///
    /// `rows` is the number of rows and `cols` the number of columns.
    pub fn zeros_shape(rows: usize, cols: usize) -> DenseMat {
        assert!(
            rows >= 1 && cols >= 1,
            "DenseMat shape must be >= 1, got {rows}x{cols}"
        );
        DenseMat {
            rows,
            cols,
            data: vec![Complex::ZERO; rows * cols],
        }
    }

    /// Identity matrix of the given size.
    pub fn identity(size: usize) -> DenseMat {
        let mut m = DenseMat::zeros(size);
        for i in 0..size {
            m.data[i * (size + 1)] = Complex::ONE;
        }
        m
    }

    /// Construct from a row-major vector (`rows * cols` elements).
    ///
    /// `data` holds the row-major elements.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<Complex>) -> DenseMat {
        assert_eq!(
            data.len(),
            rows * cols,
            "DenseMat::from_vec length mismatch"
        );
        DenseMat { rows, cols, data }
    }

    /// Construct from a row-major slice (`rows * cols` elements).
    ///
    /// `data` holds the row-major elements.
    pub fn from_slice(rows: usize, cols: usize, data: &[Complex]) -> DenseMat {
        assert_eq!(
            data.len(),
            rows * cols,
            "DenseMat::from_slice length mismatch"
        );
        DenseMat {
            rows,
            cols,
            data: data.to_vec(),
        }
    }

    /// Construct from rows (all rows share the same length).
    pub fn from_rows(rows: &[Vec<Complex>]) -> DenseMat {
        let nr = rows.len();
        assert!(nr >= 1, "DenseMat needs at least one row");
        let nc = rows[0].len();
        assert!(nc >= 1, "DenseMat needs at least one column");
        let mut data = Vec::with_capacity(nr * nc);
        for r in rows {
            assert_eq!(r.len(), nc, "DenseMat::from_rows ragged input");
            data.extend_from_slice(r);
        }
        DenseMat {
            rows: nr,
            cols: nc,
            data,
        }
    }

    /// Number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Dimension of a square matrix (asserts squareness).
    #[inline]
    pub fn size(&self) -> usize {
        assert_eq!(self.rows, self.cols, "DenseMat::size on non-square matrix");
        self.rows
    }

    /// Number of stored elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether no element is stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Element access `(i, j)` (0-based, row-major).
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> Complex {
        self.data[i * self.cols + j]
    }

    /// Mutable element access `(i, j)`.
    #[inline]
    pub fn get_mut(&mut self, i: usize, j: usize) -> &mut Complex {
        &mut self.data[i * self.cols + j]
    }

    /// Set element `(i, j)`.
    ///
    /// `v` is the new element value.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: Complex) {
        self.data[i * self.cols + j] = v;
    }

    /// Borrow row `i` as a slice.
    #[inline]
    pub fn row(&self, i: usize) -> &[Complex] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Overwrite all elements from `src` (shapes must match).
    pub(crate) fn set_from(&mut self, src: &DenseMat) {
        assert_eq!(
            (self.rows, self.cols),
            (src.rows, src.cols),
            "DenseMat::set_from shape mismatch"
        );
        self.data.copy_from_slice(&src.data);
    }

    /// Fill with zeros (in place).
    pub(crate) fn zero_mut(&mut self) {
        self.data.fill(Complex::ZERO);
    }

    /// Scale all elements by `w` (in place).
    pub(crate) fn scale_mut(&mut self, w: Complex) {
        for z in self.data.iter_mut() {
            *z = w * *z;
        }
    }

    /// Overwrite the elements from a flat row-major slice of the same
    /// length (no shape check).
    pub(crate) fn copy_flat(&mut self, src: &[Complex]) {
        self.data.copy_from_slice(src);
    }

    /// Frobenius norm.
    pub fn fro_norm(&self) -> f64 {
        self.fro_norm_sqr().sqrt()
    }

    /// Squared Frobenius norm.
    pub(crate) fn fro_norm_sqr(&self) -> f64 {
        self.data.iter().map(|z| z.abs_sqr()).sum()
    }

    /// Matrix product `self * other`.
    pub fn mat_mul(&self, other: &DenseMat) -> DenseMat {
        assert_eq!(self.cols, other.rows, "DenseMat::mat_mul shape mismatch");
        let (n, k, m) = (self.rows, self.cols, other.cols);
        if n == 1 && k == 1 && m == 1 {
            // the scalar product is the k = 1 loop with a single term
            let mut out = DenseMat::zeros_shape(1, 1);
            out.set(0, 0, self.get(0, 0) * other.get(0, 0));
            return out;
        }
        let mut out = DenseMat::zeros_shape(n, m);
        for i in 0..n {
            for p in 0..k {
                let a = self.get(i, p);
                if a == Complex::ZERO {
                    continue;
                }
                let orow = other.row(p);
                let orow = &orow[..m];
                for (j, b) in orow.iter().enumerate() {
                    let v = a * *b;
                    *out.get_mut(i, j) += v;
                }
            }
        }
        out
    }

    /// Matrix product `self * other.adjoint()` (test helper).
    #[cfg(test)]
    pub(crate) fn mat_mul_adjoint(&self, other: &DenseMat) -> DenseMat {
        self.mat_mul(&other.adjoint())
    }

    /// Matrix product `self.adjoint() * other` (test helper).
    #[cfg(test)]
    pub(crate) fn adjoint_mul(&self, other: &DenseMat) -> DenseMat {
        self.adjoint().mat_mul(other)
    }

    /// Conjugate transpose into a new matrix (`cols x rows`).
    pub fn adjoint(&self) -> DenseMat {
        let mut out = DenseMat::zeros_shape(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.get(i, j).conj());
            }
        }
        out
    }

    /// In-place conjugate transpose into an existing matrix of the
    /// transposed shape.
    pub(crate) fn adjoint_into(&self, out: &mut DenseMat) {
        assert_eq!(
            (out.rows, out.cols),
            (self.cols, self.rows),
            "adjoint_into shape mismatch"
        );
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.get(i, j).conj());
            }
        }
    }

    /// Trace of a square matrix.
    pub fn trace(&self) -> Complex {
        assert_eq!(self.rows, self.cols, "trace on non-square matrix");
        (0..self.rows).map(|i| self.get(i, i)).sum()
    }

    /// In-place scaling by a real factor.
    ///
    /// `s` is the real factor.
    pub fn scale(&mut self, s: f64) {
        for z in &mut self.data {
            *z = z.scale(s);
        }
    }

    /// In-place `self += alpha * other`.
    pub fn axpy(&mut self, alpha: f64, other: &DenseMat) {
        assert_eq!(
            (self.rows, self.cols),
            (other.rows, other.cols),
            "DenseMat::axpy shape mismatch"
        );
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b.scale(alpha);
        }
    }

    /// Whether the square matrix is Hermitian within `tol`; the diagonal
    /// entries are not compared with their conjugates.
    pub(crate) fn is_hermitian(&self, tol: f64) -> bool {
        assert_eq!(self.rows, self.cols, "is_hermitian on non-square matrix");
        for i in 0..self.rows {
            for j in (i + 1)..self.cols {
                if (self.get(i, j) - self.get(j, i).conj()).abs() > tol {
                    return false;
                }
            }
        }
        true
    }
}

/// Return `w * m` for a complex scalar `w` (leaves `m` unchanged).
pub fn scale_c(m: &DenseMat, w: Complex) -> DenseMat {
    DenseMat::from_vec(
        m.nrows(),
        m.ncols(),
        m.raw().iter().map(|&z| z * w).collect(),
    )
}

/// `dst += w * src` for a complex scalar `w`.
pub(crate) fn axpy_c(dst: &mut DenseMat, w: Complex, src: &DenseMat) {
    for (dz, sz) in dst.raw_mut().iter_mut().zip(src.raw()) {
        *dz += w * *sz;
    }
}

/// `dst += w * src` from a flat row-major slice of the same length.
pub(crate) fn axpy_c_flat(dst: &mut DenseMat, w: Complex, src: &[Complex]) {
    for (dz, sz) in dst.raw_mut().iter_mut().zip(src) {
        *dz += w * *sz;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed 2 x 2 complex matrix for the tests.
    fn fixed_2x2_matrix() -> DenseMat {
        DenseMat::from_rows(&[
            vec![Complex::new(1.0, 1.0), Complex::new(2.0, 0.0)],
            vec![Complex::new(0.0, -1.0), Complex::new(3.0, 2.0)],
        ])
    }

    /// Zero, identity and slice constructors; shape, element and row access.
    #[test]
    fn constructors_and_access() {
        let z = DenseMat::zeros(3);
        assert_eq!(z.len(), 9);
        assert_eq!(z.get(2, 2), Complex::ZERO);
        let id = DenseMat::identity(3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    id.get(i, j),
                    if i == j { Complex::ONE } else { Complex::ZERO }
                );
            }
        }
        assert_eq!(id.trace(), Complex::new(3.0, 0.0));
        let fs = DenseMat::from_slice(1, 2, &[Complex::ONE, Complex::I]);
        assert_eq!(fs.get(0, 1), Complex::I);
        assert_eq!(fixed_2x2_matrix().size(), 2);
        assert_eq!(fixed_2x2_matrix().row(0)[1], Complex::new(2.0, 0.0));
        // rectangular shapes
        let r = DenseMat::zeros_shape(2, 3);
        assert_eq!((r.nrows(), r.ncols()), (2, 3));
        assert_eq!(r.len(), 6);
        assert_eq!(r.row(1).len(), 3);
    }

    /// Products and adjoints of rectangular matrices.
    #[test]
    fn rectangular_product() {
        let a = DenseMat::from_rows(&[vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(0.0, 1.0),
        ]]);
        let b = DenseMat::from_rows(&[
            vec![Complex::new(1.0, 1.0), Complex::new(0.0, 0.0)],
            vec![Complex::new(2.0, -1.0), Complex::new(1.0, 0.0)],
            vec![Complex::new(0.0, 1.0), Complex::new(3.0, 1.0)],
        ]);
        let c = a.mat_mul(&b); // 1x2
        assert_eq!((c.nrows(), c.ncols()), (1, 2));
        assert!((c.get(0, 0) - Complex::new(4.0, -1.0)).abs() < 1e-15);
        assert!((c.get(0, 1) - Complex::new(1.0, 3.0)).abs() < 1e-15);
        // adjoint of 1x3 -> 3x1
        let at = a.adjoint();
        assert_eq!((at.nrows(), at.ncols()), (3, 1));
        assert_eq!(at.get(2, 0), Complex::new(0.0, -1.0));
        // adjoint_into writes the full adjoint
        let mut out = DenseMat::zeros_shape(2, 3);
        b.adjoint_into(&mut out);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(out.get(i, j), b.get(j, i).conj());
            }
        }
    }

    /// Products against hand-computed values and the adjoint product rule.
    #[test]
    fn products_match_hand_computation() {
        let a = fixed_2x2_matrix();
        let b = DenseMat::from_rows(&[
            vec![Complex::new(0.0, 1.0), Complex::new(1.0, 0.0)],
            vec![Complex::new(2.0, 2.0), Complex::new(-1.0, 0.0)],
        ]);
        // a * b (hand computed)
        let ab = a.mat_mul(&b);
        assert!((ab.get(0, 0) - Complex::new(3.0, 5.0)).abs() < 1e-15);
        assert!((ab.get(0, 1) - Complex::new(-1.0, 1.0)).abs() < 1e-15);
        assert!((ab.get(1, 0) - Complex::new(3.0, 10.0)).abs() < 1e-15);
        assert!((ab.get(1, 1) - Complex::new(-3.0, -3.0)).abs() < 1e-15);
        // (a*b).adjoint == b.adjoint * a.adjoint
        let lhs = ab.adjoint();
        let rhs = b.adjoint().mat_mul(&a.adjoint());
        assert!((lhs.get(1, 0) - rhs.get(1, 0)).abs() < 1e-15);
        assert!((lhs.fro_norm() - rhs.fro_norm()).abs() < 1e-15);
        // a * b^dagger and a^dagger * b (hand computed)
        for (i, j, want) in [
            (0, 0, Complex::new(3.0, -1.0)),
            (0, 1, Complex::new(2.0, 0.0)),
            (1, 0, Complex::new(2.0, 2.0)),
            (1, 1, Complex::new(-5.0, -4.0)),
        ] {
            assert!((a.mat_mul_adjoint(&b).get(i, j) - want).abs() < 1e-15);
        }
        for (i, j, want) in [
            (0, 0, Complex::new(-1.0, 3.0)),
            (0, 1, Complex::new(1.0, -2.0)),
            (1, 0, Complex::new(10.0, 4.0)),
            (1, 1, Complex::new(-1.0, 2.0)),
        ] {
            assert!((a.adjoint_mul(&b).get(i, j) - want).abs() < 1e-15);
        }
    }

    /// Real scaling, `axpy`, the Frobenius norm and the Hermitian check.
    #[test]
    fn scale_axpy_norm_hermitian() {
        let mut a = fixed_2x2_matrix();
        let b = a.clone();
        a.scale(2.0);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(a.get(i, j), b.get(i, j) * Complex::new(2.0, 0.0));
            }
        }
        a.axpy(-0.5, &b);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(a.get(i, j), b.get(i, j) * Complex::new(1.5, 0.0));
            }
        }
        // fro norm of identity 2x2 = sqrt(2)
        assert!((DenseMat::identity(2).fro_norm() - 2.0f64.sqrt()).abs() < 1e-15);
        let h = DenseMat::from_rows(&[
            vec![Complex::new(1.0, 0.0), Complex::new(2.0, 1.0)],
            vec![Complex::new(2.0, -1.0), Complex::new(3.0, 0.0)],
        ]);
        assert!(h.is_hermitian(1e-14));
    }

    /// Copying from another matrix and multiplication by the identity.
    #[test]
    fn set_from_and_identity_mul() {
        let mut a = DenseMat::zeros(2);
        a.set_from(&fixed_2x2_matrix());
        assert_eq!(a, fixed_2x2_matrix());
        let id = DenseMat::identity(2);
        assert_eq!(id.mat_mul(&a), a);
        assert_eq!(a.mat_mul(&id), a);
    }
}
