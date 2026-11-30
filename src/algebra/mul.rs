//
// Project : SuDi (苏堤)
// File    : src/algebra/mul.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : matrix multiplication operations (lmul/rmul and the
//           time-dependent Cf variants)
//

//!
//! The multiplication side is part of the names: `lmul(G, x)` computes
//! `x * G`, and `rmul(G, x)` computes `G * x`.
//!

use crate::complex::Complex;
use crate::linalg::{Adjoint, DenseMat};
use crate::types::{ContourGreen, GreenTimeStep, TimeFunction};
use crate::types::{LessComp, LmixComp, MatComp, RetComp};

use crate::types::MATSUBARA;

use crate::algebra::ops::check_tstp;

// --- green-level ops ---

impl ContourGreen {
    /// Left-multiply every block of every component by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        self.mat.lmul(m, adjoint);
        self.ret.lmul(m, adjoint);
        self.lmix.lmul(m, adjoint);
        self.less.lmul(m, adjoint);
    }

    /// Right-multiply every block of every component by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        self.mat.rmul(m, adjoint);
        self.ret.rmul(m, adjoint);
        self.lmix.rmul(m, adjoint);
        self.less.rmul(m, adjoint);
    }

    /// Left-multiply the blocks at `tstp` by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul_at(&mut self, tstp: i64, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        if tstp == MATSUBARA {
            self.mat.lmul(m, adjoint);
            return;
        }
        self.check_tstp(tstp);
        let b = s1 * s2;
        let mut scratch = vec![Complex::ZERO; b];
        for k in 0..=(tstp as usize) {
            left_mul_block(
                &mut self.ret.row_mut(tstp)[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
        let ntau = self.ntau;
        let row = self.lmix.row_mut(tstp);
        for k in 0..=ntau {
            left_mul_block(
                &mut row[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
        for k in 0..=(tstp as usize) {
            left_mul_block(
                &mut self.less.row_mut(tstp)[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
    }

    /// Right-multiply the blocks at `tstp` by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul_at(&mut self, tstp: i64, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        if tstp == MATSUBARA {
            self.mat.rmul(m, adjoint);
            return;
        }
        self.check_tstp(tstp);
        let b = s1 * s2;
        let mut scratch = vec![Complex::ZERO; b];
        for k in 0..=(tstp as usize) {
            right_mul_block(
                &mut self.ret.row_mut(tstp)[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
        let ntau = self.ntau;
        let row = self.lmix.row_mut(tstp);
        for k in 0..=ntau {
            right_mul_block(
                &mut row[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
        for k in 0..=(tstp as usize) {
            right_mul_block(
                &mut self.less.row_mut(tstp)[k * b..(k + 1) * b],
                m,
                s1,
                s2,
                adjoint,
                &mut scratch,
            );
        }
    }

    /// Left-multiply the blocks at `tstp` by `cf(†)` evaluated at each
    /// block's FIRST time argument: the ret and lmix rows carry the row
    /// time `tstp`, the less blocks `(j, tstp)` carry their own `j`, and
    /// the mat component the Matsubara slot.
    ///
    /// `adjoint` selects the adjoint of the multiplier.
    pub fn lmul_cf_at(&mut self, tstp: i64, cf: &TimeFunction, adjoint: Adjoint) {
        assert!(
            self.size1 == self.size2,
            "Cf multiplication requires square blocks"
        );
        lmul_cf_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (self.size1, self.size2),
            (self.nt, self.ntau),
            tstp,
            cf,
            adjoint,
        );
    }

    /// Right-multiply the blocks at `tstp` by `cf(†)` evaluated at each
    /// block's SECOND time argument: the ret blocks `(tstp, j)` carry
    /// their column `j`, the less blocks `(j, tstp)` carry `tstp`, and the
    /// lmix blocks and the mat component carry the Matsubara slot.
    ///
    /// `adjoint` selects the adjoint of the multiplier.
    pub fn rmul_cf_at(&mut self, tstp: i64, cf: &TimeFunction, adjoint: Adjoint) {
        assert!(
            self.size1 == self.size2,
            "Cf multiplication requires square blocks"
        );
        rmul_cf_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (self.size1, self.size2),
            (self.nt, self.ntau),
            tstp,
            cf,
            adjoint,
        );
    }
}

impl GreenTimeStep {
    /// Left-multiply every block of every component by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        self.mat.lmul(m, adjoint);
        self.ret.lmul(m, adjoint);
        self.lmix.lmul(m, adjoint);
        self.less.lmul(m, adjoint);
    }

    /// Right-multiply every block of every component by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        self.mat.rmul(m, adjoint);
        self.ret.rmul(m, adjoint);
        self.lmix.rmul(m, adjoint);
        self.less.rmul(m, adjoint);
    }

    /// Left-multiply the timestep blocks by the time-dependent matrix
    /// `cf(†)` at each block's FIRST time argument: the ret and lmix rows
    /// carry the row time `tstp`, the less blocks `(j, tstp)` carry their
    /// own `j`, and the (shared) mat component the Matsubara slot.
    ///
    /// `adjoint` selects the adjoint of the multiplier.
    pub fn lmul_cf(&mut self, cf: &TimeFunction, adjoint: Adjoint) {
        assert!(
            self.size1 == self.size2,
            "Cf multiplication requires square blocks"
        );
        let (s1, s2) = (self.size1, self.size2);
        let tstp = self.tstp as i64;
        let m = cf_block(cf, MATSUBARA, adjoint);
        self.mat.lmul(&m, Adjoint::No);
        let b = s1 * s2;
        let mut scratch = vec![Complex::ZERO; b];
        let m = cf_block(cf, tstp, adjoint);
        for k in 0..=(tstp as usize) {
            left_mul_block(
                &mut self.ret.row_mut(tstp)[k * b..(k + 1) * b],
                &m,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
        let ntau = self.ntau;
        for k in 0..=ntau {
            left_mul_block(
                self.lmix.block_mut(k),
                &m,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
        for j in 0..=tstp {
            let mj = cf_block(cf, j, adjoint);
            left_mul_block(
                &mut self.less.row_mut(tstp)[(j as usize) * b..(j as usize + 1) * b],
                &mj,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
    }

    /// Right-multiply the timestep blocks by `cf(†)` at each block's
    /// SECOND time argument: the ret blocks `(tstp, j)` carry their column
    /// `j`, the less blocks `(j, tstp)` carry `tstp`, the lmix blocks and
    /// the (shared) mat component the Matsubara slot.
    ///
    /// `adjoint` selects the adjoint of the multiplier.
    pub fn rmul_cf(&mut self, cf: &TimeFunction, adjoint: Adjoint) {
        assert!(
            self.size1 == self.size2,
            "Cf multiplication requires square blocks"
        );
        let (s1, s2) = (self.size1, self.size2);
        let tstp = self.tstp as i64;
        let mm = cf_block(cf, MATSUBARA, adjoint);
        self.mat.rmul(&mm, Adjoint::No);
        let b = s1 * s2;
        let mut scratch = vec![Complex::ZERO; b];
        for j in 0..=tstp {
            let mj = cf_block(cf, j, adjoint);
            right_mul_block(
                &mut self.ret.row_mut(tstp)[(j as usize) * b..(j as usize + 1) * b],
                &mj,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
        let ntau = self.ntau;
        for k in 0..=ntau {
            right_mul_block(
                self.lmix.block_mut(k),
                &mm,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
        let mt = cf_block(cf, tstp, adjoint);
        for k in 0..=(tstp as usize) {
            right_mul_block(
                &mut self.less.row_mut(tstp)[k * b..(k + 1) * b],
                &mt,
                s1,
                s2,
                Adjoint::No,
                &mut scratch,
            );
        }
    }
}

impl TimeFunction {
    /// Left-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        for tstp in -1..=(self.nt as i64) {
            left_mul_block(self.block_mut(tstp), m, s1, s2, adjoint, &mut scratch);
        }
    }

    /// Right-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        for tstp in -1..=(self.nt as i64) {
            right_mul_block(self.block_mut(tstp), m, s1, s2, adjoint, &mut scratch);
        }
    }
}

// --- component ops ---

impl MatComp {
    /// Left-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_lmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }

    /// Right-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_rmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }
}

impl RetComp {
    /// Left-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_lmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }

    /// Right-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_rmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }
}

impl LmixComp {
    /// Left-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_lmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }

    /// Right-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_rmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }
}

impl LessComp {
    /// Left-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn lmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_lmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }

    /// Right-multiply every block by `M(†)`.
    ///
    /// `m` is the matrix and `adjoint` selects the adjoint of the multiplier.
    pub fn rmul(&mut self, m: &DenseMat, adjoint: Adjoint) {
        let (s1, s2) = (self.size1, self.size2);
        let n = self.nblocks();
        let mut scratch = vec![Complex::ZERO; s1 * s2];
        slice_rmul(self.raw_mut(), n, m, s1, s2, adjoint, &mut scratch);
    }
}

// --- step bodies shared by the contour and the pseudo-particle objects ---

// Both pass their four components (mat, ret, lmix, less) as a tuple.

/// The body of `ContourGreen::lmul_cf_at` on the four components
/// `(mat, ret, lmix, less)`: shared with the pseudo-particle object.
pub(crate) fn lmul_cf_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    (s1, s2): (usize, usize),
    (nt, ntau): (usize, usize),
    tstp: i64,
    cf: &TimeFunction,
    adjoint: Adjoint,
) {
    if tstp == MATSUBARA {
        let m = cf_block(cf, MATSUBARA, adjoint);
        dst.0.lmul(&m, Adjoint::No);
        return;
    }
    check_tstp(nt, tstp);
    let b = s1 * s2;
    let mut scratch = vec![Complex::ZERO; b];
    let m = cf_block(cf, tstp, adjoint);
    for k in 0..=(tstp as usize) {
        left_mul_block(
            &mut dst.1.row_mut(tstp)[k * b..(k + 1) * b],
            &m,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
    let row = dst.2.row_mut(tstp);
    for k in 0..=ntau {
        left_mul_block(
            &mut row[k * b..(k + 1) * b],
            &m,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
    for j in 0..=tstp {
        let mj = cf_block(cf, j, adjoint);
        left_mul_block(
            &mut dst.3.row_mut(tstp)[(j as usize) * b..(j as usize + 1) * b],
            &mj,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
}

/// The body of `ContourGreen::rmul_cf_at` on the four components
/// `(mat, ret, lmix, less)`: shared with the pseudo-particle object.
pub(crate) fn rmul_cf_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    (s1, s2): (usize, usize),
    (nt, ntau): (usize, usize),
    tstp: i64,
    cf: &TimeFunction,
    adjoint: Adjoint,
) {
    if tstp == MATSUBARA {
        let m = cf_block(cf, MATSUBARA, adjoint);
        dst.0.rmul(&m, Adjoint::No);
        return;
    }
    check_tstp(nt, tstp);
    let b = s1 * s2;
    let mut scratch = vec![Complex::ZERO; b];
    for j in 0..=tstp {
        let mj = cf_block(cf, j, adjoint);
        right_mul_block(
            &mut dst.1.row_mut(tstp)[(j as usize) * b..(j as usize + 1) * b],
            &mj,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
    let mm = cf_block(cf, MATSUBARA, adjoint);
    let row = dst.2.row_mut(tstp);
    for k in 0..=ntau {
        right_mul_block(
            &mut row[k * b..(k + 1) * b],
            &mm,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
    let mt = cf_block(cf, tstp, adjoint);
    for k in 0..=(tstp as usize) {
        right_mul_block(
            &mut dst.3.row_mut(tstp)[k * b..(k + 1) * b],
            &mt,
            s1,
            s2,
            Adjoint::No,
            &mut scratch,
        );
    }
}

// --- block-level kernels (each loop written once) ---

/// The block of `cf` at `tstp` as a dense matrix, adjoint if requested.
fn cf_block(cf: &TimeFunction, tstp: i64, adjoint: Adjoint) -> DenseMat {
    let b = cf.block(tstp);
    let mut m = DenseMat::from_slice(cf.size1, cf.size2, b);
    if adjoint == Adjoint::Yes {
        m = m.adjoint();
    }
    m
}

/// Left-multiply the block `dst` by `M(†)` in place; `scratch` is workspace of
/// the block size, fully overwritten.
fn left_mul_block(
    dst: &mut [Complex],
    m: &DenseMat,
    size1: usize,
    size2: usize,
    adjoint: Adjoint,
    scratch: &mut [Complex],
) {
    assert!(
        m.nrows() == size1 && m.ncols() == size1,
        "left multiplication: the multiplier must be a {size1} x {size1} matrix, got {}x{}",
        m.nrows(),
        m.ncols()
    );
    for i in 0..size1 {
        for j in 0..size2 {
            let mut acc = Complex::ZERO;
            for k in 0..size1 {
                let mv = match adjoint {
                    Adjoint::No => m.get(i, k),
                    Adjoint::Yes => m.get(k, i).conj(),
                };
                acc += mv * dst[k * size2 + j];
            }
            scratch[i * size2 + j] = acc;
        }
    }
    dst.copy_from_slice(scratch);
}

/// Right-multiply the block `dst` by `M(†)` in place; `scratch` is workspace of
/// the block size, fully overwritten.
fn right_mul_block(
    dst: &mut [Complex],
    m: &DenseMat,
    size1: usize,
    size2: usize,
    adjoint: Adjoint,
    scratch: &mut [Complex],
) {
    assert!(
        m.nrows() == size2 && m.ncols() == size2,
        "right multiplication: the multiplier must be a {size2} x {size2} matrix, got {}x{}",
        m.nrows(),
        m.ncols()
    );
    for i in 0..size1 {
        for j in 0..size2 {
            let mut acc = Complex::ZERO;
            for k in 0..size2 {
                let mv = match adjoint {
                    Adjoint::No => m.get(k, j),
                    Adjoint::Yes => m.get(j, k).conj(),
                };
                acc += dst[i * size2 + k] * mv;
            }
            scratch[i * size2 + j] = acc;
        }
    }
    dst.copy_from_slice(scratch);
}

/// Left-multiply every `b`-sized block of `raw` by `M(†)`.
fn slice_lmul(
    raw: &mut [Complex],
    nblocks: usize,
    m: &DenseMat,
    s1: usize,
    s2: usize,
    adjoint: Adjoint,
    scratch: &mut [Complex],
) {
    let b = s1 * s2;
    for k in 0..nblocks {
        left_mul_block(&mut raw[k * b..(k + 1) * b], m, s1, s2, adjoint, scratch);
    }
}

/// Right-multiply every `b`-sized block of `raw` by `M(†)`.
fn slice_rmul(
    raw: &mut [Complex],
    nblocks: usize,
    m: &DenseMat,
    s1: usize,
    s2: usize,
    adjoint: Adjoint,
    scratch: &mut [Complex],
) {
    let b = s1 * s2;
    for k in 0..nblocks {
        right_mul_block(&mut raw[k * b..(k + 1) * b], m, s1, s2, adjoint, scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    use crate::equilibrium::from_ham;
    use crate::math::rand_block;
    use crate::storage::timestep_at;

    /// An empty Green's function with `ntau = 2` and 2 x 2 blocks.
    fn empty_green(nt: usize) -> ContourGreen {
        let c = Contour::new(nt as i64, 2, 2, 2, 1.0, 1.0);
        ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
    }

    /// The adjoint of a 2 x 2 block.
    fn adjoint_of_block(b: &[Complex]) -> DenseMat {
        DenseMat::from_vec(2, 2, b.to_vec()).adjoint()
    }

    /// The `q`-th element of a 2 x 2 matrix in row-major order.
    fn element_2x2(m: &DenseMat, q: usize) -> Complex {
        m.get(q / 2, q % 2)
    }

    /// Sum of the squared element distances of two blocks.
    fn block_sqdist(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0, |e, (x, y)| e + (*x - *y).abs() * (*x - *y).abs())
    }

    /// Check the left-multiplied ret and less blocks of one column against the
    /// manual block products.
    fn check_left_row(
        a: &ContourGreen,
        g: &ContourGreen,
        f: &TimeFunction,
        w: f64,
        tstp: i64,
        j: i64,
    ) {
        // ret: w * f[tstp]' * ret
        let want = DenseMat::from_vec(2, 2, g.ret_raw_block(tstp, j).to_vec());
        let got = DenseMat::from_vec(2, 2, a.ret_raw_block(tstp, j).to_vec());
        let wantm = adjoint_of_block(f.block(tstp)).mat_mul(&want);
        for q in 0..4 {
            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
            assert!(d < 1e-13, "ret l ({tstp},{j})");
        }
        // less: w * f[j]' * less
        let want = DenseMat::from_vec(2, 2, g.less_raw_block(j, tstp).to_vec());
        let got = DenseMat::from_vec(2, 2, a.less_raw_block(j, tstp).to_vec());
        let wantm = adjoint_of_block(f.block(j)).mat_mul(&want);
        for q in 0..4 {
            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
            assert!(d < 1e-13, "less l ({j},{tstp})");
        }
    }

    /// Left and right multiplication of a block by a matrix and its adjoint.
    #[test]
    fn mat_block_lmul_rmul_adjoint() {
        // B = [[2,0],[0,3]], M = [[1,i],[0,1]], M' = [[1,0],[-i,1]]
        let mut a = empty_green(1);
        let set_b = |a: &mut ContourGreen| {
            a.set_mat(0, 0, 0, Complex::new(2.0, 0.0));
            a.set_mat(0, 0, 1, Complex::ZERO);
            a.set_mat(0, 1, 0, Complex::ZERO);
            a.set_mat(0, 1, 1, Complex::new(3.0, 0.0));
        };
        let mut m = DenseMat::identity(2);
        m.set(0, 1, Complex::new(0.0, 1.0));
        // lmul Normal: M*B = [[2, 3i],[0, 3]]
        set_b(&mut a);
        a.mat.lmul(&m, Adjoint::No);
        assert_eq!(a.get_mat(0, 0, 0), Complex::new(2.0, 0.0));
        assert_eq!(a.get_mat(0, 0, 1), Complex::new(0.0, 3.0));
        // lmul Adjoint: M'*B = [[2, 0],[-2i, 3]]
        set_b(&mut a);
        a.mat.lmul(&m, Adjoint::Yes);
        assert_eq!(a.get_mat(0, 1, 0), Complex::new(0.0, -2.0));
        assert_eq!(a.get_mat(0, 1, 1), Complex::new(3.0, 0.0));
        // rmul Normal: B*M = [[2, 2i],[0, 3]]
        set_b(&mut a);
        a.mat.rmul(&m, Adjoint::No);
        assert_eq!(a.get_mat(0, 0, 1), Complex::new(0.0, 2.0));
        assert_eq!(a.get_mat(0, 1, 1), Complex::new(3.0, 0.0));
        // rmul Adjoint: B*M' = [[2, 0],[-3i, 3]]
        set_b(&mut a);
        a.mat.rmul(&m, Adjoint::Yes);
        assert_eq!(a.get_mat(0, 1, 0), Complex::new(0.0, -3.0));
        assert_eq!(a.get_mat(0, 0, 1), Complex::ZERO);
    }

    /// The multiplication of one time step leaves the other components
    /// untouched.
    #[test]
    fn lmul_at_touches_only_the_row() {
        let mut a = empty_green(2);
        a.set_ret(2, 0, 0, 0, Complex::new(2.0, 0.0));
        a.set_mat(0, 0, 0, Complex::new(9.0, 0.0));
        let mut m = DenseMat::identity(2);
        m.set(1, 0, Complex::new(1.0, 0.0));
        a.lmul_at(2, &m, Adjoint::No);
        // ret(2,0) block row 1 gets old row 0: (1,0) = 2
        assert_eq!(a.get_ret(2, 0, 1, 0), Complex::new(2.0, 0.0));
        // mat untouched by tstp=2 scope
        assert_eq!(a.get_mat(0, 0, 0), Complex::new(9.0, 0.0));
    }

    /// The Matsubara step multiplies the Matsubara component by the Matsubara
    /// slot of the function.
    #[test]
    fn lmul_cf_at_matsubara_branch() {
        let mut a = empty_green(1);
        a.set_mat(0, 0, 0, Complex::new(2.0, 0.0));
        let mut cf = TimeFunction::new(1, 2, 2, Complex::ZERO);
        cf.set(MATSUBARA, 0, 0, Complex::new(1.0, 1.0));
        a.lmul_cf_at(MATSUBARA, &cf, Adjoint::No);
        // mat[0] = M * B: (0,0) = M(0,0)*B(0,0) = (1+i)*2
        assert_eq!(a.get_mat(0, 0, 0), Complex::new(2.0, 2.0));
    }

    /// The time-dependent multiplication agrees with the manual block products
    /// and with the single-time-step variant.
    #[test]
    fn lmul_cf_at_matches_manual_and_timestep() {
        // nt = 6, ntau = 5
        let c = Contour::new(6, 5, 2, 2, 0.6, 1.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut h = DenseMat::zeros(2);
        h.set(0, 0, Complex::new(-0.3, 0.0));
        h.set(1, 1, Complex::new(0.5, 0.0));
        h.set(0, 1, Complex::new(0.0, 0.2));
        h.set(1, 0, Complex::new(0.0, -0.2));
        from_ham(&mut g, 0.0, &h, 1.0, 0.1);
        let mut rng = 0xABCDu64;
        let mut f = TimeFunction::new(6, 2, 2, Complex::ZERO);
        for t in -1..=6 {
            f.block_mut(t).copy_from_slice(&rand_block(&mut rng, 4));
        }
        let w = 0.7f64;
        let mut fw = f.clone();
        fw.smul(Complex::new(w, 0.0));
        for tstp in -1..=6 {
            // left: A <- w * f(†) * A
            let mut a = g.clone();
            a.lmul_cf_at(tstp, &fw, Adjoint::Yes);
            let mut gslice = timestep_at(&g, if tstp == MATSUBARA { 0 } else { tstp });
            gslice.lmul_cf(&fw, Adjoint::Yes);
            match tstp {
                MATSUBARA => {
                    for m in 0..=5 {
                        let want = DenseMat::from_vec(2, 2, g.mat_raw_block(m).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.mat_raw_block(m).to_vec());
                        // w * f[MATSUBARA]' * G.mat
                        let fadj = adjoint_of_block(f.block(MATSUBARA));
                        let wantm = fadj.mat_mul(&want);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13, "mat {m} {d}");
                        }
                    }
                }
                _ => {
                    for j in 0..=tstp {
                        check_left_row(&a, &g, &f, w, tstp, j);
                    }
                    for m in 0..=5 {
                        let want = DenseMat::from_vec(2, 2, g.lmix_raw_block(tstp, m).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.lmix_raw_block(tstp, m).to_vec());
                        let fadj = adjoint_of_block(f.block(tstp));
                        let wantm = fadj.mat_mul(&want);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13);
                        }
                    }
                }
            }
            // slice agrees
            let row = timestep_at(&a, if tstp == MATSUBARA { 0 } else { tstp });
            {
                // compare only the components the distance covers
                let mut e = 0.0f64;
                if tstp == MATSUBARA {
                    for q in 0..=5 {
                        e += block_sqdist(row.mat_raw_block(q), gslice.mat_raw_block(q));
                    }
                } else {
                    for j in 0..=tstp {
                        e +=
                            block_sqdist(row.ret_raw_block(tstp, j), gslice.ret_raw_block(tstp, j));
                        e += block_sqdist(
                            row.less_raw_block(j, tstp),
                            gslice.less_raw_block(j, tstp),
                        );
                    }
                    for m in 0..=5 {
                        e += block_sqdist(
                            row.lmix_raw_block(tstp, m),
                            gslice.lmix_raw_block(tstp, m),
                        );
                    }
                }
                assert!(e <= 1e-28, "slice mismatch at tstp {tstp}: {e}");
            }
            // other time steps are untouched
            for t in -1..=6 {
                if t == tstp {
                    continue;
                }
                assert_eq!(a.distance_at(&g, t), 0.0);
            }
            // right: A <- w * A * f(†)
            let mut a = g.clone();
            a.rmul_cf_at(tstp, &fw, Adjoint::Yes);
            let mut gslice = timestep_at(&g, if tstp == MATSUBARA { 0 } else { tstp });
            gslice.rmul_cf(&fw, Adjoint::Yes);
            match tstp {
                MATSUBARA => {
                    for m in 0..=5 {
                        let want = DenseMat::from_vec(2, 2, g.mat_raw_block(m).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.mat_raw_block(m).to_vec());
                        let fadj = adjoint_of_block(f.block(MATSUBARA));
                        let wantm = want.mat_mul(&fadj);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13);
                        }
                    }
                }
                _ => {
                    for j in 0..=tstp {
                        // ret * f[j]'
                        let want = DenseMat::from_vec(2, 2, g.ret_raw_block(tstp, j).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.ret_raw_block(tstp, j).to_vec());
                        let fadj = adjoint_of_block(f.block(j));
                        let wantm = want.mat_mul(&fadj);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13, "ret r ({tstp},{j})");
                        }
                        // less * f[tstp]'
                        let want = DenseMat::from_vec(2, 2, g.less_raw_block(j, tstp).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.less_raw_block(j, tstp).to_vec());
                        let fadj = adjoint_of_block(f.block(tstp));
                        let wantm = want.mat_mul(&fadj);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13, "less r ({j},{tstp})");
                        }
                    }
                    for m in 0..=5 {
                        let want = DenseMat::from_vec(2, 2, g.lmix_raw_block(tstp, m).to_vec());
                        let got = DenseMat::from_vec(2, 2, a.lmix_raw_block(tstp, m).to_vec());
                        let fadj = adjoint_of_block(f.block(MATSUBARA));
                        let wantm = want.mat_mul(&fadj);
                        for q in 0..4 {
                            let d = (element_2x2(&got, q) - element_2x2(&wantm, q).scale(w)).abs();
                            assert!(d < 1e-13);
                        }
                    }
                }
            }
            // slice agrees
            let row = timestep_at(&a, if tstp == MATSUBARA { 0 } else { tstp });
            {
                // compare only the components the distance covers
                let mut e = 0.0f64;
                if tstp == MATSUBARA {
                    for q in 0..=5 {
                        e += block_sqdist(row.mat_raw_block(q), gslice.mat_raw_block(q));
                    }
                } else {
                    for j in 0..=tstp {
                        e +=
                            block_sqdist(row.ret_raw_block(tstp, j), gslice.ret_raw_block(tstp, j));
                        e += block_sqdist(
                            row.less_raw_block(j, tstp),
                            gslice.less_raw_block(j, tstp),
                        );
                    }
                    for m in 0..=5 {
                        e += block_sqdist(
                            row.lmix_raw_block(tstp, m),
                            gslice.lmix_raw_block(tstp, m),
                        );
                    }
                }
                assert!(e <= 1e-28, "slice mismatch at tstp {tstp}: {e}");
            }
        }
        // scaling f by w scales the result by w (checked on one element)
        let mut a = g.clone();
        a.lmul_cf_at(3, &f, Adjoint::Yes);
        let mut b = g.clone();
        b.lmul_cf_at(3, &fw, Adjoint::Yes);
        // not equal (w = 0.7); check scaling relation instead on one block
        let q = (a.get_ret(3, 1, 0, 0) - b.get_ret(3, 1, 0, 0) / Complex::new(w, 0.0)).abs();
        assert!(q < 1e-13);
    }

    /// The time-dependent left multiplication of non-square blocks is rejected.
    #[test]
    #[should_panic(expected = "requires square blocks")]
    fn rejects_lmul_cf_rectangular() {
        let cr = Contour::new(6, 5, 2, 3, 0.6, 1.0);
        let mut g = ContourGreen::new(&cr, Sign::Fermi, Complex::ZERO);
        let f = TimeFunction::new(6, 2, 3, Complex::ZERO);
        g.lmul_cf_at(2, &f, Adjoint::Yes);
    }

    /// The time-dependent right multiplication of non-square blocks is
    /// rejected.
    #[test]
    #[should_panic(expected = "requires square blocks")]
    fn rejects_rmul_cf_rectangular() {
        let cr = Contour::new(6, 5, 2, 3, 0.6, 1.0);
        let mut g = ContourGreen::new(&cr, Sign::Fermi, Complex::ZERO);
        let f = TimeFunction::new(6, 2, 3, Complex::ZERO);
        g.rmul_cf_at(2, &f, Adjoint::Yes);
    }

    /// Normal (non-conjugate) mode of the Cf multiplication: the factor
    /// multiplies from the left and from the right, other rows untouched.
    #[test]
    fn cf_multiply_normal_mode() {
        // nt = ntau = 50
        let (nt, ntau, dt, beta) = (50i64, 50i64, 0.01f64, 10.0f64);
        let mut h1 = DenseMat::zeros(2);
        h1.set(0, 0, Complex::new(-0.4, 0.0));
        h1.set(1, 1, Complex::new(0.6, 0.0));
        h1.set(0, 1, Complex::new(0.0, 0.1));
        h1.set(1, 0, Complex::new(0.0, -0.1));
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * dt, beta);
        let mut g1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g1, 0.0, &h1, beta, dt);
        let mut f = TimeFunction::new(nt as usize, 2, 2, Complex::ZERO);
        let blk = [
            Complex::new(1.0, 0.1),
            Complex::new(0.0, 0.2),
            Complex::new(0.3, 0.0),
            Complex::new(-0.5, 0.0),
        ];
        for t in -1..=nt {
            f.block_mut(t).copy_from_slice(&blk);
        }
        let fm = DenseMat::from_vec(2, 2, blk.to_vec());
        let tstp = 5i64;
        let mut left = g1.clone();
        left.lmul_cf_at(tstp, &f, Adjoint::No);
        let mut right = g1.clone();
        right.rmul_cf_at(tstp, &f, Adjoint::No);
        for j in 0..=tstp {
            let ret = DenseMat::from_vec(2, 2, g1.ret_raw_block(tstp, j).to_vec());
            let less = DenseMat::from_vec(2, 2, g1.less_raw_block(j, tstp).to_vec());
            let gl = DenseMat::from_vec(2, 2, left.ret_raw_block(tstp, j).to_vec());
            let gr = DenseMat::from_vec(2, 2, right.ret_raw_block(tstp, j).to_vec());
            let ll = DenseMat::from_vec(2, 2, left.less_raw_block(j, tstp).to_vec());
            let lr = DenseMat::from_vec(2, 2, right.less_raw_block(j, tstp).to_vec());
            for q in 0..4 {
                assert!(
                    (element_2x2(&gl, q) - element_2x2(&fm.mat_mul(&ret), q)).abs() < 1e-13,
                    "ret left ({tstp}, {j})"
                );
                assert!(
                    (element_2x2(&gr, q) - element_2x2(&ret.mat_mul(&fm), q)).abs() < 1e-13,
                    "ret right ({tstp}, {j})"
                );
                assert!(
                    (element_2x2(&ll, q) - element_2x2(&fm.mat_mul(&less), q)).abs() < 1e-13,
                    "less left ({j}, {tstp})"
                );
                assert!(
                    (element_2x2(&lr, q) - element_2x2(&less.mat_mul(&fm), q)).abs() < 1e-13,
                    "less right ({j}, {tstp})"
                );
            }
        }
        for t in -1..=nt {
            if t != tstp {
                assert_eq!(left.distance_at(&g1, t), 0.0, "left row {t}");
                assert_eq!(right.distance_at(&g1, t), 0.0, "right row {t}");
            }
        }
    }
}
