//
// Project : SuDi (苏堤)
// File    : src/algebra/ops.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : element-wise operations (memcpy/memset/zeros/incr/smul)
//

//!
//! The element-wise loops live once as private slice-level kernels; the
//! per-type methods are one-line delegations.
//!
//! *Remarks* : *Stored Components*
//!
//! The following functions act on the four stored components only. Since
//! the `ret` component of a pseudo-particle Green's function stores the
//! greater component, no derived quantity (such as
//! ``G^{>} = G^{<} + G^{R}``) is evaluated here.
//!

use crate::complex::Complex;
use crate::types::{ContourGreen, GreenTimeStep, TimeFunction};
use crate::types::{LessComp, LmixComp, MatComp, RetComp};

use crate::types::MATSUBARA;

// --- green-level ops ---

impl ContourGreen {
    /// Copy all components `self <- src` (grids must match).
    pub fn memcpy_from(&mut self, src: &ContourGreen) {
        assert!(
            self.is_compatible(src),
            "ContourGreen::memcpy_from: incompatible greens"
        );
        self.mat.memcpy_from(&src.mat);
        self.ret.memcpy_from(&src.ret);
        self.lmix.memcpy_from(&src.lmix);
        self.less.memcpy_from(&src.less);
    }

    /// Fill all components with `v`.
    pub fn memset(&mut self, v: Complex) {
        self.mat.memset(v);
        self.ret.memset(v);
        self.lmix.memset(v);
        self.less.memset(v);
    }

    /// Zero all components.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// `self += src` component-wise.
    pub fn incr_by(&mut self, src: &ContourGreen) {
        assert!(
            self.is_compatible(src),
            "ContourGreen::incr_by: incompatible greens"
        );
        self.mat.incr_by(&src.mat);
        self.ret.incr_by(&src.ret);
        self.lmix.incr_by(&src.lmix);
        self.less.incr_by(&src.less);
    }

    /// `self += alpha * src` component-wise.
    pub fn incr_scaled(&mut self, src: &ContourGreen, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "ContourGreen::incr_scaled: incompatible greens"
        );
        self.mat.incr_scaled(&src.mat, alpha);
        self.ret.incr_scaled(&src.ret, alpha);
        self.lmix.incr_scaled(&src.lmix, alpha);
        self.less.incr_scaled(&src.less, alpha);
    }

    /// Scale all components by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        self.mat.smul(a);
        self.ret.smul(a);
        self.lmix.smul(a);
        self.less.smul(a);
    }

    // --- row-scoped at one time step ---

    /// Copy the components at `tstp` (`MATSUBARA` = mat) from `src`.
    pub fn memcpy_from_at(&mut self, tstp: i64, src: &ContourGreen) {
        assert!(
            self.is_compatible(src),
            "memcpy_from_at: incompatible greens"
        );
        memcpy_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (&src.mat, &src.ret, &src.lmix, &src.less),
            tstp,
            self.nt,
        );
    }

    /// `self[components at tstp] += alpha * src[...]`.
    pub fn incr_scaled_at(&mut self, tstp: i64, src: &ContourGreen, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "incr_scaled_at: incompatible greens"
        );
        incr_scaled_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (&src.mat, &src.ret, &src.lmix, &src.less),
            tstp,
            alpha,
            self.nt,
        );
    }

    /// `G[row tstp] += w * f`:
    /// row-scoped accumulation of a single-timestep object; at
    /// `MATSUBARA` only the mat component is updated.
    pub fn incr_by_step(&mut self, tstp: i64, f: &GreenTimeStep, w: Complex) {
        assert!(
            self.ntau == f.ntau && self.size1 == f.size1 && self.size2 == f.size2,
            "incr_by_step: incompatible shapes"
        );
        if tstp == MATSUBARA {
            for q in 0..=(self.ntau as i64) {
                for (d, s) in self.mat_raw_block_mut(q).iter_mut().zip(f.mat_raw_block(q)) {
                    *d += w * *s;
                }
            }
            return;
        }
        assert!((0..=self.nt as i64).contains(&tstp));
        for j in 0..=tstp {
            for (d, s) in self
                .ret_raw_block_mut(tstp, j)
                .iter_mut()
                .zip(f.ret_raw_block(tstp, j))
            {
                *d += w * *s;
            }
            for (d, s) in self
                .less_raw_block_mut(j, tstp)
                .iter_mut()
                .zip(f.less_raw_block(j, tstp))
            {
                *d += w * *s;
            }
        }
        for m in 0..=(self.ntau as i64) {
            for (d, s) in self
                .lmix_raw_block_mut(tstp, m)
                .iter_mut()
                .zip(f.lmix_raw_block(tstp, m))
            {
                *d += w * *s;
            }
        }
    }

    /// Scale the components at `tstp` by a complex scalar.
    pub fn smul_at(&mut self, tstp: i64, a: Complex) {
        smul_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            tstp,
            a,
            self.nt,
        );
    }

    /// Range check of a real-time step shared by the `_at` operations.
    #[inline]
    pub(super) fn check_tstp(&self, tstp: i64) {
        check_tstp(self.nt, tstp);
    }

    // --- test helpers ---

    /// Fill the components at `tstp` with `v`.
    #[cfg(test)]
    pub(crate) fn memset_at(&mut self, tstp: i64, v: Complex) {
        memset_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            tstp,
            v,
            self.nt,
        );
    }

    /// Zero the components at `tstp`.
    #[cfg(test)]
    pub(crate) fn set_zero_at(&mut self, tstp: i64) {
        self.memset_at(tstp, Complex::ZERO);
    }
}

impl GreenTimeStep {
    /// Copy all components `self <- src` (grids must match).
    pub fn memcpy_from(&mut self, src: &GreenTimeStep) {
        assert!(
            self.is_compatible(src),
            "GreenTimeStep::memcpy_from: incompatible time steps"
        );
        self.mat.memcpy_from(&src.mat);
        self.ret.memcpy_from(&src.ret);
        self.lmix.memcpy_from(&src.lmix);
        self.less.memcpy_from(&src.less);
    }

    /// Fill all components with `v`.
    pub fn memset(&mut self, v: Complex) {
        self.mat.memset(v);
        self.ret.memset(v);
        self.lmix.memset(v);
        self.less.memset(v);
    }

    /// Zero all components.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// `self += src` component-wise.
    pub fn incr_by(&mut self, src: &GreenTimeStep) {
        assert!(
            self.is_compatible(src),
            "GreenTimeStep::incr_by: incompatible time steps"
        );
        self.mat.incr_by(&src.mat);
        self.ret.incr_by(&src.ret);
        self.lmix.incr_by(&src.lmix);
        self.less.incr_by(&src.less);
    }

    /// `self += alpha * src` component-wise.
    pub fn incr_scaled(&mut self, src: &GreenTimeStep, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "GreenTimeStep::incr_scaled: incompatible time steps"
        );
        self.mat.incr_scaled(&src.mat, alpha);
        self.ret.incr_scaled(&src.ret, alpha);
        self.lmix.incr_scaled(&src.lmix, alpha);
        self.less.incr_scaled(&src.less, alpha);
    }

    /// Scale all components by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        self.mat.smul(a);
        self.ret.smul(a);
        self.lmix.smul(a);
        self.less.smul(a);
    }
}

impl TimeFunction {
    /// Copy `self <- src`.
    pub fn memcpy_from(&mut self, src: &TimeFunction) {
        assert!(
            self.is_compatible(src),
            "TimeFunction::memcpy_from: incompatible time functions"
        );
        slice_memcpy(self.raw_mut(), src.raw());
    }

    /// Fill every element (including the Matsubara slot).
    ///
    /// `v` is the fill value.
    pub fn memset(&mut self, v: Complex) {
        self.raw_mut().fill(v);
    }

    /// Zero every element.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// `self += src`.
    pub fn incr_by(&mut self, src: &TimeFunction) {
        assert!(
            self.is_compatible(src),
            "TimeFunction::incr_by: incompatible time functions"
        );
        slice_incr_by(self.raw_mut(), src.raw());
    }

    /// Scale by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        slice_smul(self.raw_mut(), a);
    }
}

// --- component ops ---

impl MatComp {
    /// Whole-component copy `self <- src`.
    pub fn memcpy_from(&mut self, src: &MatComp) {
        assert!(
            self.is_compatible(src),
            "MatComp::memcpy_from: incompatible shapes"
        );
        slice_memcpy(self.raw_mut(), src.raw());
    }

    /// Whole-component fill.
    ///
    /// `v` is the fill value.
    pub fn memset(&mut self, v: Complex) {
        self.raw_mut().fill(v);
    }

    /// Whole-component zero.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// Whole-component accumulation `self += src`.
    pub fn incr_by(&mut self, src: &MatComp) {
        assert!(
            self.is_compatible(src),
            "MatComp::incr_by: incompatible shapes"
        );
        slice_incr_by(self.raw_mut(), src.raw());
    }

    /// Scaled accumulation `self += alpha * src`.
    pub fn incr_scaled(&mut self, src: &MatComp, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "MatComp::incr_scaled: incompatible shapes"
        );
        slice_incr_scaled(self.raw_mut(), src.raw(), alpha);
    }

    /// Scale by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        slice_smul(self.raw_mut(), a);
    }

    /// Hermitize every block in place: each block becomes
    /// `(B + B†) / 2` ; only square blocks are supported.
    pub fn force_matsubara_hermitian(&mut self) {
        assert!(
            self.size1 == self.size2,
            "force_matsubara_hermitian requires square blocks"
        );
        let n = self.size1;
        for q in 0..self.nblocks() {
            let blk = self.block(q).to_vec();
            for a in 0..n {
                for b in 0..n {
                    let avg = (blk[a * n + b] + blk[b * n + a].conj()) * 0.5;
                    self.set(q, a, b, avg);
                }
            }
        }
    }
}

impl RetComp {
    /// Whole-component copy `self <- src`.
    pub fn memcpy_from(&mut self, src: &RetComp) {
        assert!(
            self.is_compatible(src),
            "RetComp::memcpy_from: incompatible shapes"
        );
        slice_memcpy(self.raw_mut(), src.raw());
    }

    /// Whole-component fill.
    ///
    /// `v` is the fill value.
    pub fn memset(&mut self, v: Complex) {
        self.raw_mut().fill(v);
    }

    /// Whole-component zero.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// Whole-component accumulation `self += src`.
    pub fn incr_by(&mut self, src: &RetComp) {
        assert!(
            self.is_compatible(src),
            "RetComp::incr_by: incompatible shapes"
        );
        slice_incr_by(self.raw_mut(), src.raw());
    }

    /// Scaled accumulation `self += alpha * src`.
    pub fn incr_scaled(&mut self, src: &RetComp, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "RetComp::incr_scaled: incompatible shapes"
        );
        slice_incr_scaled(self.raw_mut(), src.raw(), alpha);
    }

    /// Scale by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        slice_smul(self.raw_mut(), a);
    }
}

impl LmixComp {
    /// Whole-component copy `self <- src`.
    pub fn memcpy_from(&mut self, src: &LmixComp) {
        assert!(
            self.is_compatible(src),
            "LmixComp::memcpy_from: incompatible shapes"
        );
        slice_memcpy(self.raw_mut(), src.raw());
    }

    /// Whole-component fill.
    ///
    /// `v` is the fill value.
    pub fn memset(&mut self, v: Complex) {
        self.raw_mut().fill(v);
    }

    /// Whole-component zero.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// Whole-component accumulation `self += src`.
    pub fn incr_by(&mut self, src: &LmixComp) {
        assert!(
            self.is_compatible(src),
            "LmixComp::incr_by: incompatible shapes"
        );
        slice_incr_by(self.raw_mut(), src.raw());
    }

    /// Scaled accumulation `self += alpha * src`.
    pub fn incr_scaled(&mut self, src: &LmixComp, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "LmixComp::incr_scaled: incompatible shapes"
        );
        slice_incr_scaled(self.raw_mut(), src.raw(), alpha);
    }

    /// Scale by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        slice_smul(self.raw_mut(), a);
    }
}

impl LessComp {
    /// Whole-component copy `self <- src`.
    pub fn memcpy_from(&mut self, src: &LessComp) {
        assert!(
            self.is_compatible(src),
            "LessComp::memcpy_from: incompatible shapes"
        );
        slice_memcpy(self.raw_mut(), src.raw());
    }

    /// Whole-component fill.
    ///
    /// `v` is the fill value.
    pub fn memset(&mut self, v: Complex) {
        self.raw_mut().fill(v);
    }

    /// Whole-component zero.
    pub fn set_zero(&mut self) {
        self.memset(Complex::ZERO);
    }

    /// Whole-component accumulation `self += src`.
    pub fn incr_by(&mut self, src: &LessComp) {
        assert!(
            self.is_compatible(src),
            "LessComp::incr_by: incompatible shapes"
        );
        slice_incr_by(self.raw_mut(), src.raw());
    }

    /// Scaled accumulation `self += alpha * src`.
    pub fn incr_scaled(&mut self, src: &LessComp, alpha: Complex) {
        assert!(
            self.is_compatible(src),
            "LessComp::incr_scaled: incompatible shapes"
        );
        slice_incr_scaled(self.raw_mut(), src.raw(), alpha);
    }

    /// Scale by a complex scalar.
    pub fn smul(&mut self, a: Complex) {
        slice_smul(self.raw_mut(), a);
    }
}

// --- algebra at one time step, shared by the contour and pseudo-particle ---

// Both pass their four components (mat, ret, lmix, less) as a tuple.

/// Range check of a real-time step shared by the step operations.
#[inline]
pub(super) fn check_tstp(nt: usize, tstp: i64) {
    assert!(
        (0..=nt as i64).contains(&tstp),
        "tstp {tstp} out of range 0..={nt}"
    );
}

/// Copy the components at `tstp` (`MATSUBARA` = the Matsubara
/// component) of `src` into `dst`.
pub(crate) fn memcpy_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    src: (&MatComp, &RetComp, &LmixComp, &LessComp),
    tstp: i64,
    nt: usize,
) {
    if tstp == MATSUBARA {
        dst.0.memcpy_from(src.0);
        return;
    }
    check_tstp(nt, tstp);
    dst.1.row_mut(tstp).copy_from_slice(src.1.row(tstp));
    dst.2.row_mut(tstp).copy_from_slice(src.2.row(tstp));
    dst.3.row_mut(tstp).copy_from_slice(src.3.row(tstp));
}

/// Fill the components at `tstp` (`MATSUBARA` = the Matsubara
/// component) with `v`.
pub(crate) fn memset_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    tstp: i64,
    v: Complex,
    nt: usize,
) {
    if tstp == MATSUBARA {
        dst.0.memset(v);
        return;
    }
    check_tstp(nt, tstp);
    dst.1.row_mut(tstp).fill(v);
    dst.2.row_mut(tstp).fill(v);
    dst.3.row_mut(tstp).fill(v);
}

/// Scale the components at `tstp` (`MATSUBARA` = the Matsubara
/// component) by `a`.
pub(crate) fn smul_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    tstp: i64,
    a: Complex,
    nt: usize,
) {
    if tstp == MATSUBARA {
        dst.0.smul(a);
        return;
    }
    check_tstp(nt, tstp);
    for z in dst.1.row_mut(tstp) {
        *z *= a;
    }
    for z in dst.2.row_mut(tstp) {
        *z *= a;
    }
    for z in dst.3.row_mut(tstp) {
        *z *= a;
    }
}

/// Add `alpha` times the components at `tstp` (`MATSUBARA` = the
/// Matsubara component) of `src`.
pub(crate) fn incr_scaled_at(
    dst: (&mut MatComp, &mut RetComp, &mut LmixComp, &mut LessComp),
    src: (&MatComp, &RetComp, &LmixComp, &LessComp),
    tstp: i64,
    alpha: Complex,
    nt: usize,
) {
    if tstp == MATSUBARA {
        dst.0.incr_scaled(src.0, alpha);
        return;
    }
    check_tstp(nt, tstp);
    for (d, s) in dst.1.row_mut(tstp).iter_mut().zip(src.1.row(tstp)) {
        *d += *s * alpha;
    }
    for (d, s) in dst.2.row_mut(tstp).iter_mut().zip(src.2.row(tstp)) {
        *d += *s * alpha;
    }
    for (d, s) in dst.3.row_mut(tstp).iter_mut().zip(src.3.row(tstp)) {
        *d += *s * alpha;
    }
}

// --- slice-level kernels (each loop written once) ---

/// `dst <- src` with a length check.
fn slice_memcpy(dst: &mut [Complex], src: &[Complex]) {
    assert_eq!(dst.len(), src.len(), "memcpy: length mismatch");
    dst.copy_from_slice(src);
}

/// `dst += src` element-wise.
fn slice_incr_by(dst: &mut [Complex], src: &[Complex]) {
    assert_eq!(dst.len(), src.len(), "incr: length mismatch");
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

/// `dst += alpha * src` element-wise.
fn slice_incr_scaled(dst: &mut [Complex], src: &[Complex], alpha: Complex) {
    assert_eq!(dst.len(), src.len(), "incr: length mismatch");
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s * alpha;
    }
}

/// `dst *= a` element-wise.
fn slice_smul(dst: &mut [Complex], a: Complex) {
    for z in dst.iter_mut() {
        *z *= a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::DenseMat;
    use crate::types::{Contour, Sign};

    use crate::algebra::{add, smul_c};
    use crate::equilibrium::from_ham;
    use crate::math::rand_block;
    use crate::storage::timestep_at;

    /// An empty Green's function with `ntau = 2` and 2 x 2 blocks.
    fn empty_green(nt: usize) -> ContourGreen {
        let c = Contour::new(nt as i64, 2, 2, 2, 1.0, 1.0);
        ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
    }

    /// Sum of the element-wise distances of two blocks.
    fn block_distance(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).sum()
    }

    /// Set a few distinct elements of the four components.
    fn set_few_elements(g: &mut ContourGreen) {
        for n in 0..=2 {
            g.set_mat(n, 0, 0, Complex::new(n as f64, 1.0));
        }
        g.set_ret(2, 1, 0, 1, Complex::new(3.0, 0.0));
        g.set_lmix(1, 2, 1, 0, Complex::new(4.0, 0.0));
        g.set_less(0, 1, 0, 0, Complex::new(5.0, 0.0));
    }

    /// Small-grid object with random content: the tests below check
    /// structural contracts (copy/zero/memset/scale), which are
    /// independent of the fill content.
    fn randomly_filled_green(nt: usize) -> ContourGreen {
        let mut g = empty_green(nt);
        let mut rng = 0x5EEDu64;
        for q in 0..=(g.ntau as i64) {
            g.mat_raw_block_mut(q)
                .copy_from_slice(&rand_block(&mut rng, 4));
        }
        for i in 0..=(nt as i64) {
            for j in 0..=i {
                g.ret_raw_block_mut(i, j)
                    .copy_from_slice(&rand_block(&mut rng, 4));
            }
            for q in 0..=(g.ntau as i64) {
                g.lmix_raw_block_mut(i, q)
                    .copy_from_slice(&rand_block(&mut rng, 4));
            }
            for j in i..=(nt as i64) {
                g.less_raw_block_mut(i, j)
                    .copy_from_slice(&rand_block(&mut rng, 4));
            }
        }
        g
    }

    /// Copy, add, scale and zero of the whole object.
    #[test]
    fn green_whole_ops_chain() {
        let mut a = empty_green(2);
        set_few_elements(&mut a);
        let mut b = empty_green(2);
        b.memcpy_from(&a);
        assert_eq!(b.get_mat(2, 0, 0), Complex::new(2.0, 1.0));
        assert_eq!(b.get_ret(2, 1, 0, 1), Complex::new(3.0, 0.0));
        b.incr_by(&a);
        assert_eq!(b.get_mat(2, 0, 0), Complex::new(4.0, 2.0));
        b.smul(Complex::new(0.0, 1.0));
        assert_eq!(b.get_mat(2, 0, 0), Complex::new(-2.0, 4.0));
        b.set_zero();
        assert_eq!(b.get_less(0, 1, 0, 0), Complex::ZERO);
    }

    /// The copy, the scaled accumulation and the scaling of one time step.
    #[test]
    fn green_row_scoped_ops_chain() {
        let mut a = empty_green(2);
        set_few_elements(&mut a);
        let mut b = empty_green(2);
        b.memcpy_from_at(2, &a);
        assert_eq!(b.get_ret(2, 1, 0, 1), Complex::new(3.0, 0.0));
        assert_eq!(b.get_mat(2, 0, 0), Complex::ZERO); // mat untouched
        // (Matsubara scope)
        let mut c = empty_green(2);
        c.memcpy_from_at(MATSUBARA, &a);
        assert_eq!(c.get_mat(1, 0, 0), Complex::new(1.0, 1.0));
        assert_eq!(c.get_ret(2, 1, 0, 1), Complex::ZERO);
        // incr and smul at one step
        let mut d = empty_green(2);
        d.incr_scaled_at(2, &a, Complex::ONE);
        d.incr_scaled_at(2, &a, Complex::ONE);
        assert_eq!(d.get_ret(2, 1, 0, 1), Complex::new(6.0, 0.0));
        d.smul_at(2, Complex::new(0.5, 0.0));
        assert_eq!(d.get_ret(2, 1, 0, 1), Complex::new(3.0, 0.0));
    }

    /// Copy, add, scale and zero of a single-time function.
    #[test]
    fn time_function_whole_ops_chain() {
        let mut cf = TimeFunction::new(2, 1, 1, Complex::ZERO);
        cf.set(1, 0, 0, Complex::new(1.0, 0.0));
        cf.set(MATSUBARA, 0, 0, Complex::new(2.0, 0.0));
        let mut d = TimeFunction::new(2, 1, 1, Complex::ZERO);
        d.memcpy_from(&cf);
        assert_eq!(d.get(1, 0, 0), Complex::ONE);
        d.incr_by(&cf);
        d.smul(Complex::new(2.0, 0.0));
        assert_eq!(d.get(1, 0, 0), Complex::new(4.0, 0.0));
        assert_eq!(d.get(MATSUBARA, 0, 0), Complex::new(8.0, 0.0));
        d.set_zero();
        assert_eq!(d.get(MATSUBARA, 0, 0), Complex::ZERO);
    }

    /// The Matsubara blocks are hermitized to `(B + B^dagger) / 2`.
    #[test]
    fn mat_force_matsubara_hermitian() {
        let c = Contour::new(4, 5, 2, 2, 0.4, 1.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut rng = 0xF00Du64;
        for m in 0..=5 {
            g.mat_raw_block_mut(m)
                .copy_from_slice(&rand_block(&mut rng, 4));
        }
        for i in 0..=4 {
            for j in 0..=i {
                g.ret_raw_block_mut(i, j)
                    .copy_from_slice(&rand_block(&mut rng, 4));
            }
        }
        let gref = g.clone();
        g.mat.force_matsubara_hermitian();
        for m in 0..=5 {
            // hermitian
            let blk = g.mat_raw_block(m).to_vec();
            let mut e = 0.0;
            for a in 0..2 {
                for b in 0..2 {
                    e += (blk[a * 2 + b] - blk[b * 2 + a].conj()).abs();
                }
            }
            assert!(e <= 1e-14);
            // equals (ref + ref†)/2
            let rf = gref.mat_raw_block(m);
            for a in 0..2 {
                for b in 0..2 {
                    let want = (rf[a * 2 + b] + rf[b * 2 + a].conj()) * 0.5;
                    assert!((blk[a * 2 + b] - want).abs() < 1e-15);
                }
            }
        }
        for t in 0..=4 {
            assert_eq!(g.distance_at(&gref, t), 0.0);
        }
        // timestep variant (equilibrium slice)
        {
            let mut s = timestep_at(&gref, 0);
            s.mat.force_matsubara_hermitian();
            for m in 0..=5 {
                let blk = s.mat_raw_block(m).to_vec();
                let mut e = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        e += (blk[a * 2 + b] - blk[b * 2 + a].conj()).abs();
                    }
                }
                assert!(e <= 1e-14);
                assert_eq!(blk, g.mat_raw_block(m).to_vec());
            }
        }
    }

    /// `set_zero` on the whole object and on each component leave the
    /// same all-zero storage.
    #[test]
    fn set_zero_whole_and_parts() {
        let g1 = randomly_filled_green(4);
        assert!(!g1.equal(&empty_green(4)));
        let mut whole = g1.clone();
        whole.set_zero();
        let mut parts = g1;
        parts.mat.set_zero();
        parts.ret.set_zero();
        parts.lmix.set_zero();
        parts.less.set_zero();
        let zero = empty_green(4);
        assert!(whole.equal(&zero));
        assert!(parts.equal(&zero));
    }

    /// A whole copy and a per-step copy reproduce the source.
    #[test]
    fn memcpy_full_and_per_step() {
        let g4 = randomly_filled_green(4);
        let mut g1 = empty_green(4);
        g1.memcpy_from(&g4);
        for tstp in -1..=4 {
            assert_eq!(g1.distance_at(&g4, tstp), 0.0, "full copy at {tstp}");
        }
        // the per-step copy starts from an empty object, so every row has
        // to be copied by its own call
        g1.set_zero();
        for tstp in -1..=4 {
            assert!(
                g1.distance_at(&g4, tstp) > 0.0,
                "row {tstp} before the copy"
            );
            g1.memcpy_from_at(tstp, &g4);
            assert_eq!(g1.distance_at(&g4, tstp), 0.0, "row {tstp} after the copy");
        }
    }

    /// The hermitization of non-square blocks is rejected.
    #[test]
    #[should_panic(expected = "requires square blocks")]
    fn rejects_non_square_mat() {
        let cr = Contour::new(4, 5, 2, 3, 0.4, 1.0);
        let mut gr = ContourGreen::new(&cr, Sign::Fermi, Complex::ZERO);
        gr.mat.force_matsubara_hermitian();
    }

    /// The per-step operations reproduce the whole-object algebra:
    /// `incr_by_step` with a weight adds the sliced rows and `smul_at`
    /// scales its row like the block-wise product.
    #[test]
    fn per_step_ops_match_whole_object() {
        // nt = ntau = 50, two non-commuting Hamiltonians
        let (nt, ntau, dt, beta) = (50i64, 50i64, 0.01f64, 10.0f64);
        let wz = Complex::new(0.5, -0.3);
        let mut h1 = DenseMat::zeros(2);
        h1.set(0, 0, Complex::new(-0.4, 0.0));
        h1.set(1, 1, Complex::new(0.6, 0.0));
        h1.set(0, 1, Complex::new(0.0, 0.1));
        h1.set(1, 0, Complex::new(0.0, -0.1));
        let mut h2 = DenseMat::zeros(2);
        h2.set(0, 0, Complex::new(0.2, 0.0));
        h2.set(1, 1, Complex::new(-0.5, 0.0));
        h2.set(0, 1, Complex::new(0.0, 0.3));
        h2.set(1, 0, Complex::new(0.0, -0.3));
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * dt, beta);
        let mut g1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut g2 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g1, 0.0, &h1, beta, dt);
        from_ham(&mut g2, 0.0, &h2, beta, dt);
        let g3 = add(&g1, &smul_c(&g2, wz));

        // incr_by_step adds the time-step slices of g2
        let mut g4 = g1.clone();
        let mut err = 0.0;
        for tstp in -1..=nt {
            let t_row = if tstp == MATSUBARA { 0 } else { tstp };
            let s2 = timestep_at(&g2, t_row);
            g4.incr_by_step(tstp, &s2, wz);
            err += g3.distance_at(&g4, tstp);
        }
        assert!(err < 1e-6, "incr_by_step err {err}");

        // smul_at at every step equals the scaled slice and the
        // block-wise product with the weight
        for w in [wz, Complex::new(0.7, 0.0)] {
            let scaled = |b: &[Complex]| -> Vec<Complex> { b.iter().map(|s| *s * w).collect() };
            let mut g4 = g1.clone();
            let mut err = 0.0;
            for tstp in -1..=nt {
                g4.smul_at(tstp, w);
                let mut g5 = timestep_at(&g1, if tstp == MATSUBARA { 0 } else { tstp });
                g5.smul(w);
                if tstp == MATSUBARA {
                    for q in 0..=ntau {
                        let (got, sl, orig) = (
                            g4.mat_raw_block(q),
                            g5.mat_raw_block(q),
                            g1.mat_raw_block(q),
                        );
                        err += block_distance(got, sl) + block_distance(got, &scaled(orig));
                    }
                } else {
                    for j in 0..=tstp {
                        let (got, sl, orig) = (
                            g4.ret_raw_block(tstp, j),
                            g5.ret_raw_block(tstp, j),
                            g1.ret_raw_block(tstp, j),
                        );
                        err += block_distance(got, sl) + block_distance(got, &scaled(orig));
                        let (got, sl, orig) = (
                            g4.less_raw_block(j, tstp),
                            g5.less_raw_block(j, tstp),
                            g1.less_raw_block(j, tstp),
                        );
                        err += block_distance(got, sl) + block_distance(got, &scaled(orig));
                    }
                    for m in 0..=ntau {
                        let (got, sl, orig) = (
                            g4.lmix_raw_block(tstp, m),
                            g5.lmix_raw_block(tstp, m),
                            g1.lmix_raw_block(tstp, m),
                        );
                        err += block_distance(got, sl) + block_distance(got, &scaled(orig));
                    }
                }
            }
            assert!(err < 1e-6, "smul_at err {err}");
        }
    }
}
