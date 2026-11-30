//
// Project : SuDi (苏堤)
// File    : src/variants/pseudo.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : element-wise operations and the time-step view of the
//           pseudo-particle containers
//

use crate::complex::Complex;
use crate::linalg::Adjoint;
use crate::types::{GreenTimeStep, PseudoGreen, TimeFunction};
use crate::types::{LessComp, LmixComp, MatComp, RetComp};

use crate::types::MATSUBARA;

use crate::algebra::{lmul_cf_at, memcpy_at, memset_at, rmul_cf_at, smul_at};
use crate::storage::timestep_at;

impl PseudoGreen {
    /// Zero all the components.
    pub fn zeros_all(&mut self) {
        self.mat.set_zero();
        self.ret.set_zero();
        self.lmix.set_zero();
        self.less.set_zero();
    }

    /// Elementwise `self += alpha * src` over all the components.
    pub fn incr(&mut self, src: &PseudoGreen, alpha: Complex) {
        self.mat.incr_scaled(&src.mat, alpha);
        self.ret.incr_scaled(&src.ret, alpha);
        self.lmix.incr_scaled(&src.lmix, alpha);
        self.less.incr_scaled(&src.less, alpha);
    }

    /// Elementwise scaling of all the components.
    ///
    /// `alpha` is the scaling factor.
    pub fn smul(&mut self, alpha: Complex) {
        self.mat.smul(alpha);
        self.ret.smul(alpha);
        self.lmix.smul(alpha);
        self.less.smul(alpha);
    }

    /// Copy the components at time step `tstp` of `src` into `self`.
    pub fn memcpy_step(&mut self, tstp: i64, src: &PseudoGreen) {
        memcpy_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (&src.mat, &src.ret, &src.lmix, &src.less),
            tstp,
            self.nt,
        );
    }

    /// Fill the components at time step `tstp` with `v`.
    pub fn memset_step(&mut self, tstp: i64, v: Complex) {
        memset_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            tstp,
            v,
            self.nt,
        );
    }

    /// Zero the components at time step `tstp`; `MATSUBARA` zeroes the
    /// Matsubara component only.
    pub(crate) fn zeros_step(&mut self, tstp: i64) {
        self.memset_step(tstp, Complex::ZERO);
    }

    /// Scale the components at time step `tstp` by `alpha`.
    pub fn smul_step(&mut self, tstp: i64, alpha: Complex) {
        smul_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            tstp,
            alpha,
            self.nt,
        );
    }

    /// Left multiplication by a contour function at time step `tstp`
    /// (row-scoped): at `MATSUBARA` only the Matsubara component is
    /// scaled by `f_0`; at a real-time step only that step is touched,
    /// the lesser blocks are weighted by `f(j)`, the rest by `f(tstp)`,
    /// and the Matsubara component is left unchanged.
    pub fn lmul_cf(&mut self, tstp: i64, f: &TimeFunction) {
        lmul_cf_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (self.size1, self.size2),
            (self.nt, self.ntau),
            tstp,
            f,
            Adjoint::No,
        );
    }

    /// Right multiplication by a contour function at time step `tstp`
    /// (row-scoped): at `MATSUBARA` only the Matsubara component is
    /// scaled by `f_0`; at a real-time step only that step is touched,
    /// the ret blocks are weighted by `f(j)`, the rest by `f(tstp)`,
    /// and the Matsubara component is left unchanged.
    pub fn rmul_cf(&mut self, tstp: i64, f: &TimeFunction) {
        rmul_cf_at(
            (&mut self.mat, &mut self.ret, &mut self.lmix, &mut self.less),
            (self.size1, self.size2),
            (self.nt, self.ntau),
            tstp,
            f,
            Adjoint::No,
        );
    }

    /// Distance between the time step `tstp` of `self` and the one of `g2`.
    pub fn distance_at(&self, g2: &PseudoGreen, tstp: i64) -> f64 {
        self.to_contour().distance_at(&g2.to_contour(), tstp)
    }

    /// Same statistics, grid and block shape as `h`.
    #[cfg(test)]
    pub(crate) fn is_compatible(&self, h: &PseudoGreen) -> bool {
        self.sign == h.sign
            && self.nt == h.nt
            && self.ntau == h.ntau
            && self.size1 == h.size1
            && self.size2 == h.size2
    }
}

/// Extract the timestep `tstp` of a `PseudoGreen`. For the Matsubara
/// axis the returned object carries only the Matsubara component, and its
/// `tstp` field is 0 (the Matsubara step is step 0).
///
/// `g` is the pseudo-particle Green's function.
pub fn pseudo_timestep(g: &PseudoGreen, tstp: i64) -> GreenTimeStep {
    if tstp == MATSUBARA {
        let mut x = GreenTimeStep {
            sign: g.sign,
            tstp: 0,
            ntau: g.ntau,
            size1: g.size1,
            size2: g.size2,
            mat: MatComp::new(g.ntau, g.size1, g.size2, Complex::ZERO),
            ret: RetComp::new(0, g.size1, g.size2, Complex::ZERO),
            lmix: LmixComp::new(0, g.ntau, g.size1, g.size2, Complex::ZERO),
            less: LessComp::new(0, g.size1, g.size2, Complex::ZERO),
        };
        x.mat.raw_mut().copy_from_slice(g.mat.raw());
        x
    } else {
        timestep_at(&g.to_contour(), tstp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    use crate::storage::set_timestep_at;

    /// Deterministic fill: distinct values in every stored block
    /// (content-agnostic asserts).
    fn fill_pseudo(g: &mut PseudoGreen) {
        let (nt, ntau) = (g.nt as i64, g.ntau as i64);
        let b = g.size1 * g.size2;
        let mut k = 0.0f64;
        for m in 0..=ntau {
            for q in 0..b {
                g.mat.block_mut(m as usize)[q] = Complex::new(k, k * 0.5);
                k += 1.0;
            }
        }
        for i in 0..=nt {
            for j in 0..=i {
                for q in 0..b {
                    g.ret.raw_block_at_mut(i, j)[q] = Complex::new(k, -k * 0.25);
                    k += 1.0;
                }
            }
            for m in 0..=ntau {
                for q in 0..b {
                    g.lmix.raw_block_at_mut(i, m)[q] = Complex::new(-k, k * 0.125);
                    k += 1.0;
                }
            }
            for j in i..=nt {
                for q in 0..b {
                    g.less.raw_block_at_mut(i, j)[q] = Complex::new(k * 2.0, k);
                    k += 1.0;
                }
            }
        }
    }

    /// Write the timestep `tstp` back into a `PseudoGreen`; for the
    /// Matsubara axis only the Matsubara component is written.
    fn set_pseudo_timestep(g: &mut PseudoGreen, tstp: i64, x: &GreenTimeStep) {
        if tstp == MATSUBARA {
            g.mat.raw_mut().copy_from_slice(x.mat.raw());
        } else {
            assert_eq!(
                x.tstp as i64, tstp,
                "the time step object carries tstp {}, not {tstp}",
                x.tstp
            );
            let mut gc = g.to_contour();
            set_timestep_at(&mut gc, x);
            g.copy_from_contour(&gc);
        }
    }

    /// The time-step view of every step restores the step exactly after it
    /// was cleared; incompatible statistics are detected.
    #[test]
    fn pseudo_timestep_getset_and_distance() {
        // 6 real-time points and 7 tau points -> nt = 5, ntau = 6, 2x2
        let cc = Contour::new(5, 6, 2, 2, 0.5, 2.0);
        let mut g = PseudoGreen::new(&cc, Sign::Fermi, Complex::ZERO);
        fill_pseudo(&mut g);
        let mut h = g.clone();
        for t in MATSUBARA..=5 {
            let x = pseudo_timestep(&g, t);
            if t != MATSUBARA {
                assert_eq!(x.tstp as i64, t);
            }
            // clearing the step makes the object differ from `g`
            h.zeros_step(t);
            assert!(g.distance_at(&h, t) > 0.0, "step {t} was not cleared");
            // writing the slice back restores it exactly
            set_pseudo_timestep(&mut h, t, &x);
            assert_eq!(g.distance_at(&h, t), 0.0, "step {t}");
        }
        // incompatible statistics
        assert!(!g.is_compatible(&PseudoGreen::new(&cc, Sign::Bose, Complex::ZERO)));
        assert!(g.is_compatible(&PseudoGreen::new(&cc, Sign::Fermi, Complex::ZERO)));
    }
}
