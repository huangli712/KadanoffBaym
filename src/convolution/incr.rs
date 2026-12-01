//
// Project : SuDi (苏堤)
// File    : src/convolution/incr.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : incremental convolution driver
//

//!
//! *Remarks* : *Incremental Convolution*
//!
//! The incremental convolution implements
//!
//! ```math
//! \begin{equation}
//! C^{x} \leftarrow C^{x} + \alpha [A \ast f \ast B]^{x},
//! \end{equation}
//! ```
//!
//! where ``x \in \{M, R, \rceil, <\}``. The target `C` can be a
//! `ContourGreen` or a `GreenTimeStep` (a single time slice). The inputs
//! `A`, `Acc`, `B`, and `Bcc` must be `ContourGreen` objects, because the
//! integrals involve all the earlier time steps. If the contour function `f`
//! is `None`, then `f = 1`.
//!
//! The real-time components are calculated by the same kernels as those of the
//! single time-step driver of the full convolution, with one exception: up to
//! `tstp <= 2k + 2` the lesser component replaces the diagonal block
//! `A^<(t,t)` by `-Acc^<(t,t)^dagger` (see `incr_less_diagcc`), which the
//! full convolution does not.
//!

use crate::complex::Complex;
use crate::types::{ContourGreen, GreenTimeStep, TimeFunction};
use crate::weights::Integrator;

use crate::types::MATSUBARA;

use crate::convolution::check::check_conv_args;
use crate::convolution::incr_convolution_mat;
use crate::convolution::mat::incr_convolution_mat_step;
use crate::convolution::{incr_convolution_less, incr_convolution_less_step};
use crate::convolution::{incr_convolution_lmix, incr_convolution_lmix_step};
use crate::convolution::{incr_convolution_ret, incr_convolution_ret_step};

/// Increment `C` at time step `tstp` by `alpha * [A * f * B]`.
/// If `tstp == MATSUBARA`, only the Matsubara component is changed.
/// Otherwise the retarded, left-mixing, and lesser components at `tstp` are
/// changed.
///
/// `c` is the target `C`, `a` the first operand `A`, `acc` the hermitian
/// conjugate partner of `a`, `b` the second operand `B`, `bcc` the hermitian
/// conjugate partner of `b`, `integ` the integrator (its order `k` is the
/// quadrature order), `beta` the inverse temperature and `h` the real time
/// step.
#[allow(clippy::too_many_arguments)]
pub fn incr_convolution(
    tstp: i64,
    c: &mut ContourGreen,
    a: &ContourGreen,
    acc: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    bcc: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
    alpha: Complex,
) {
    assert!(beta > 0.0);
    assert!(h > 0.0);
    check_conv_args((c.size1, c.size2), a, acc, f, b, bcc);
    if tstp == MATSUBARA {
        incr_convolution_mat(c, a, f, b, integ, beta, alpha);
    } else {
        assert!(tstp >= 0);
        incr_convolution_ret(tstp, c, a, acc, f, b, bcc, integ, h, alpha);
        incr_convolution_lmix(tstp, c, a, acc, f, b, bcc, integ, beta, h, alpha);
        incr_convolution_less(tstp, c, a, acc, f, b, bcc, integ, beta, h, alpha);
    }
}

/// `incr_convolution` with a `GreenTimeStep` target.
///
/// `tstp` is the time step, `c` the target `C`, `acc` the hermitian conjugate
/// partner of `a`, `f` the optional time-dependent factor, `b` the second
/// operand `B`, `bcc` the hermitian conjugate partner of `b`, `integ` the
/// integrator (its order `k` is the quadrature order), `beta` the inverse
/// temperature, `h` the real time step and `alpha` the prefactor of the
/// increment.
#[allow(clippy::too_many_arguments)]
pub fn incr_convolution_step(
    tstp: i64,
    c: &mut GreenTimeStep,
    a: &ContourGreen,
    acc: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    bcc: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
    alpha: Complex,
) {
    assert!(beta > 0.0);
    assert!(h > 0.0);
    check_conv_args((c.size1, c.size2), a, acc, f, b, bcc);
    if tstp == MATSUBARA {
        incr_convolution_mat_step(c, a, f, b, integ, beta, alpha);
    } else {
        assert!(tstp >= 0);
        incr_convolution_ret_step(tstp, c, a, acc, f, b, bcc, integ, h, alpha);
        incr_convolution_lmix_step(
            tstp,
            &mut c.lmix,
            a,
            acc,
            f,
            b,
            bcc,
            integ,
            beta,
            h,
            alpha,
            None,
        );
        incr_convolution_less_step(tstp, c, a, acc, f, b, bcc, integ, beta, h, alpha);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::DenseMat;
    use crate::types::{Contour, Sign};

    use crate::convolution::convolution_ab;
    use crate::equilibrium::from_ham;
    use crate::storage::timestep_at;

    /// A free scalar Green's function on the given grid.
    fn free_green(nt: i64, ntau: i64, beta: f64, h: f64) -> (Contour, ContourGreen) {
        let c = Contour::new(nt, ntau, 1, 1, nt as f64 * h, beta);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g, 0.0, &DenseMat::zeros(1), beta, h);
        (c, g)
    }

    /// The incremental convolution equals the full convolution.
    #[test]
    fn incr_equals_full_convolution() {
        // accumulating incr over every time step (on a zero target) must
        // reproduce the plain convolution in all four components
        let (nt, ntau) = (6i64, 20i64);
        let (beta, h) = (2.0, 0.05);
        let (c, g) = free_green(nt, ntau, beta, h);
        let integ = Integrator::new(3);
        let mut ci = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        incr_convolution(
            MATSUBARA,
            &mut ci,
            &g,
            &g,
            None,
            &g,
            &g,
            &integ,
            beta,
            h,
            Complex::ONE,
        );
        for n in 0..=nt {
            incr_convolution(
                n,
                &mut ci,
                &g,
                &g,
                None,
                &g,
                &g,
                &integ,
                beta,
                h,
                Complex::ONE,
            );
        }
        let mut cf = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut cf, &g, &g, &integ, beta, h);
        for m in 0..=ntau {
            let d = (ci.get_mat(m, 0, 0) - cf.get_mat(m, 0, 0)).abs();
            assert!(d < 1e-13, "mat {m}: {d}");
        }
        for n in 0..=nt {
            for m in 0..=n {
                let d = (ci.get_ret(n, m, 0, 0) - cf.get_ret(n, m, 0, 0)).abs();
                assert!(d < 1e-13, "ret ({n},{m}): {d}");
            }
            for m in 0..=ntau {
                let d = (ci.get_lmix(n, m, 0, 0) - cf.get_lmix(n, m, 0, 0)).abs();
                assert!(d < 1e-13, "lmix ({n},{m}): {d}");
            }
            for m in 0..=n {
                let d = (ci.get_less(m, n, 0, 0) - cf.get_less(m, n, 0, 0)).abs();
                assert!(d < 1e-13, "less ({m},{n}): {d}");
            }
        }
    }

    /// The single-time-step target equals the time step of the full-object
    /// target.
    #[test]
    fn step_target_matches_green_target() {
        let (nt, ntau) = (5i64, 10i64);
        let (beta, h) = (1.0, 0.1);
        let (c, g) = free_green(nt, ntau, beta, h);
        let integ = Integrator::new(2);
        let mut ci = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        incr_convolution(
            3,
            &mut ci,
            &g,
            &g,
            None,
            &g,
            &g,
            &integ,
            beta,
            h,
            Complex::ONE,
        );
        let zero = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut f = timestep_at(&zero, 3);
        incr_convolution_step(
            3,
            &mut f,
            &g,
            &g,
            None,
            &g,
            &g,
            &integ,
            beta,
            h,
            Complex::ONE,
        );
        // the timestep target accumulates the same increments
        for m in 0..=3 {
            let d = (f.get_ret(3, m, 0, 0) - ci.get_ret(3, m, 0, 0)).abs();
            assert!(d < 1e-13, "ret ({m}): {d}");
        }
        for m in 0..=ntau {
            let d = (f.get_lmix(3, m, 0, 0) - ci.get_lmix(3, m, 0, 0)).abs();
            assert!(d < 1e-13, "lmix ({m}): {d}");
        }
        for m in 0..=3 {
            let d = (f.get_less(m, 3, 0, 0) - ci.get_less(m, 3, 0, 0)).abs();
            assert!(d < 1e-13, "less ({m}): {d}");
        }
    }
}
