//
// Project : SuDi (苏堤)
// File    : src/convolution/density.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : equal-time lesser convolution and density matrix of a
//           convolution
//

//!
//! *Remarks* : *Equal-Time Lesser Convolution And Density Matrix*
//!
//! At the real time axis, the equal-time lesser component reads
//!
//! ```math
//! \begin{equation}
//! C^{<}(t,t) = \int^{t}_{0} d\bar{t} A^{R}(t,\bar{t}) f(\bar{t})
//!              B^{<}(\bar{t},t)
//!
//!            + \int^{t}_{0} d\bar{t} A^{<}(t,\bar{t}) f(\bar{t})
//!              B^{A}(\bar{t},t)
//!            - i \int^{\beta}_{0} d\tau A^{\rceil}(t,\tau) f(0^-)
//!              B^{\lceil}(\tau,t).
//! \end{equation}
//! ```
//!
//! At the Matsubara axis, ``C^{M}(\beta)`` is evaluated. The two entries are:
//!
//! * `convolution_les_timediag` returns ``C^{<}(t,t)`` and ``-iC^{M}(\beta)``.
//! * `convolution_density_matrix` returns ``-i`` times the above results, i.e.,
//!   ``-iC^{<}(t,t)`` and ``-C^{M}(\beta)``.
//!
//! Note that the latter differs from `observables::density_matrix`,
//! which evaluates the density matrix of a given Green's function
//! itself rather than of a convolution.
//!

use crate::complex::Complex;
use crate::convolution::{ConvWorkspace, FOp};
use crate::fourier::FftIntegralMethod;
use crate::linalg::{Adjoint, DenseMat};
use crate::types::{ContourGreen, LessComp, MatComp, Sign, SteadyGreen, TimeFunction};
use crate::weights::Integrator;

use crate::types::MATSUBARA;

use crate::convolution::{conv_less_adv_kernel, conv_lmix_rmix_kernel, conv_ret_less_kernel};
use crate::convolution::{conv_mat_at, f0_matrix};
use crate::fourier::integral_transform_to_freq;

/// Calculate the equal-time lesser component `[A * f * B]^<(t,t)` at
/// time step `tstp >= 0`, or `-i [A * f * B]^M(beta)` if
/// `tstp == MATSUBARA`.
///
/// `a` is the first operand `A`, `acc` the hermitian conjugate partner of `a`,
/// `b` the second operand `B`, `bcc` the hermitian conjugate partner of `b`,
/// `integ` the integrator (its order `k` is the quadrature order) and `h` the
/// real time step.
#[allow(clippy::too_many_arguments)]
pub fn convolution_les_timediag(
    tstp: i64,
    a: &ContourGreen,
    acc: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    bcc: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> DenseMat {
    assert!(
        a.size1 == a.size2,
        "equal-time kernels require square blocks"
    );
    assert!(beta > 0.0);
    assert!(h > 0.0);
    let s1 = a.size1;
    let s2 = a.size2;
    if tstp == MATSUBARA {
        let ntau = a.ntau as i64;
        let dtau = beta / ntau as f64;
        let mut tmp = MatComp::new(ntau as usize, s1, s2, Complex::ZERO);
        match f {
            Some(cf) => {
                let mut bt = b.mat.clone();
                bt.lmul(&f0_matrix(cf), Adjoint::No);
                conv_mat_at(ntau, &mut tmp, &a.mat, &bt, integ, a.sign);
            }
            None => conv_mat_at(ntau, &mut tmp, &a.mat, &b.mat, integ, a.sign),
        }
        let mut x = DenseMat::zeros_shape(s1, s2);
        let blk = tmp.block(ntau as usize);
        let c = Complex::new(0.0, -dtau);
        for (xq, bq) in x.raw_mut().iter_mut().zip(blk.iter()) {
            *xq = c * *bq;
        }
        x
    } else {
        assert!(tstp >= 0);
        let mut ws = ConvWorkspace::new(a.size1, a.size2, b.size1, b.size2);
        let fop = match f {
            Some(cf) => FOp::Cf(cf),
            None => FOp::None,
        };
        // one-block target: a scratch less triangle, written at the
        // diagonal (m = tstp) only
        let mut scratch = LessComp::new(tstp as usize, s1, s2, Complex::ZERO);
        // The partial less_adv kernel is used with `diagcc = false`:
        // the density matrix always uses `A^<(t, t)`, no start-up substitution.
        conv_ret_less_kernel(
            &mut scratch,
            (tstp, tstp),
            tstp,
            &a.ret,
            &acc.ret,
            fop,
            &b.less,
            &bcc.less,
            integ,
            Complex::new(h, 0.0),
            &mut ws,
        );
        conv_less_adv_kernel(
            &mut scratch,
            (tstp, tstp),
            tstp,
            &a.less,
            &acc.less,
            fop,
            &b.ret,
            &bcc.ret,
            integ,
            Complex::new(h, 0.0),
            &mut ws,
            false,
        );
        let f0 = f.map(|cf| cf.block(MATSUBARA));
        conv_lmix_rmix_kernel(
            &mut scratch,
            (tstp, tstp),
            tstp,
            &a.lmix,
            f0,
            &bcc.lmix,
            integ,
            a.sign,
            Complex::new(0.0, -(beta / a.ntau as f64)),
        );
        DenseMat::from_slice(s1, s2, scratch.raw_block_at(tstp, tstp))
    }
}

/// Hermitian convenience of `convolution_les_timediag`.
///
/// `tstp` is the time step, `a` the first operand `A`, `f` the optional time-
/// dependent factor, `b` the second operand `B`, `integ` the integrator (its
/// order `k` is the quadrature order), `beta` the inverse temperature and `h`
/// the real time step.
#[allow(clippy::too_many_arguments)]
pub fn convolution_les_timediag_herm(
    tstp: i64,
    a: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> DenseMat {
    convolution_les_timediag(tstp, a, a, f, b, b, integ, beta, h)
}

/// Density matrix of the convolution `A * f * B`: `-i` times
/// `convolution_les_timediag`, i.e. `-i C^<(t,t)` or `-C^M(beta)`.
///
/// `tstp` is the time step, `a` the first operand `A`, `acc` the hermitian
/// conjugate partner of `a`, `b` the second operand `B`, `bcc` the hermitian
/// conjugate partner of `b`, `integ` the integrator (its order `k` is the
/// quadrature order) and `h` the real time step.
#[allow(clippy::too_many_arguments)]
pub fn convolution_density_matrix(
    tstp: i64,
    a: &ContourGreen,
    acc: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    bcc: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> DenseMat {
    let x = convolution_les_timediag(tstp, a, acc, f, b, bcc, integ, beta, h);
    let mut out = DenseMat::zeros_shape(x.nrows(), x.ncols());
    for q in 0..x.raw().len() {
        out.raw_mut()[q] = Complex::new(0.0, -1.0) * x.raw()[q];
    }
    out
}

/// Hermitian convenience of `convolution_density_matrix`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convolution_density_matrix_herm(
    tstp: i64,
    a: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> DenseMat {
    convolution_density_matrix(tstp, a, a, f, b, b, integ, beta, h)
}

/// Density matrix `xi i C^<(0)` of the steady-state convolution
/// `C = A * B` with `C^<(w) = A^<(w) B^A(w) + A^R(w) B^<(w)`. The
/// inputs are transformed on local copies and not changed.
///
/// `a` is the first operand `A`, `b` the second operand `B` and `sign` the
/// statistics (`Sign::Fermi` or `Sign::Bose`).
pub fn steady_convolution_density_matrix(
    a: &SteadyGreen,
    b: &SteadyGreen,
    sign: Sign,
) -> Vec<Complex> {
    assert!(
        a.is_compatible(b),
        "convolution_density_matrix: input mismatch"
    );
    let mut ac = a.clone();
    let mut bc = b.clone();
    integral_transform_to_freq(&mut ac, FftIntegralMethod::Trapez);
    integral_transform_to_freq(&mut bc, FftIntegralMethod::Trapez);
    let d = a.ret.size1;
    let bsz = d * d;
    let nft = a.grid.nft;
    let mut cc = vec![Complex::ZERO; bsz];
    for k in 0..nft as usize {
        let al = &ac.les.freq[k * bsz..(k + 1) * bsz];
        let ar = &ac.ret.freq[k * bsz..(k + 1) * bsz];
        let bl = &bc.les.freq[k * bsz..(k + 1) * bsz];
        let br = &bc.ret.freq[k * bsz..(k + 1) * bsz];
        // C += A^< (B^R)^dagger + A^R B^<
        for i in 0..d {
            for j in 0..d {
                let mut acc = Complex::ZERO;
                for m in 0..d {
                    acc += al[i * d + m] * br[j * d + m].conj();
                    acc += ar[i * d + m] * bl[m * d + j];
                }
                cc[i * d + j] += acc;
            }
        }
    }
    let fac = Complex::new(
        0.0,
        sign.as_i64() as f64 * a.grid.dw * 0.5 / std::f64::consts::PI,
    );
    cc.into_iter().map(|z| fac * z).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    use crate::convolution::convolution_ab;
    use crate::equilibrium::from_ham;

    /// The density matrix of a free convolution equals the diagonal of the full
    /// convolution.
    #[test]
    fn free_density_diagonal_matches_full_convolution() {
        // H = 0, A = B = G: rho(t) = -i [G*G]^<(t,t). Cross-check the
        // real-time branch against the full convolution's diagonal.
        let (nt, ntau) = (6i64, 20i64);
        let (beta, h) = (2.0, 0.05);
        let c = Contour::new(nt, ntau, 1, 1, 1.0, beta);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g, 0.0, &DenseMat::zeros(1), beta, h);
        let integ = Integrator::new(3);
        let mut cf = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut cf, &g, &g, &integ, beta, h);
        for n in 1..=nt {
            let rho = convolution_density_matrix_herm(n, &g, None, &g, &integ, beta, h);
            let want = -Complex::new(0.0, 1.0) * cf.get_less(n, n, 0, 0);
            let got = rho.get(0, 0);
            assert!((got - want).abs() < 1e-13, "n {n}: {got} vs {want}");
        }
    }
}
