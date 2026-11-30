//
// Project : SuDi (苏堤)
// File    : src/dyson/mat.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Matsubara Dyson equation: fixpoint, conjugate gradient, and
//           frequency-domain methods
//

//!
//! *Remarks* : *Matsubara Dyson Equation*
//!
//! Let ``G_0`` be the free Matsubara Green's function of ``H(-i\beta)``.
//! The Matsubara Dyson equation is written as
//!
//! ```math
//! \begin{equation}
//! [1 + F] * G = Q, \quad F = -G_0 * \Sigma, \quad Q = G_0.
//! \end{equation}
//! ```
//!
//! Two methods are supported:
//!
//! * `MatsubaraMethod::Fixpoint`: start from the frequency-domain solution
//!   (`pcf = 5`), then apply the preconditioned residual corrections
//!   ``R = F*G + G - Q``, ``G \to G - P^{-1}R`` for `maxiter` (default 6)
//!   times.
//! * `MatsubaraMethod::Cg`: start from the frequency-domain solution
//!   (`pcf = 3`), then apply the Fletcher-Reeves conjugate gradient method
//!   to the hermitian operator ``A(X) = X + [F*X + X*F^{cc}]/2``, where
//!   ``F^{cc} = -\Sigma * G_0``. The inner product is
//!   ``\langle X,Y \rangle = \sum_r w_r \sum_{ab}``
//!   ``\mathrm{Re}[(X^{\dagger}_r Y_r)_{ab}]``, where ``w_r`` are the
//!   Gregory end weights.
//!
//! The method `MatsubaraMethod::Fourier` solves the equation in the
//! frequency domain with `pcf = 10` oversampling copies and the cubically
//! corrected transform. With ``K = H - \\mu + \\Sigma(i\\omega_n)``, the
//! non-zero modes contribute
//! ``[(i\omega_n - K)^{-1}/(i\omega_n)] K / \beta`` and the bosonic zero
//! mode ``-K^{-1}/\beta``; the free tail ``1/(i\omega_n)`` is treated
//! analytically by the first-order tail correction. The frequency sum
//! includes `2pcf + 1` copies of the basic window, and the number of
//! imaginary time intervals must be even.
//!

use std::f64::consts::PI;

use std::iter::once;

use crate::base::MatsubaraMethod;
use crate::complex::Complex;
use crate::fourier::MatsubaraTables;
use crate::linalg::DenseMat;
use crate::types::{ContourGreen, MatComp, Sign, TimeFunction};
use crate::weights::Integrator;

use crate::types::MATSUBARA;

use crate::base::{matsubara_cg, matsubara_fixpoint};
use crate::convolution::conv_mat;
use crate::equilibrium::{check_hamiltonian, from_ham_mat};
use crate::fourier::first_order_tail;
use crate::linalg::mat_inv;

use crate::dyson::check::check_dyson;

/// Solve the Matsubara Dyson equation
/// `[-d_tau + mu - H] G^M - Sigma^M * G^M = delta(tau)`; only the
/// Matsubara component of `g` is modified.
///
/// `sigma` is the self-energy `Sigma(t,t')`, `h` the Hamiltonian `H(t)`, `beta`
/// the inverse temperature, `solve_order` the solver order `k`, `method` the
/// Matsubara solver, `force_hermitian` whether the Matsubara component is
/// hermitized after the solve, `maxiter` the maximal number of iterations and
/// `tol` the convergence tolerance.
#[allow(clippy::too_many_arguments)]
pub fn dyson_mat(
    g: &mut ContourGreen,
    sigma: &ContourGreen,
    mu: f64,
    h: &TimeFunction,
    beta: f64,
    solve_order: i64,
    method: MatsubaraMethod,
    force_hermitian: bool,
    maxiter: Option<i64>,
    tol: f64,
) {
    check_dyson(g, sigma, h, solve_order);
    check_hamiltonian(h, once(MATSUBARA), g.size1);
    assert!(
        sigma
            .mat
            .raw()
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite()),
        "Sigma is not finite"
    );
    assert!(beta > 0.0, "beta must be positive");
    if let Some(mi) = maxiter {
        assert!(mi >= 0, "maxiter must be nonnegative");
    }

    let integ = Integrator::new(solve_order);
    match method {
        MatsubaraMethod::Fixpoint => {
            dyson_mat_fixpoint(g, sigma, mu, h, beta, &integ, maxiter.unwrap_or(6));
        }
        MatsubaraMethod::Cg => {
            dyson_mat_cg(g, sigma, mu, h, beta, &integ, maxiter.unwrap_or(40), tol);
        }
        MatsubaraMethod::Fourier => {
            dyson_mat_fourier(g, sigma, mu, h, beta, 10, 3);
        }
    }

    if force_hermitian {
        g.mat.force_matsubara_hermitian();
    }
}

/// Return the free Matsubara Green's function `G0` and the kernel
/// `F = -G0 * Sigma` (a test-support export, exercised directly by the
/// integration tests).
///
/// `g` is the Green's function solved for, `sigma` the self-energy
/// `Sigma(t,t')`, `mu` the chemical potential, `h` the Hamiltonian `H(t)`,
/// `beta` the inverse temperature and `integ` the integrator (its order `k` is
/// the solver order).
#[doc(hidden)]
pub fn dyson_mat_kernel(
    g: &ContourGreen,
    sigma: &ContourGreen,
    mu: f64,
    h: &TimeFunction,
    beta: f64,
    integ: &Integrator,
) -> (MatComp, MatComp) {
    let sign = g.sign;
    let d = g.size1;
    let mut g0 = MatComp::new(g.ntau, d, d, Complex::ZERO);
    from_ham_mat(&mut g0, mu, h, beta, sign);
    let mut f = MatComp::new(g.ntau, d, d, Complex::ZERO);
    conv_mat(&mut f, &g0, &sigma.mat, integ, beta, sign);
    f.smul(Complex::new(-1.0, 0.0));
    (g0, f)
}

/// Fixpoint solver.
///
/// `g` is the Green's function solved for, `sigma` the self-energy
/// `Sigma(t,t')`, `mu` the chemical potential, `h` the Hamiltonian `H(t)`,
/// `beta` the inverse temperature, `integ` the integrator (its order `k` is the
/// solver order) and `maxiter` the maximal number of iterations.
pub fn dyson_mat_fixpoint(
    g: &mut ContourGreen,
    sigma: &ContourGreen,
    mu: f64,
    h: &TimeFunction,
    beta: f64,
    integ: &Integrator,
    maxiter: i64,
) {
    let (g0, f) = dyson_mat_kernel(g, sigma, mu, h, beta, integ);
    matsubara_fixpoint(&mut g.mat, &f, &g0, beta, g.sign, integ, maxiter);
}

/// Fletcher-Reeves conjugate gradient solver; returns the number of
/// performed iterations. the parameter list mirrors the reference signature.
///
/// `g` is the Green's function solved for, `sigma` the self-energy
/// `Sigma(t,t')`, `mu` the chemical potential, `h` the Hamiltonian `H(t)`,
/// `beta` the inverse temperature, `integ` the integrator (its order `k` is the
/// solver order), `maxiter` the maximal number of iterations and `tol` the
/// convergence tolerance.
#[allow(clippy::too_many_arguments)]
pub fn dyson_mat_cg(
    g: &mut ContourGreen,
    sigma: &ContourGreen,
    mu: f64,
    h: &TimeFunction,
    beta: f64,
    integ: &Integrator,
    maxiter: i64,
    tol: f64,
) -> i64 {
    let sign = g.sign;
    let d = g.size1;
    let (g0, f) = dyson_mat_kernel(g, sigma, mu, h, beta, integ);
    let mut fcc = MatComp::new(g.ntau, d, d, Complex::ZERO);
    conv_mat(&mut fcc, &sigma.mat, &g0, integ, beta, sign);
    fcc.smul(Complex::new(-1.0, 0.0));

    matsubara_cg(&mut g.mat, &f, &fcc, &g0, beta, sign, integ, maxiter, tol)
}

/// Solve the Matsubara Dyson equation in the frequency domain with `pcf`
/// oversampling copies. The solution is written into the Matsubara component of
/// `g`; only the Matsubara component of `sigma` and only the Matsubara block of
/// `h` are read.
pub(crate) fn dyson_mat_fourier(
    g: &mut ContourGreen,
    sigma: &ContourGreen,
    mu: f64,
    h: &TimeFunction,
    beta: f64,
    pcf: i64,
    order: i64,
) {
    let sign = g.sign;
    let n = g.ntau as i64;
    let d = g.size1;
    assert!(
        n % 2 == 0,
        "the Fourier method needs an even number of imaginary time intervals, got {n}"
    );

    let mut hj = DenseMat::zeros(d);
    let h0 = h.block(MATSUBARA);
    for i in 0..d {
        hj.set(i, i, Complex::new(-mu, 0.0));
    }
    for (hq, h0q) in hj.raw_mut().iter_mut().zip(h0.iter()) {
        *hq += *h0q;
    }
    let m2 = n / 2;
    let one: i64 = if sign == Sign::Fermi { 1 } else { 0 };

    // raw transform of Sigma and the free tail; the corrected
    // frequency values and the accumulation phases go through the
    // twiddle/correction tables (MatsubaraTables)
    let tables = MatsubaraTables::new(n, sign, order);
    let mut sdft = Vec::new();
    tables.dft_into(&sigma.mat, &mut sdft);
    let mut mps = Vec::with_capacity((11 * n) as usize);
    for m in -m2..m2 {
        for p in -pcf..=pcf {
            mps.push(m + p * n);
        }
    }
    let corrs: Vec<_> = mps.iter().map(|&mp| tables.correction(mp)).collect();
    let mut sft = Vec::new();
    tables.ft_into(&sigma.mat, &sdft, beta, &mps, &corrs, &mut sft);

    let mut gmat = vec![vec![Complex::ZERO; d * d]; (n + 1) as usize];
    let id_coeff = {
        let mut v = vec![Complex::ZERO; d * d];
        for i in 0..d {
            v[i * d + i] = Complex::ONE;
        }
        v
    };
    first_order_tail(&mut gmat, &id_coeff, beta, sign);

    let mut z1 = DenseMat::zeros(d);
    for (imp, &mp) in mps.iter().enumerate() {
        let iom = Complex::new(0.0, PI / beta * (2 * mp + one) as f64);
        let sv = &sft[imp];
        z1.set_from(&hj);
        for (zq, sq) in z1.raw_mut().iter_mut().zip(sv.iter()) {
            *zq += *sq;
        }
        let z2 = if sign == Sign::Bose && mp == 0 {
            // the bosonic zero mode, 1/(i omega_n) diverges
            let zinv = mat_inv(&z1);
            zinv.raw().iter().map(|&z| -z).collect()
        } else {
            // 1/(i w - K) - 1/(i w) = [i w (i w - K)]^{-1} K
            let mut a = DenseMat::zeros(d);
            for i in 0..d {
                a.set(i, i, iom);
            }
            for q in 0..d * d {
                a.raw_mut()[q] -= z1.raw()[q];
            }
            let ainv = mat_inv(&a);
            let scale = Complex::ONE / iom;
            let zinv_scaled: Vec<Complex> = ainv.raw().iter().map(|&z| z * scale).collect();
            DenseMat::from_vec(d, d, zinv_scaled)
                .mat_mul(&z1)
                .raw()
                .to_vec()
        };
        let z2: Vec<Complex> = z2.iter().map(|&z| z / Complex::new(beta, 0.0)).collect();
        // e^{-i omega tau_r} = conj(tw[k]), k = (2 mp + one) r mod 2n
        let t = (2 * mp + one).rem_euclid(2 * n) as usize;
        let tw = &tables.tw;
        for (r, blk) in gmat.iter_mut().enumerate() {
            let k = (t * r) % (2 * n as usize);
            let w = tw[k].conj();
            for q in 0..d * d {
                blk[q] += z2[q] * w;
            }
        }
    }

    for (dst, src) in g.mat.raw_mut().chunks_mut(d * d).zip(&gmat) {
        dst.copy_from_slice(src);
    }
    assert!(
        g.mat
            .raw()
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite()),
        "G is not finite"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::Contour;

    /// `f64::max` that lets a NaN operand win (an error made of NaN fails).
    fn nan_max(a: f64, b: f64) -> f64 {
        if b.is_nan() || b > a { b } else { a }
    }

    /// A contour with `nt = 4`, the Green's function, the self-energy, and a
    /// constant 2 x 2 Hamiltonian.
    fn contour_green_sigma_hamiltonian(
        ntau: usize,
    ) -> (Contour, ContourGreen, ContourGreen, TimeFunction) {
        let c = Contour::new(4, ntau as i64, 2, 2, 1.0, 4.0);
        let g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let sigma = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // H = [[-0.4, 0.1i], [-0.1i, 0.6]]
        let mut h = TimeFunction::new(4, 2, 2, Complex::ZERO);
        h.set(MATSUBARA, 0, 0, Complex::new(-0.4, 0.0));
        h.set(MATSUBARA, 0, 1, Complex::new(0.0, 0.1));
        h.set(MATSUBARA, 1, 0, Complex::new(0.0, -0.1));
        h.set(MATSUBARA, 1, 1, Complex::new(0.6, 0.0));
        for t in 0..=4 {
            h.set(t, 0, 0, Complex::new(-0.4, 0.0));
            h.set(t, 0, 1, Complex::new(0.0, 0.1));
            h.set(t, 1, 0, Complex::new(0.0, -0.1));
            h.set(t, 1, 1, Complex::new(0.6, 0.0));
        }
        (c, g, sigma, h)
    }

    /// For Sigma = 0 the Dyson equation returns the free solution:
    /// `dyson_mat` agrees with `from_ham_mat`.
    #[test]
    fn sigma_zero_returns_from_ham_mat() {
        let (beta, mu) = (4.0f64, 0.0);
        for method in [
            MatsubaraMethod::Fixpoint,
            MatsubaraMethod::Cg,
            MatsubaraMethod::Fourier,
        ] {
            let (_c, mut g, sigma, h) = contour_green_sigma_hamiltonian(100);
            dyson_mat(&mut g, &sigma, mu, &h, beta, 5, method, true, None, 1e-12);
            // free reference from from_mat
            let mut want = MatComp::new(100, 2, 2, Complex::ZERO);
            from_ham_mat(&mut want, mu, &h, beta, Sign::Fermi);
            let mut err = 0.0f64;
            for q in 0..want.raw().len() {
                err = nan_max(err, (g.mat.raw()[q] - want.raw()[q]).abs());
            }
            // fixpoint and cg converge to the free solution; the
            // Fourier method carries the pcf = 10 oversampling
            // truncation (~1.16e-4, the same deviation as the reference
            // values)
            let tol = match method {
                MatsubaraMethod::Fourier => 5e-4,
                _ => 1e-10,
            };
            assert!(err < tol, "{method:?}: {err}");
        }
    }

    /// The three methods agree for a smooth hermitian Sigma.
    #[test]
    fn methods_agree_for_smooth_sigma() {
        let (beta, mu) = (4.0f64, 0.0);
        let (_c, _g, mut sigma, _h) = contour_green_sigma_hamiltonian(64);
        // Sigma^M(tau) = exp(-0.8 tau) * [[s0, s1], [s1', 0.7 s0]]
        let s0 = Complex::new(0.3, 0.0);
        let s1 = Complex::new(0.0, -0.15);
        for m in 0..=(sigma.ntau as i64) {
            let tau = m as f64 * beta / sigma.ntau as f64;
            let f = (-(tau * 0.8)).exp();
            sigma.set_mat(m, 0, 0, s0 * Complex::new(f, 0.0));
            sigma.set_mat(m, 1, 1, s0 * Complex::new(f * 0.7, 0.0));
            sigma.set_mat(m, 0, 1, s1 * Complex::new(f, 0.0));
            sigma.set_mat(m, 1, 0, s1.conj() * Complex::new(f, 0.0));
        }
        let mut refs: Vec<MatComp> = Vec::new();
        for method in [
            MatsubaraMethod::Fixpoint,
            MatsubaraMethod::Cg,
            MatsubaraMethod::Fourier,
        ] {
            let (_c, mut g, _sig, hh) = contour_green_sigma_hamiltonian(64);
            dyson_mat(&mut g, &sigma, mu, &hh, beta, 5, method, true, None, 1e-12);
            refs.push(g.mat.clone());
        }
        // fixpoint vs cg agree tightly
        let mut err = 0.0f64;
        for q in 0..refs[0].raw().len() {
            err = nan_max(err, (refs[0].raw()[q] - refs[1].raw()[q]).abs());
        }
        assert!(err < 1e-4, "fixpoint vs cg disagree by {err}");
        // the Fourier method carries its own truncation
        let mut errf = 0.0f64;
        for q in 0..refs[0].raw().len() {
            errf = nan_max(errf, (refs[0].raw()[q] - refs[2].raw()[q]).abs());
        }
        assert!(errf < 5e-3, "fourier vs fixpoint differ by {errf}");
    }
}
