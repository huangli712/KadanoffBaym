// Project : KadanoffBaym
// File    : tests/fourier/integrals.rs
// Purpose : corrected Fourier integrals against analytic results
//

use std::f64::consts::PI;

use kadanoffbaym::fourier::FftDirection;

use kadanoffbaym::fourier::{
    adft_func, dft_boundary_correction, dft_coefficients_cubic, dft_coefficients_linear, dft_cplx,
    fft, matsubara_dft, matsubara_ft_direct,
};

use kadanoffbaym::linalg::{DenseMat, expm, mat_inv};

use super::tutil::{check_order_gate, is_release, nan_max};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{MatComp, Sign};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn exact_cexp(omega: f64, nu: f64, a: f64, b: f64) -> Complex {
    if omega + nu == 0.0 {
        Complex::new(b - a, 0.0)
    } else {
        (Complex::from_polar(1.0, (omega + nu) * b) - Complex::from_polar(1.0, (omega + nu) * a))
            / Complex::new(0.0, omega + nu)
    }
}

fn exact_exp(omega: f64, a: f64, b: f64) -> Complex {
    ((Complex::new(-1.0, omega) * Complex::new(b, 0.0)).exp()
        - (Complex::new(-1.0, omega) * Complex::new(a, 0.0)).exp())
        / Complex::new(-1.0, omega)
}

/// Linearly corrected DFT built from the public correction
/// coefficients .
fn linear_correction(omega: f64, a: f64, b: f64, v: &[Complex]) -> Complex {
    let n = v.len() - 1;
    let delta = (b - a) / n as f64;
    let (w, alpha) = dft_coefficients_linear(omega * delta);
    let s: Complex = (0..=n).fold(Complex::ZERO, |acc, j| {
        acc + Complex::from_polar(1.0, j as f64 * omega * delta) * v[j]
    });
    Complex::new(delta, 0.0)
        * Complex::from_polar(1.0, omega * a)
        * (s * Complex::new(w, 0.0)
            + alpha[0] * v[0]
            + Complex::from_polar(1.0, omega * (b - a)) * alpha[0].conj() * v[n])
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// Cubically corrected DFT without the endpoint correction (mutant,
/// reference `mutant_correction`).
fn mutant_correction(omega: f64, a: f64, b: f64, v: &[Complex]) -> Complex {
    let n = v.len() - 1;
    let delta = (b - a) / n as f64;
    let (w, _) = dft_coefficients_cubic(omega * delta);
    let s: Complex = (0..=n).fold(Complex::ZERO, |acc, j| {
        acc + Complex::from_polar(1.0, j as f64 * omega * delta) * v[j]
    });
    Complex::new(delta, 0.0) * Complex::from_polar(1.0, omega * a) * s * Complex::new(w, 0.0)
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn correction_coefficients_finite() {
    for t in [
        0.0f64, 1e-8, -1e-8, 0.049999, 0.050001, -0.049999, -0.050001, 0.7, -0.7, 3.0,
    ] {
        let (w, a) = dft_coefficients_cubic(t);
        assert!(
            w.is_finite() && a.len() == 4 && a.iter().all(|z| z.re.is_finite() && z.im.is_finite())
        );
        let (w1, a1) = dft_coefficients_linear(t);
        assert!(
            w1.is_finite()
                && a1.len() == 2
                && a1.iter().all(|z| z.re.is_finite() && z.im.is_finite())
        );
        assert_eq!(a1[1], Complex::ZERO);
    }
}

#[test]
fn dft_boundary_correction_omega_zero() {
    let e: Vec<Complex> = (1..=8).map(|i| Complex::new(i as f64, 0.0)).collect();
    let (c, w) = dft_boundary_correction(0.0, 0.1, 0.0, 0.7, &e);
    assert!(c.re.is_finite() && c.im.is_finite() && w.is_finite());
    // at omega = 0: alpha = (-2/3, 7/24, -1/6, 1/24), both ends real
    let alpha = [-2.0 / 3.0, 7.0 / 24.0, -1.0 / 6.0, 1.0 / 24.0];
    let mut want = Complex::ZERO;
    for j in 0..4usize {
        want += Complex::new(alpha[j], 0.0) * (e[j] + e[7 - j]);
    }
    assert!((c - want).abs() < 1e-14, "{c} vs {want}");
}

#[test]
fn dft_cplx_analytic_integrals() {
    let (a, b) = (0.0f64, 4.0);
    // exponential
    let t = linspace(a, b, 65);
    for omega in [0.0f64, 0.7, -2.3, 10.0] {
        let v: Vec<Complex> = t.iter().map(|&x| Complex::new((-x).exp(), 0.0)).collect();
        let (r, e) = dft_cplx(omega, a, b, &v);
        let ex = exact_exp(omega, a, b);
        assert!((r - ex).abs() < 1e-6, "omega {omega}: {r} vs {ex}");
        assert!(
            (r - ex).abs() <= e.abs(),
            "estimate not conservative, omega {omega}"
        );
    }
    // constant is exact up to rounding
    let ones = vec![Complex::ONE; 65];
    assert!((dft_cplx(0.0, a, b, &ones).0 - Complex::new(4.0, 0.0)).abs() < 1e-13);
    assert!((dft_cplx(1.3, a, b, &ones).0 - exact_cexp(1.3, 0.0, a, b)).abs() < 1e-6);
    // two frequencies
    let t = linspace(a, b, 129);
    let v: Vec<Complex> = t
        .iter()
        .map(|&x| Complex::from_polar(1.0, 2.0 * x) + Complex::from_polar(1.0, -3.0 * x).scale(0.5))
        .collect();
    let ex = exact_cexp(0.4, 2.0, a, b) + exact_cexp(0.4, -3.0, a, b).scale(0.5);
    assert!((dft_cplx(0.4, a, b, &v).0 - ex).abs() < 1e-5);
}

#[test]
fn dft_cplx_nineteen_works() {
    let (a, b) = (0.0f64, 4.0);
    assert!(
        (dft_cplx(0.0, a, b, &vec![Complex::ONE; 19]).0 - Complex::new(4.0, 0.0)).abs() < 1e-12
    );
}

#[test]
fn cubic_beats_linear() {
    let (a, b, omega) = (0.0f64, 1.0, 0.7);
    let ex = exact_exp(omega, a, b);
    for n in [32usize, 64] {
        let t = linspace(a, b, n + 1);
        let v: Vec<Complex> = t.iter().map(|&x| Complex::new((-x).exp(), 0.0)).collect();
        let ec = (dft_cplx(omega, a, b, &v).0 - ex).abs();
        let el = (linear_correction(omega, a, b, &v) - ex).abs();
        assert!(ec < 1e-3 * el, "n {n}: cubic {ec} vs linear {el}");
    }
}

#[test]
fn plain_dft_comparison_with_fft() {
    // at the grid frequencies omega = 2 pi k / (N delta) the plain sum
    // is a DFT
    let (n, a, b) = (32usize, 0.0f64, 2.0);
    let delta = (b - a) / n as f64;
    let t = linspace(a, b, n + 1);
    let v: Vec<Complex> = t
        .iter()
        .map(|&x| Complex::new((-x).exp() * (3.0 * x).cos(), 0.0) + Complex::new(0.0, x))
        .collect();
    let first: Vec<Complex> = v[..n].to_vec();
    let y = fft(&first, FftDirection::Backward);
    for k in [0usize, 3, 17] {
        let omega = 2.0 * PI * k as f64 / (n as f64 * delta);
        let (r, _) = dft_cplx(omega, a, b, &v);
        let mut endpoints = Vec::new();
        endpoints.extend_from_slice(&v[0..4]);
        endpoints.extend_from_slice(&v[n - 3..=n]);
        let (c, w) = dft_boundary_correction(omega, delta, a, b, &endpoints);
        let plain = (r / (Complex::new(delta, 0.0) * Complex::from_polar(1.0, omega * a)) - c)
            / Complex::new(w, 0.0);
        assert!(
            (plain - (y[k] + v[n])).abs() < 1e-11 * n as f64,
            "k {k}: {plain} vs {}",
            y[k] + v[n]
        );
    }
}

#[test]
fn adaptive_fourier_integral() {
    let ex = Complex::new(PI.sqrt() * (-0.7f64 * 0.7 / 4.0).exp(), 0.0);
    let f = |x: f64| (-x * x).exp();
    let (r, e) = adft_func(f, 0.7, -5.0, 5.0, 32, 64);
    assert!((r - ex).abs() < 1e-10, "{r} vs {ex}");
    assert!(e.re.is_finite() && e.im.is_finite());
    // more panels are more accurate
    let (r1, _) = adft_func(f, 0.7, -5.0, 5.0, 18, 3);
    let (r2, _) = adft_func(f, 0.7, -5.0, 5.0, 18, 40);
    assert!((r2 - ex).abs() < (r1 - ex).abs());
    // a single panel is dft_cplx on the whole interval
    let t = linspace(-5.0, 5.0, 19);
    let v: Vec<Complex> = t
        .iter()
        .map(|&x| Complex::new((-x * x).exp(), 0.0))
        .collect();
    let (r_single, _) = adft_func(f, 0.7, -5.0, 5.0, 18, 1);
    assert!((r_single - dft_cplx(0.7, -5.0, 5.0, &v).0).abs() < 1e-14);
    // the default arguments are executable
    let (r, _) = adft_func(f, 0.7, -5.0, 5.0, 18, 100);
    assert!((r - ex).abs() < 1e-10);
}

#[test]
fn release_convergence_order_gates() {
    if !is_release() {
        return;
    }
    let (a, b) = (0.0f64, 1.0);
    let ns: Vec<i64> = vec![32, 64, 128, 256];
    for omega in [0.7f64, 5.0] {
        let ex = exact_exp(omega, a, b);
        let grid = |n: usize| -> Vec<Complex> {
            let t = linspace(a, b, n + 1);
            t.iter().map(|&x| Complex::new((-x).exp(), 0.0)).collect()
        };
        let ec: Vec<f64> = ns
            .iter()
            .map(|&n| (dft_cplx(omega, a, b, &grid(n as usize)).0 - ex).abs())
            .collect();
        let el: Vec<f64> = ns
            .iter()
            .map(|&n| (linear_correction(omega, a, b, &grid(n as usize)) - ex).abs())
            .collect();
        let em: Vec<f64> = ns
            .iter()
            .map(|&n| (mutant_correction(omega, a, b, &grid(n as usize)) - ex).abs())
            .collect();
        assert!(
            check_order_gate(&ns, &ec, 4.0, 1e-10, 1e-13, 0.3).ok,
            "cubic {omega}"
        );
        assert!(
            check_order_gate(&ns, &el, 2.0, 1e-5, 1e-13, 0.3).ok,
            "linear {omega}"
        );
        // the mutant without the endpoint correction is rejected
        assert!(
            !check_order_gate(&ns, &em, 4.0, 1e-10, 1e-13, 0.3).ok,
            "mutant {omega}"
        );
        // the error estimate decreases with the grid
        let ee: Vec<f64> = ns
            .iter()
            .map(|&n| dft_cplx(omega, a, b, &grid(n as usize)).1.abs())
            .collect();
        for w in ee.windows(2) {
            assert!(w[1] < w[0], "estimate not decreasing: {ee:?}");
        }
    }
}

#[test]
fn corrected_dft_core() {
    // Fourier transform of A(tau) = exp(-tau K) with a non-hermitian,
    // non-normal 2 x 2 K:
    // int_0^beta dtau e^{i w tau} A(tau) = (i w - K)^{-1} (xi e^{-beta K} - I)
    let mut kmat = DenseMat::zeros(2);
    kmat.set(0, 0, Complex::new(0.7, 0.0));
    kmat.set(0, 1, Complex::new(0.3, 0.2));
    kmat.set(1, 0, Complex::new(-0.1, 0.4));
    kmat.set(1, 1, Complex::new(-0.5, 0.0));
    let beta = 4.0f64;
    for &sign in &[Sign::Fermi, Sign::Bose] {
        let xi = sign.as_i64() as f64;
        let one: i64 = if sign == Sign::Fermi { 1 } else { 0 };
        for &n_int in &[64usize, 128] {
            let mut a = MatComp::new(n_int, 2, 2, Complex::ZERO);
            for m in 0..=(n_int as i64) {
                let t = m as f64 * (beta / n_int as f64);
                let mut arg = kmat.clone();
                for q in 0..4 {
                    arg.raw_mut()[q] *= Complex::new(-t, 0.0);
                }
                a.block_mut(m as usize).copy_from_slice(expm(&arg).raw());
            }
            let mdft = matsubara_dft(&a, sign);
            let mut err = 0.0f64;
            for &n in &[
                -3 * (n_int as i64) - 1,
                -(n_int as i64),
                -2,
                0,
                1,
                7,
                (n_int as i64) / 2,
                2 * (n_int as i64) + 3,
            ] {
                let w = (2 * n + one) as f64 * PI / beta;
                // exact = (i w I - K)^{-1} (xi e^{-beta K} - I)
                let mut ebk = kmat.clone();
                for q in 0..4 {
                    ebk.raw_mut()[q] *= Complex::new(-beta, 0.0);
                }
                let ebk = expm(&ebk);
                let mut rhs = DenseMat::zeros(2);
                for i in 0..2 {
                    for j in 0..2 {
                        let v = ebk.get(i, j) * Complex::new(xi, 0.0);
                        rhs.set(i, j, v - if i == j { Complex::ONE } else { Complex::ZERO });
                    }
                }
                let mut lw = DenseMat::zeros(2);
                for i in 0..2 {
                    for j in 0..2 {
                        let diag = if i == j {
                            Complex::new(0.0, w)
                        } else {
                            Complex::ZERO
                        };
                        lw.set(i, j, diag - kmat.get(i, j));
                    }
                }
                let exact = mat_inv(&lw).mat_mul(&rhs);
                let num = matsubara_ft_direct(n, &a, &mdft, sign, beta, 3);
                let d: f64 = (0..4)
                    .map(|q| (num[q] - exact.raw()[q]).abs().powi(2))
                    .sum();
                err = nan_max(err, d.sqrt());
            }
            // fourth order corrected DFT
            let tol = if n_int == 64 { 2e-6 } else { 2e-7 };
            assert!(err < tol, "sign {xi:?} N {n_int}: {err}");

            // without the boundary correction the error is much larger
            let w1 = (2 + one) as f64 * PI / beta;
            let mut ebk = kmat.clone();
            for q in 0..4 {
                ebk.raw_mut()[q] *= Complex::new(-beta, 0.0);
            }
            let ebk = expm(&ebk);
            let mut rhs = DenseMat::zeros(2);
            for i in 0..2 {
                for j in 0..2 {
                    let v = ebk.get(i, j) * Complex::new(xi, 0.0);
                    rhs.set(i, j, v - if i == j { Complex::ONE } else { Complex::ZERO });
                }
            }
            let mut lw = DenseMat::zeros(2);
            for i in 0..2 {
                for j in 0..2 {
                    let diag = if i == j {
                        Complex::new(0.0, w1)
                    } else {
                        Complex::ZERO
                    };
                    lw.set(i, j, diag - kmat.get(i, j));
                }
            }
            let exact1 = mat_inv(&lw).mat_mul(&rhs);
            let num0 = matsubara_ft_direct(1, &a, &mdft, sign, beta, 0);
            let d: f64 = (0..4)
                .map(|q| (num0[q] - exact1.raw()[q]).abs().powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(d > 1e-3, "uncorrected error {d}");
        }
    }
}
