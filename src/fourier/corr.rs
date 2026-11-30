//
// Project : SuDi (苏堤)
// File    : src/fourier/corr.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : cubically corrected discrete Fourier transform
//

//!
//! *Remarks* : *Cubically Corrected Discrete Fourier Transform*
//!
//! For a function ``f(t)`` given on an equidistant grid ``t_r = r\delta``
//! (``r = 0, \cdots, N``), the Fourier integral
//!
//! ```math
//! \begin{equation}
//! I(\omega) = \int^{N\delta}_0 dt\ e^{i\omega t} f(t)
//! \end{equation}
//! ```
//!
//! is approximated by piecewise cubic interpolation of ``f(t)``, which
//! yields
//!
//! ```math
//! \begin{equation}
//! I(\omega) \approx \delta \left\{
//!     W(\theta) \sum^{N}_{r=0} e^{i\omega t_r} f_r
//!     + \sum^{3}_{j=0} \left[
//!         \alpha_j(\theta) f_j
//!         + e^{i\omega N\delta} \alpha^{*}_j(\theta) f_{N-j}
//!     \right]
//! \right\},
//! \end{equation}
//! ```
//!
//! where ``\theta = \omega\delta``, ``W(\theta)`` is the correction factor
//! and ``\alpha_j(\theta)`` are the boundary terms. For Matsubara frequencies
//! ``e^{i\omega_n \beta} = \xi``.
//!
//! *References* :
//!
//! W. H. Press et al., Numerical Recipes 3rd Edition, Section 13.9.
//!

use crate::complex::Complex;

/// Correction factor `W(theta)` and boundary terms `(a0, a1)` of the
/// linearly corrected DFT (`a1 = 0`); series expansions for
/// `|theta| < 0.05`.
pub fn dft_coefficients_linear(theta: f64) -> (f64, [Complex; 2]) {
    assert!(theta.is_finite(), "theta must be finite");
    let (corfac, ar, ai) = if theta.abs() < 5.0e-2 {
        let th2 = theta * theta;
        let th4 = th2 * th2;
        let th6 = th4 * th2;
        let corfac = 1.0 - th2 / 12.0 + th4 / 360.0 - th6 / 20160.0;
        let ar = -0.5 + th2 / 24.0 - th4 / 720.0 + th6 / 40320.0;
        let ai = theta * (1.0 / 6.0 - th2 / 120.0 + th4 / 5040.0 - th6 / 362880.0);
        (corfac, ar, ai)
    } else {
        let cth = theta.cos();
        let sth = theta.sin();
        let th2 = theta * theta;
        let corfac = 2.0 * (1.0 - cth) / th2;
        let ar = (cth - 1.0) / th2;
        let ai = (theta - sth) / th2;
        (corfac, ar, ai)
    };
    (corfac, [Complex::new(ar, ai), Complex::ZERO])
}

/// Correction factor `W(theta)` and boundary terms `(a0, .., a3)` of
/// the cubically corrected DFT; series expansions for
/// `|theta| < 0.05`.
pub fn dft_coefficients_cubic(theta: f64) -> (f64, [Complex; 4]) {
    assert!(theta.is_finite(), "theta must be finite");
    if theta.abs() < 5.0e-2 {
        let t = theta;
        let t2 = t * t;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let corfac = 1.0 - (11.0 / 720.0) * t4 + (23.0 / 15120.0) * t6;
        let ar0 = -2.0 / 3.0 + t2 / 45.0 + (103.0 / 15120.0) * t4 - (169.0 / 226800.0) * t6;
        let ar1 = 7.0 / 24.0 - (7.0 / 180.0) * t2 + (5.0 / 3456.0) * t4 - (7.0 / 259200.0) * t6;
        let ar2 = -1.0 / 6.0 + t2 / 45.0 - (5.0 / 6048.0) * t4 + t6 / 64800.0;
        let ar3 = 1.0 / 24.0 - t2 / 180.0 + (5.0 / 24192.0) * t4 - t6 / 259200.0;
        let ai0 =
            t * (2.0 / 45.0 + (2.0 / 105.0) * t2 - (8.0 / 2835.0) * t4 + (86.0 / 467775.0) * t6);
        let ai1 = t * (7.0 / 72.0 - t2 / 168.0 + (11.0 / 72576.0) * t4 - (13.0 / 5987520.0) * t6);
        let ai2 = t * (-7.0 / 90.0 + t2 / 210.0 - (11.0 / 90720.0) * t4 + (13.0 / 7484400.0) * t6);
        let ai3 =
            t * (7.0 / 360.0 - t2 / 840.0 + (11.0 / 362880.0) * t4 - (13.0 / 29937600.0) * t6);
        (
            corfac,
            [
                Complex::new(ar0, ai0),
                Complex::new(ar1, ai1),
                Complex::new(ar2, ai2),
                Complex::new(ar3, ai3),
            ],
        )
    } else {
        let cth = theta.cos();
        let sth = theta.sin();
        let ctth = cth * cth - sth * sth;
        let stth = 2.0 * sth * cth;
        let th2 = theta * theta;
        let th4 = th2 * th2;
        let tmth2 = 3.0 - th2;
        let spth2 = 6.0 + th2;
        let sth4i = 1.0 / (6.0 * th4);
        let tth4i = 2.0 * sth4i;
        let corfac = tth4i * spth2 * (3.0 - 4.0 * cth + ctth);
        let ar0 = sth4i * (-42.0 + 5.0 * th2 + spth2 * (8.0 * cth - ctth));
        let ai0 = sth4i * (theta * (-12.0 + 6.0 * th2) + spth2 * stth);
        let ar1 = sth4i * (14.0 * tmth2 - 7.0 * spth2 * cth);
        let ai1 = sth4i * (30.0 * theta - 5.0 * spth2 * sth);
        let ar2 = tth4i * (-4.0 * tmth2 + 2.0 * spth2 * cth);
        let ai2 = tth4i * (-12.0 * theta + 2.0 * spth2 * sth);
        let ar3 = sth4i * (2.0 * tmth2 - spth2 * cth);
        let ai3 = sth4i * (6.0 * theta - spth2 * sth);
        (
            corfac,
            [
                Complex::new(ar0, ai0),
                Complex::new(ar1, ai1),
                Complex::new(ar2, ai2),
                Complex::new(ar3, ai3),
            ],
        )
    }
}

/// Boundary correction of the cubically corrected DFT on the interval
/// `[a, b]`, i.e., `sum_j alpha_j f_j` plus the mirrored sum
/// `e^{i omega (b-a)} sum_j conj(alpha_j) f_{N-j}`, with the correction
/// factor `W(omega delta)`.
/// `endpoints[j] = f_j` and `endpoints[7 - j] = f_{N-j}`
/// (j = 0, .., 3).
pub fn dft_boundary_correction(
    omega: f64,
    delta: f64,
    a: f64,
    b: f64,
    endpoints: &[Complex],
) -> (Complex, f64) {
    assert_eq!(
        endpoints.len(),
        8,
        "endpoints must contain 8 points, got {}",
        endpoints.len()
    );
    assert!(delta > 0.0, "delta must be positive");
    assert!(b > a, "b must be larger than a");
    assert!(omega.is_finite(), "omega must be finite");
    let (corfac, alpha) = dft_coefficients_cubic(omega * delta);
    let mut cl = Complex::ZERO;
    let mut cr = Complex::ZERO;
    for j in 0..4usize {
        cl += endpoints[j] * alpha[j];
        cr += endpoints[7 - j] * alpha[j].conj();
    }
    cr *= Complex::from_polar(1.0, omega * (b - a));
    (cl + cr, corfac)
}

/// Cubically corrected DFT of a single panel: an approximation to
/// `int_a^b dt e^{i w t} f(t)` with the error estimate given by the
/// difference to the result obtained with every second point.
pub(crate) fn dft_panel(w: f64, a: f64, b: f64, f: &[Complex]) -> (Complex, Complex) {
    let n = f.len() - 1;
    assert!(
        n > 16 && n.is_multiple_of(2) && b > a,
        "dft_panel: wrong input, n = {n}, [{a}, {b}]"
    );
    let delta = (b - a) / n as f64;
    let theta = w * delta;

    let ep1 = [f[0], f[1], f[2], f[3], f[n - 3], f[n - 2], f[n - 1], f[n]];
    let (endcor, corfac) = dft_boundary_correction(w, delta, a, b, &ep1);
    let ep2 = [f[0], f[2], f[4], f[6], f[n - 6], f[n - 4], f[n - 2], f[n]];
    let (endcor2, corfac2) = dft_boundary_correction(w, 2.0 * delta, a, b, &ep2);

    // discrete Fourier transform, every second point first
    let mut res2 = Complex::ZERO;
    for j in (0..=n).step_by(2) {
        res2 += Complex::from_polar(1.0, j as f64 * theta) * f[j];
    }
    let mut res = res2;
    for j in (1..n).step_by(2) {
        res += Complex::from_polar(1.0, j as f64 * theta) * f[j];
    }

    let expfac = Complex::new(delta, 0.0) * Complex::from_polar(1.0, w * a);
    res = (res * Complex::new(corfac, 0.0) + endcor) * expfac;
    res2 = (res2 * Complex::new(corfac2, 0.0) + endcor2) * expfac.scale(2.0);

    (res, res - res2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The power series of the correction coefficients matches the closed form
    /// up to its convergence boundary.
    #[test]
    fn series_matches_closed_form_at_boundary() {
        // the series (|theta| < 0.05) and the closed form must agree at
        // the switch point: evaluate the double next to +-0.05 on the
        // series side and +-0.05 itself on the closed-form side (the
        // closed form loses ~6 digits to cancellation, hence 1e-9)
        for sw in [0.05f64, -0.05] {
            let below = f64::from_bits(sw.to_bits() - 1);
            assert!(below.abs() < 0.05);
            let (c, a) = dft_coefficients_cubic(below);
            let (c2, a2) = dft_coefficients_cubic(sw);
            assert!((c - c2).abs() < 1e-9, "th {sw}: {c} vs {c2}");
            for j in 0..4 {
                assert!(
                    (a[j] - a2[j]).abs() < 1e-9,
                    "th {sw}: a[{j}] {} vs {}",
                    a[j],
                    a2[j]
                );
            }
            // the linear correction has no cancellation problem
            let (l, l2) = (dft_coefficients_linear(below), dft_coefficients_linear(sw));
            assert!((l.0 - l2.0).abs() < 1e-13, "th {sw}: {} vs {}", l.0, l2.0);
            assert!(
                (l.1[0] - l2.1[0]).abs() < 1e-13,
                "th {sw}: {} vs {}",
                l.1[0],
                l2.1[0]
            );
        }
    }

    /// The coefficients at zero and at a large argument match their closed
    /// forms.
    #[test]
    fn coefficients_zero_and_large_theta() {
        // W(0) = 1
        let (c, a) = dft_coefficients_cubic(0.0);
        assert!((c - 1.0).abs() < 1e-15);
        // the real parts of the cubic boundary terms at theta = 0
        let want_re = [-2.0 / 3.0, 7.0 / 24.0, -1.0 / 6.0, 1.0 / 24.0];
        for j in 0..4 {
            assert!((a[j].re - want_re[j]).abs() < 1e-15, "a[{j}].re");
            assert!(a[j].im.abs() < 1e-15, "a[{j}].im");
        }
        let (c1, a1) = dft_coefficients_linear(0.0);
        assert!((c1 - 1.0).abs() < 1e-15);
        assert!((a1[0].re + 0.5).abs() < 1e-15 && a1[0].im.abs() < 1e-15);
        assert!(a1[1] == Complex::ZERO);
        // large theta: the corrected DFT stays exact for a cubic on a unit
        // grid (theta = omega delta = 1.7)
        let (w, n) = (1.7f64, 8usize);
        let f = |t: f64| Complex::new(t * t * t + 2.0 * t * t - t + 0.5, 0.0);
        let mut sum = Complex::ZERO;
        for r in 0..=n {
            sum += Complex::from_polar(1.0, w * r as f64) * f(r as f64);
        }
        let ep = [
            f(0.0),
            f(1.0),
            f(2.0),
            f(3.0),
            f(5.0),
            f(6.0),
            f(7.0),
            f(8.0),
        ];
        let (endcor, corfac) = dft_boundary_correction(w, 1.0, 0.0, n as f64, &ep);
        let got = sum.scale(corfac) + endcor;
        // exact antiderivative of e^{i w t} p(t) for the cubic p
        let iw = Complex::new(0.0, w);
        let dp = |t: f64| Complex::new(3.0 * t * t + 4.0 * t - 1.0, 0.0);
        let d2p = |t: f64| Complex::new(6.0 * t + 4.0, 0.0);
        let d3p = Complex::new(6.0, 0.0);
        let anti = |t: f64| {
            Complex::from_polar(1.0, w * t)
                * (f(t) / iw - dp(t) / (iw * iw) + d2p(t) / (iw * iw * iw)
                    - d3p / (iw * iw * iw * iw))
        };
        let want = anti(n as f64) - anti(0.0);
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }

    /// The panel integral of an exponential matches the closed form.
    #[test]
    fn panel_integral_of_exponential() {
        // int_0^10 e^{i w t} e^{-t} dt = (1 - e^{-10(1 - i w)}) / (1 - i w)
        let (a, b, n) = (0.0f64, 10.0f64, 200usize);
        let f: Vec<Complex> = (0..=n)
            .map(|j| Complex::new((-(a + (b - a) * j as f64 / n as f64)).exp(), 0.0))
            .collect();
        for w in [0.0f64, 0.5, 3.7, -2.2] {
            let (res, err) = dft_panel(w, a, b, &f);
            let want = (Complex::ONE - (-Complex::new(10.0, 0.0) * Complex::new(1.0, -w)).exp())
                / Complex::new(1.0, -w);
            assert!(
                (res - want).abs() < 1e-6,
                "w {w}: {res} vs {want} (err est {err})"
            );
        }
    }

    /// A non-finite argument is rejected by the cubic coefficients.
    #[test]
    #[should_panic(expected = "theta must be finite")]
    fn rejects_dft_coefficients_cubic_nan() {
        let _ = dft_coefficients_cubic(f64::NAN);
    }

    /// A non-finite argument is rejected by the linear coefficients.
    #[test]
    #[should_panic(expected = "theta must be finite")]
    fn rejects_dft_coefficients_linear_inf() {
        let _ = dft_coefficients_linear(f64::INFINITY);
    }

    /// Fewer than eight endpoint values are rejected.
    #[test]
    #[should_panic(expected = "endpoints must contain 8 points, got 7")]
    fn rejects_dft_boundary_correction_seven_endpoints() {
        let e: Vec<Complex> = (1..=7).map(|i| Complex::new(i as f64, 0.0)).collect();
        let _ = dft_boundary_correction(0.0, 0.1, 0.0, 0.7, &e);
    }

    /// A zero grid step is rejected.
    #[test]
    #[should_panic(expected = "delta must be positive")]
    fn rejects_dft_boundary_correction_zero_delta() {
        let e: Vec<Complex> = (1..=8).map(|i| Complex::new(i as f64, 0.0)).collect();
        let _ = dft_boundary_correction(0.0, 0.0, 0.0, 0.7, &e);
    }

    /// Equal bounds are rejected.
    #[test]
    #[should_panic(expected = "b must be larger than a")]
    fn rejects_dft_boundary_correction_equal_bounds() {
        let e: Vec<Complex> = (1..=8).map(|i| Complex::new(i as f64, 0.0)).collect();
        let _ = dft_boundary_correction(0.0, 0.1, 0.7, 0.7, &e);
    }
}
