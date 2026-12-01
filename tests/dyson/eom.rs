// Project : KadanoffBaym
// File    : tests/dyson/eom.rs
// Purpose : equation-of-motion residuals of the Dyson solution, formed
//           with the public derivatives and convolutions
//

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::convolution::{incr_convolution_lmix, incr_convolution_ret};
use kadanoffbaym::dyson::dyson;
use kadanoffbaym::math::{deriv1_element, deriv1_lmix, deriv2_element};
use kadanoffbaym::weights::Integrator;

use super::tutil::{
    check_order_gate, embed_sigma, is_release, nan_max, test_hamiltonian_a, test_hamiltonian_b,
    test_interaction,
};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const NT: i64 = 12;
const NTAU: i64 = 24;
const BETA: f64 = 2.0;
const MU: f64 = 0.1;

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// `H(t) - mu` at the time step `t`.
fn shifted_hamiltonian(ham: &TimeFunction, t: i64, mu: f64) -> DenseMat {
    let d = (ham.block(t).len() as f64).sqrt() as usize;
    let mut m = DenseMat::from_slice(d, d, ham.block(t));
    for i in 0..d {
        m.set(i, i, m.get(i, i) - Complex::new(mu, 0.0));
    }
    m
}

/// The time-dependent Hamiltonian `H(t) = Ha + a(t) Hb` with
/// `a(t) = 0.3 cos(1.7 t)` at the Matsubara slot (`t = 0`) and at every
/// real time step up to `nt`.
fn time_dependent_hamiltonian(nt: i64, h: f64) -> TimeFunction {
    let (ha, hb) = (test_hamiltonian_a(), test_hamiltonian_b());
    let d = ha.nrows();
    let mut ham = TimeFunction::new(nt as usize, d, d, Complex::ZERO);
    for t in -1..=nt {
        let a = 0.3 * (1.7 * t.max(0) as f64 * h).cos();
        for i in 0..d {
            for j in 0..d {
                ham.set(t, i, j, ha.get(i, j) + hb.get(i, j).scale(a));
            }
        }
    }
    ham
}

/// The Dyson solution of the order `k` on the grid `(NT, NTAU)` with the
/// time step `h`, the time-dependent Hamiltonian and the self-energy of
/// the embedded model: the Hamiltonian, the self-energy and the solution.
fn time_dependent_solution(h: f64, k: i64) -> (TimeFunction, ContourGreen, ContourGreen) {
    let contour = Contour::new(NT, NTAU, 2, 2, NT as f64 * h, BETA);
    let ham = time_dependent_hamiltonian(NT, h);
    let sigma = embed_sigma(
        &contour,
        &test_hamiltonian_b(),
        &test_interaction(),
        MU,
        BETA,
        h,
        Sign::Fermi,
    );
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson(
        &mut g,
        MU,
        &ham,
        &sigma,
        BETA,
        h,
        k,
        MatsubaraMethod::Fixpoint,
        true,
    );
    (ham, sigma, g)
}

/// Largest elementwise residual `|dG - H G - C|`, or `|dG - G H - C|`
/// if `right`, of the blocks of one element.
fn element_residual(
    dg: &[Complex],
    hm: &DenseMat,
    g: &[Complex],
    c: &[Complex],
    right: bool,
) -> f64 {
    let gb = DenseMat::from_slice(2, 2, g);
    let want = if right {
        gb.mat_mul(hm)
    } else {
        hm.mat_mul(&gb)
    };
    let mut err = 0.0f64;
    for q in 0..4 {
        err = nan_max(err, (dg[q] - want.raw()[q] - c[q]).abs());
    }
    err
}

/// Largest residual of the right equation of motion of the retarded
/// component, `-i d/dt' G^R = G^R (H - mu) + [G^R * Sigma^R]`, over the
/// rows `n >= 2k + 2` and the columns `k + 1 <= j <= n - k - 1`.
fn retarded_right_eom_residual(h: f64, k: i64) -> f64 {
    let (ham, sigma, g) = time_dependent_solution(h, k);
    let contour = Contour::new(NT, NTAU, 2, 2, NT as f64 * h, BETA);
    let integ = Integrator::new(k);
    let mut dg = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut conv = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut err = 0.0f64;
    for n in 2 * k + 2..=NT {
        dg.set_zero();
        for j in 0..n {
            deriv2_element(n, j, &mut dg, &g, None, &integ, h);
        }
        conv.set_zero();
        incr_convolution_ret(
            n,
            &mut conv,
            &g,
            &g,
            None,
            &sigma,
            &sigma,
            &integ,
            h,
            Complex::ONE,
        );
        for j in k + 1..=n - k - 1 {
            let hj = shifted_hamiltonian(&ham, j, MU);
            err = nan_max(
                err,
                element_residual(
                    dg.ret_raw_block(n, j),
                    &hj,
                    g.ret_raw_block(n, j),
                    conv.ret_raw_block(n, j),
                    true,
                ),
            );
        }
    }
    err
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// The solution of the Dyson equation satisfies the equation of motion of
/// its left-mixing component in every row `n > k`, where the solver
/// applies the backward differentiation of order `k + 1`: the left
/// derivative equals `(H - mu) G^| + [Sigma * G]^|`. The residual is
/// formed with the public derivative and convolution, so it sits at the
/// round-off level.
#[test]
fn lmix_equation_of_motion_residual() {
    // grid: nt = NT and ntau = NTAU intervals
    let h = 0.05;
    for k in 1..=5i64 {
        let (ham, sigma, g) = time_dependent_solution(h, k);
        let contour = Contour::new(NT, NTAU, 2, 2, NT as f64 * h, BETA);
        let integ = Integrator::new(k);
        let mut dg = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut conv = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut err = 0.0f64;
        for n in k + 1..=NT {
            let hn = shifted_hamiltonian(&ham, n, MU);
            dg.set_zero();
            deriv1_lmix(n, &mut dg, &g, &integ, h);
            conv.set_zero();
            incr_convolution_lmix(
                n,
                &mut conv,
                &sigma,
                &sigma,
                None,
                &g,
                &g,
                &integ,
                BETA,
                h,
                Complex::ONE,
            );
            for m in 0..=NTAU {
                err = nan_max(
                    err,
                    element_residual(
                        dg.lmix_raw_block(n, m),
                        &hn,
                        g.lmix_raw_block(n, m),
                        conv.lmix_raw_block(n, m),
                        false,
                    ),
                );
            }
        }
        assert!(err <= 1e-10, "k={k}: lmix residual {err:e}");
    }
}

/// The retarded component of the Dyson solution satisfies the equation of
/// motion in its left form, `i d/dt G^R = (H - mu) G^R + [Sigma^R * G^R]`,
/// at the off-diagonal elements `(n, j)`, `j < n <= k`, of the start-up
/// block, where the solver applies the polynomial differentiation of order
/// `k`. The residual is formed with the public derivative and convolution
/// and sits at the round-off level. The diagonal elements are excluded:
/// the equation carries a delta function there.
#[test]
fn retarded_start_up_equation_of_motion_residual() {
    // grid: nt = NT and ntau = NTAU intervals
    let h = 0.05;
    for k in 1..=5i64 {
        let (ham, sigma, g) = time_dependent_solution(h, k);
        let contour = Contour::new(NT, NTAU, 2, 2, NT as f64 * h, BETA);
        let integ = Integrator::new(k);
        let mut dg = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut conv = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut err = 0.0f64;
        for n in 1..=k {
            // the Hamiltonian and the self-energy are hermitian, so `g` is
            // its own hermitian conjugate partner
            let hn = shifted_hamiltonian(&ham, n, MU);
            dg.set_zero();
            conv.set_zero();
            incr_convolution_ret(
                n,
                &mut conv,
                &sigma,
                &sigma,
                None,
                &g,
                &g,
                &integ,
                h,
                Complex::ONE,
            );
            for j in 0..n {
                deriv1_element(n, j, &mut dg, &g, Some(&g), &integ, h);
                err = nan_max(
                    err,
                    element_residual(
                        dg.ret_raw_block(n, j),
                        &hn,
                        g.ret_raw_block(n, j),
                        conv.ret_raw_block(n, j),
                        false,
                    ),
                );
            }
        }
        assert!(err <= 1e-10, "k={k}: retarded start-up residual {err:e}");
    }
}

/// Release-only: the residual of the right equation of motion of the
/// retarded component, formed with the public right derivative (advanced
/// forward in `t'`, whereas the solver advances the columns backward in
/// `t'`), decreases at order `k` under the refinement of the time step.
#[test]
fn release_retarded_right_eom_order_gate() {
    if !is_release() {
        return;
    }
    let ns = [1i64, 2, 4, 8];
    for k in 1..=5i64 {
        let errs: Vec<f64> = ns
            .iter()
            .map(|&r| retarded_right_eom_residual(0.05 / r as f64, k))
            .collect();
        let gate = check_order_gate(&ns, &errs, k as f64, 1e-3, 1e-13, 0.3);
        assert!(
            gate.ok,
            "k={k}: order gate failed: {} (errors {errs:?})",
            gate.msg
        );
    }
}
