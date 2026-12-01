// Project : KadanoffBaym
// File    : tests/convolution/response.rs
// Purpose : the response convolution against closed forms
//

use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::response_convolution;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign, TimeFunction};

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// `response_convolution` on four orbital pairs for constant data and
/// (orders 2 to 5) for data linear in `tau` and `t`:
/// `W^M = M + tau M2`, `W^R = i R` with a hermitian `R` (so that the
/// start-up rows `n <= k` may reconstruct `W^R(t_n, t_j) =
/// -[W^R(t_j, t_n)]^dagger`), `W^tv = X`, `f(0^-) = F0` and
/// `f(t) = F1 + t F2`. The closed forms are the integrals of the
/// documented sums, exact for the quadrature.
#[test]
fn response_matrix_elements_exact() {
    let (nt, ntau) = (8i64, 24i64);
    let (beta, h) = (2.0, 0.1);
    let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, beta);
    let mat = |v: [Complex; 4]| DenseMat::from_vec(2, 2, v.to_vec());
    let (m, m2, r, x) = (
        mat([
            Complex::new(0.3, 0.0),
            Complex::new(0.2, 0.0),
            Complex::new(-0.1, 0.0),
            Complex::new(0.7, 0.0),
        ]),
        mat([
            Complex::new(0.4, 0.1),
            Complex::new(-0.2, 0.3),
            Complex::new(0.1, -0.2),
            Complex::new(0.5, 0.0),
        ]),
        mat([
            Complex::new(0.5, 0.0),
            Complex::new(0.3, 0.2),
            Complex::new(0.3, -0.2),
            Complex::new(-0.4, 0.0),
        ]),
        mat([
            Complex::new(0.1, 0.05),
            Complex::new(0.2, 0.0),
            Complex::new(-0.3, 0.0),
            Complex::new(0.4, -0.1),
        ]),
    );
    let (f0, f1, f2) = (
        mat([
            Complex::new(1.2, 0.0),
            Complex::new(0.0, 0.3),
            Complex::new(0.0, -0.2),
            Complex::new(0.8, 0.0),
        ]),
        mat([
            Complex::new(0.7, 0.0),
            Complex::new(-0.1, 0.0),
            Complex::new(0.4, 0.0),
            Complex::new(1.1, 0.2),
        ]),
        mat([
            Complex::new(0.5, 0.0),
            Complex::new(0.0, 0.2),
            Complex::new(0.0, -0.3),
            Complex::new(-0.6, 0.0),
        ]),
    );
    // the matrices are not symmetric, so that a wrong element changes the
    // result
    assert!((m.get(0, 1) - m.get(1, 0)).abs() > 1e-3);
    assert!((x.get(0, 1) - x.get(1, 0)).abs() > 1e-3);
    assert!((f1.get(0, 1) - f1.get(1, 0)).abs() > 1e-3);
    let dtau = beta / ntau as f64;
    let orbs = [
        (0usize, 0usize, 0usize, 0usize),
        (0, 1, 1, 0),
        (1, 0, 0, 1),
        (1, 1, 1, 1),
    ];
    // lin = 0: constant data (every order); lin = 1: linear data (k >= 2)
    for (lin, kmin) in [(0.0f64, 1i64), (1.0, 2)] {
        let mut w = ContourGreen::new(&c, Sign::Bose, Complex::ZERO);
        for q in 0..=ntau {
            let tau = q as f64 * dtau;
            for a in 0..2usize {
                for b in 0..2usize {
                    let v = m.get(a, b) + Complex::new(lin * tau, 0.0) * m2.get(a, b);
                    w.set_mat(q, a, b, v);
                }
            }
        }
        for i in 0..=nt {
            for q in 0..=ntau {
                for a in 0..2usize {
                    for b in 0..2usize {
                        w.set_lmix(i, q, a, b, x.get(a, b));
                    }
                }
            }
            for j in 0..=i {
                for a in 0..2usize {
                    for b in 0..2usize {
                        w.set_ret(i, j, a, b, Complex::I * r.get(a, b));
                    }
                }
            }
        }
        let mut f = TimeFunction::new(nt as usize, 2, 2, Complex::ZERO);
        for a in 0..2usize {
            for b in 0..2usize {
                f.set(MATSUBARA, a, b, f0.get(a, b));
            }
        }
        for i in 0..=nt {
            for a in 0..2usize {
                for b in 0..2usize {
                    let v = f1.get(a, b) + Complex::new(lin * i as f64 * h, 0.0) * f2.get(a, b);
                    f.set(i, a, b, v);
                }
            }
        }
        for k in kmin..=5i64 {
            let integ = Integrator::new(k);
            for &(a1, a2, b1, b2) in &orbs {
                // Int_0^beta (M + tau M2)[a1, a2] dtau * F0[b1, b2]
                let want = (Complex::new(beta, 0.0) * m.get(a1, a2)
                    + Complex::new(lin * beta * beta / 2.0, 0.0) * m2.get(a1, a2))
                    * f0.get(b1, b2);
                let got = response_convolution(MATSUBARA, &w, a1, a2, &f, b1, b2, &integ, beta, h);
                assert!(
                    (got - want).abs() < 1e-12 * (1.0 + want.abs()),
                    "Matsubara, k {k}, lin {lin}, ({a1},{a2},{b1},{b2}): {got} vs {want}"
                );
                for n in 1..=nt {
                    let t = n as f64 * h;
                    // -i Int_0^beta X[a1, a2] dtau * F0[b1, b2]
                    // + Int_0^t (i R)[a1, a2] (F1 + s F2)[b1, b2] ds
                    let want = Complex::new(0.0, -beta) * x.get(a1, a2) * f0.get(b1, b2)
                        + Complex::I * r.get(a1, a2) * f1.get(b1, b2) * Complex::new(t, 0.0)
                        + Complex::I
                            * r.get(a1, a2)
                            * f2.get(b1, b2)
                            * Complex::new(lin * t * t / 2.0, 0.0);
                    let got = response_convolution(n, &w, a1, a2, &f, b1, b2, &integ, beta, h);
                    assert!(
                        (got - want).abs() < 1e-12 * (1.0 + want.abs()),
                        "n {n}, k {k}, lin {lin}, ({a1},{a2},{b1},{b2}): {got} vs {want}"
                    );
                }
            }
        }
    }
}
