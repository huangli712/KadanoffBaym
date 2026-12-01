// Project : KadanoffBaym
// File    : tests/math/order_gates.rs
// Purpose : release-only convergence-order gates of the differentiation
//           and interpolation
//

use std::ops::Range;

use kadanoffbaym::weights::Integrator;

use kadanoffbaym::linalg::expm;
use kadanoffbaym::math::{
    deriv1_element, deriv1_lmix, deriv1_matsubara, deriv2_element, deriv2_lmix,
    extrapolate_timestep_cf, interpolation,
};

use super::tutil::{check_order_gate, is_release, nan_max, negative_adjoint};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const C64_I: Complex = Complex::new(0.0, 1.0);

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn block_values(m: &DenseMat) -> Vec<Complex> {
    (0..m.nrows() * m.ncols())
        .map(|q| matrix_at(m, q))
        .collect()
}

fn mat_scale(m: &DenseMat, s: f64) -> DenseMat {
    let mut out = DenseMat::zeros_shape(m.nrows(), m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.set(i, j, m.get(i, j).scale(s));
        }
    }
    out
}

fn matrix_at(m: &DenseMat, q: usize) -> Complex {
    m.get(q / m.ncols(), q % m.ncols())
}

fn matrix_x() -> DenseMat {
    let mut x = DenseMat::zeros(2);
    x.set(0, 0, Complex::new(0.3, 0.0));
    x.set(0, 1, Complex::new(0.1, 0.0));
    x.set(1, 0, Complex::new(0.1, 0.0));
    x.set(1, 1, Complex::new(0.2, 0.0));
    x
}

fn matrix_z() -> DenseMat {
    let mut z = DenseMat::zeros(2);
    z.set(0, 0, Complex::new(0.5, 0.0));
    z.set(0, 1, Complex::new(0.0, 0.2));
    z.set(1, 0, Complex::new(0.0, -0.2));
    z.set(1, 1, Complex::new(0.4, 0.0));
    z
}

/// Reference `sample_function`.
fn sample_function(t: f64) -> [Complex; 4] {
    let e = (0.3 * t).exp();
    [
        Complex::new((-t).cos() * e, 0.0),
        Complex::new(0.0, -0.2 * (0.7 * t).sin() * e),
        Complex::new(0.0, 0.2 * (0.7 * t).sin() * e),
        Complex::new((0.8 * t).cos() * e, 0.0),
    ]
}

fn scale_block(c: Complex, m: &DenseMat) -> Vec<Complex> {
    block_values(m).iter().map(|z| c * *z).collect()
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// Release-only order gate.
#[test]
fn release_extrapolation_interpolation_order_gate() {
    if !is_release() {
        return;
    }
    let grids = &[(1i64, 12..16), (2, 6..10), (3, 5..9), (4, 4..8), (5, 3..7)];
    let extrap_error = |k: i64, n_grid: i64, ord: i64| -> f64 {
        let h = 1.0 / n_grid as f64;
        let tplus = 1.3;
        let mut f = TimeFunction::new((k + 1) as usize, 2, 2, Complex::ZERO);
        for i in 0..=(k + 1) {
            let t = tplus - (k + 2 - (i + 1)) as f64 * h;
            f.block_mut(i).copy_from_slice(&sample_function(t));
        }
        extrapolate_timestep_cf(k, &mut f, ord);
        let mut e = 0.0;
        for (x, y) in f.block(k + 1).iter().zip(sample_function(tplus)) {
            e += (*x - y).abs();
        }
        e
    };
    let interp_error = |k: i64, n_grid: i64, ord: i64| -> f64 {
        let h = 1.0 / n_grid as f64;
        let tplus = 1.3;
        let mut f = TimeFunction::new(k as usize, 2, 2, Complex::ZERO);
        for i in 0..=k {
            let t = tplus - (k + 1 - (i + 1)) as f64 * h;
            f.block_mut(i).copy_from_slice(&sample_function(t));
        }
        let x = interpolation(k, k as f64 - 0.5, &f, &Integrator::new(ord));
        let want = sample_function(tplus - 0.5 * h);
        let mut e = 0.0;
        for (q, wq) in want.iter().enumerate() {
            e += (x.get(q / 2, q % 2) - *wq).abs();
        }
        e
    };
    for (k, range) in grids {
        let ns: Vec<i64> = range.clone().map(|m| 1 << m).collect();
        let errs: Vec<f64> = ns.iter().map(|&n| extrap_error(*k, n, *k)).collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "order gate failed: {} (observed {})",
            gate.msg, gate.observed
        );
        let errs: Vec<f64> = ns.iter().map(|&n| interp_error(*k, n, *k)).collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "order gate failed: {} (observed {})",
            gate.msg, gate.observed
        );
        let errs: Vec<f64> = ns.iter().map(|&n| extrap_error(*k, n, k - 1)).collect();
        assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        if *k >= 2 {
            let errs: Vec<f64> = ns.iter().map(|&n| interp_error(*k, n, k - 1)).collect();
            assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        }
    }
}

/// Release-only: convergence order gates (reference
/// `kb_release` section).
#[test]
fn release_differentiation_order_gate() {
    if !is_release() {
        return;
    }
    // H, X, Z matrices and U(t) = exp(-i H t) products; derivatives are
    // compared against the analytic i d/dt relations
    let mut hm = DenseMat::zeros(2);
    hm.set(0, 0, Complex::new(-0.4, 0.0));
    hm.set(1, 1, Complex::new(0.6, 0.0));
    hm.set(0, 1, Complex::new(0.0, 0.3));
    hm.set(1, 0, Complex::new(0.0, -0.3));
    let u = |t: f64| -> DenseMat {
        // U(t) = exp(-i H t)
        let mut arg = DenseMat::zeros_shape(2, 2);
        for i in 0..2 {
            for j in 0..2 {
                arg.set(i, j, Complex::new(0.0, -t) * hm.get(i, j));
            }
        }
        expm(&arg)
    };
    let z = matrix_z();

    // error of the left derivative at grid index i (0-based `i_rust`,
    // reference index = 0-based index + 1)
    let deriv_error = |k: i64, ord: i64, h: f64, i_1based: i64| -> f64 {
        let i_rust = i_1based - 1;
        let ntime = i_1based.max(k + 1) + 1; // points
        let nt = ntime - 1;
        let ntau = 2 * k + 1; // intervals (2k+2 points)
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, 1.0);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut acc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // Fr(t,s) = -i U(t+0.3) U(s+0.3)†; Fl(t,s) = i U(t+0.3) X U(s+0.3)†;
        // Acc entries carry the SWAPPED-argument conjugate (reference
        // `Acc.ret[i,j] = -Fr(, )†`, same for less)
        for i in 0..=nt {
            for j in 0..=i {
                let v = scale_block(
                    -C64_I,
                    &u(i as f64 * h + 0.3).mat_mul(&u(j as f64 * h + 0.3).adjoint()),
                );
                a.ret_raw_block_mut(i, j).copy_from_slice(&v);
                let vsw = scale_block(
                    -C64_I,
                    &u(j as f64 * h + 0.3).mat_mul(&u(i as f64 * h + 0.3).adjoint()),
                );
                acc.ret_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&vsw, 2));
            }
            for j in i..=nt {
                let x = matrix_x();
                let v = scale_block(
                    C64_I,
                    &u(i as f64 * h + 0.3)
                        .mat_mul(&x)
                        .mat_mul(&u(j as f64 * h + 0.3).adjoint()),
                );
                a.less_raw_block_mut(i, j).copy_from_slice(&v);
                let vsw = scale_block(
                    C64_I,
                    &u(j as f64 * h + 0.3)
                        .mat_mul(&x)
                        .mat_mul(&u(i as f64 * h + 0.3).adjoint()),
                );
                acc.less_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&vsw, 2));
            }
        }
        for i in 0..=nt {
            for m in 0..=ntau {
                let v = block_values(&u(i as f64 * h).mat_mul(&z));
                a.lmix_raw_block_mut(i, m).copy_from_slice(&v);
                acc.lmix_raw_block_mut(i, m).copy_from_slice(&v);
            }
        }
        for m in 0..=ntau {
            a.mat_raw_block_mut(m).copy_from_slice(&block_values(&z));
            acc.mat_raw_block_mut(m).copy_from_slice(&block_values(&z));
        }
        let integ = Integrator::new(ord);
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut db = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut err = 0.0f64;
        for j in 0..=(i_1based - 1) {
            deriv1_element(i_rust, j, &mut da, &a, Some(&acc), &integ, h);
            deriv2_element(j, i_rust, &mut db, &a, Some(&acc), &integ, h);
            let t = i_rust as f64 * h;
            let s = j as f64 * h;
            // i d/dt Fr = H Fr ; i d/ds Fl = ... Fl H
            let want_l = hm.mat_mul(&u(t + 0.3).mat_mul(&u(s + 0.3).adjoint()));
            let got_l = DenseMat::from_vec(2, 2, da.ret_raw_block(i_rust, j).to_vec());
            let want_l = DenseMat::from_vec(2, 2, scale_block(-C64_I, &want_l));
            for q in 0..4 {
                err = nan_max(err, (matrix_at(&got_l, q) - matrix_at(&want_l, q)).abs());
            }
            let x = matrix_x();
            let fl = u(s + 0.3).mat_mul(&x).mat_mul(&u(t + 0.3).adjoint());
            let want_r = fl.mat_mul(&hm);
            let want_r = DenseMat::from_vec(2, 2, scale_block(C64_I, &want_r));
            let got_r = DenseMat::from_vec(2, 2, db.less_raw_block(j, i_rust).to_vec());
            for q in 0..4 {
                err = nan_max(err, (matrix_at(&got_r, q) - matrix_at(&want_r, q)).abs());
            }
        }
        err
    };

    // matsubara error: -d/dtau of Z e^{-lambda tau} at tau_0
    let mat_error = |k: i64, ord: i64, hv: f64| -> f64 {
        let ntau = 2 * k + 2; // intervals (2k+3 points)
        let beta = hv * ntau as f64;
        let c = Contour::new(1, ntau, 2, 2, 1.0, beta);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let lam = 0.8f64;
        for m in 0..=ntau {
            let v = block_values(&mat_scale(&z, (-lam * m as f64 * hv).exp()));
            a.mat_raw_block_mut(m).copy_from_slice(&v);
        }
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv1_matsubara(&mut da, &a, &Integrator::new(ord), beta);
        let want = mat_scale(&z, lam);
        let got = da.mat_raw_block(0);
        let wantb = block_values(&want);
        got.iter()
            .zip(&wantb)
            .fold(0.0, |e, (g, w)| nan_max(e, (*g - *w).abs()))
    };

    let grids: Vec<(i64, i64, Range<i64>)> = vec![
        (1, 0, 11..15),
        (1, 2, 11..15),
        (1, 4, 11..15),
        (2, 1, 11..15),
        (2, 2, 6..10),
        (2, 4, 6..10),
        (3, 1, 6..10),
        (3, 2, 4..8),
        (3, 4, 4..8),
        (4, 1, 4..8),
        (4, 2, 3..7),
        (4, 4, 3..7),
        (5, 1, 3..7),
        (5, 2, 2..6),
        (5, 4, 2..6),
    ];
    // (k, tag): tag 0 = start-up, 1 = stable, 2 = matsubara
    for k in 1..=5i64 {
        if k >= 2 {
            // start-up (i = 1): order k (UT_GRIDS `:s`)
            let srange = grids
                .iter()
                .find(|g| g.0 == k && g.1 == 1)
                .unwrap()
                .2
                .clone();
            let ns: Vec<i64> = srange.map(|m| 1 << m).collect();
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| deriv_error(k, k, 1.0 / n as f64, 1))
                .collect();
            let gate = check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3);
            assert!(
                gate.ok,
                "order gate failed: {} (observed {})",
                gate.msg, gate.observed
            );
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| deriv_error(k, k - 1, 1.0 / n as f64, 1))
                .collect();
            assert!(!check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3).ok);
        }
        // stable (i = k+2): order k+1
        let mrange = grids
            .iter()
            .find(|g| g.0 == k && g.1 == 2)
            .unwrap()
            .2
            .clone();
        let ns: Vec<i64> = mrange.map(|m| 1 << m).collect();
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| deriv_error(k, k, 1.0 / n as f64, k + 2))
            .collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "order gate failed: {} (observed {})",
            gate.msg, gate.observed
        );
        if k >= 2 {
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| deriv_error(k, k - 1, 1.0 / n as f64, k + 2))
                .collect();
            assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        }
        // matsubara: order k+1
        let mrange = grids
            .iter()
            .find(|g| g.0 == k && g.1 == 4)
            .unwrap()
            .2
            .clone();
        let ns: Vec<i64> = mrange.map(|m| 1 << m).collect();
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| mat_error(k, k, 1.0 / n as f64))
            .collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "order gate failed: {} (observed {})",
            gate.msg, gate.observed
        );
        if k >= 2 {
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| mat_error(k, k - 1, 1.0 / n as f64))
                .collect();
            assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        }
    }
}

/// Release-only: convergence order gates of the derivatives of the
/// left-mixing component on `A^|(t, tau) = U(t + 0.3) Z e^{-lambda tau}`,
/// whose left derivative is `H A^|` and whose imaginary time derivative is
/// `-lambda A^|`.
#[test]
fn release_differentiation_lmix_order_gate() {
    if !is_release() {
        return;
    }
    let mut hm = DenseMat::zeros(2);
    hm.set(0, 0, Complex::new(-0.4, 0.0));
    hm.set(1, 1, Complex::new(0.6, 0.0));
    hm.set(0, 1, Complex::new(0.0, 0.3));
    hm.set(1, 0, Complex::new(0.0, -0.3));
    let u = |t: f64| -> DenseMat {
        // U(t) = exp(-i H t)
        let mut arg = DenseMat::zeros_shape(2, 2);
        for i in 0..2 {
            for j in 0..2 {
                arg.set(i, j, Complex::new(0.0, -t) * hm.get(i, j));
            }
        }
        expm(&arg)
    };
    let z = matrix_z();
    let lam = 0.8f64;
    let data = |t: f64, tau: f64| -> Vec<Complex> {
        block_values(&u(t).mat_mul(&mat_scale(&z, (-lam * tau).exp())))
    };

    // error of the left derivative of the row `i_1based` (0-based
    // `i_rust`) on a grid of step `h`, over every imaginary time point
    let left_error = |k: i64, ord: i64, h: f64, i_1based: i64| -> f64 {
        let i_rust = i_1based - 1;
        let ntime = i_1based.max(k + 1) + 1; // points
        let nt = ntime - 1;
        let ntau = 2 * k + 1; // intervals (2k+2 points)
        let hv = 1.0 / ntau as f64;
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, 1.0);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        for i in 0..=nt {
            for m in 0..=ntau {
                let v = data(i as f64 * h + 0.3, m as f64 * hv);
                a.lmix_raw_block_mut(i, m).copy_from_slice(&v);
            }
        }
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv1_lmix(i_rust, &mut da, &a, &Integrator::new(ord), h);
        let mut err = 0.0f64;
        for m in 0..=ntau {
            let t = i_rust as f64 * h + 0.3;
            let want = hm.mat_mul(&DenseMat::from_vec(2, 2, data(t, m as f64 * hv)));
            let got = DenseMat::from_vec(2, 2, da.lmix_raw_block(i_rust, m).to_vec());
            for q in 0..4 {
                err = nan_max(err, (matrix_at(&got, q) - matrix_at(&want, q)).abs());
            }
        }
        err
    };

    // error of the imaginary time derivative of the row 0 on a grid of
    // step `hv` (2k+3 points), over the imaginary time points `m0..=ntau`
    let right_error = |k: i64, ord: i64, hv: f64, m0: i64| -> f64 {
        let ntau = 2 * k + 2; // intervals (2k+3 points)
        let beta = hv * ntau as f64;
        let c = Contour::new(k + 1, ntau, 2, 2, 1.0, beta);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut want = Vec::new();
        for m in 0..=ntau {
            let v = data(0.3, m as f64 * hv);
            a.lmix_raw_block_mut(0, m).copy_from_slice(&v);
            want.push(v);
        }
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv2_lmix(0, &mut da, &a, &Integrator::new(ord), beta);
        let mut err = 0.0f64;
        for m in m0..=ntau {
            let got = da.lmix_raw_block(0, m);
            for q in 0..4 {
                err = nan_max(err, (got[q] - want[m as usize][q].scale(-lam)).abs());
            }
        }
        err
    };

    let grids: Vec<(i64, i64, Range<i64>)> = vec![
        (1, 0, 11..15),
        (1, 2, 11..15),
        (1, 4, 11..15),
        (2, 1, 11..15),
        (2, 2, 6..10),
        (2, 4, 6..10),
        (3, 1, 6..10),
        (3, 2, 4..8),
        (3, 4, 4..8),
        (4, 1, 4..8),
        (4, 2, 3..7),
        (4, 4, 3..7),
        (5, 1, 3..7),
        (5, 2, 2..6),
        (5, 4, 2..6),
    ];
    // (k, tag): tag 1 = start-up, 2 = stable, 4 = imaginary time axis
    for k in 1..=5i64 {
        let range = |tag: i64| -> Vec<i64> {
            grids
                .iter()
                .find(|g| g.0 == k && g.1 == tag)
                .unwrap()
                .2
                .clone()
                .map(|m| 1 << m)
                .collect()
        };
        if k >= 2 {
            // start-up row (i = 1): order k
            let ns = range(1);
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| left_error(k, k, 1.0 / n as f64, 1))
                .collect();
            let gate = check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3);
            assert!(
                gate.ok,
                "k={k} left derivative, start-up row: order gate failed: {} (observed {})",
                gate.msg, gate.observed
            );
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| left_error(k, k - 1, 1.0 / n as f64, 1))
                .collect();
            assert!(!check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3).ok);

            // start-up points (m <= k): order k
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| right_error(k, k, 1.0 / n as f64, 0))
                .collect();
            let gate = check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3);
            assert!(
                gate.ok,
                "k={k} imaginary time derivative, start-up points: order gate failed: {} \
                 (observed {})",
                gate.msg, gate.observed
            );
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| right_error(k, k - 1, 1.0 / n as f64, 0))
                .collect();
            assert!(!check_order_gate(&ns, &errs, k as f64, 1e-8, 1e-13, 0.3).ok);
        }
        // stable row (i = k+2): order k+1
        let ns = range(2);
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| left_error(k, k, 1.0 / n as f64, k + 2))
            .collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "k={k} left derivative, stable row: order gate failed: {} (observed {})",
            gate.msg, gate.observed
        );
        if k >= 2 {
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| left_error(k, k - 1, 1.0 / n as f64, k + 2))
                .collect();
            assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        }
        // interior points (m >= k+1): order k+1
        let ns = range(4);
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| right_error(k, k, 1.0 / n as f64, k + 1))
            .collect();
        let gate = check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3);
        assert!(
            gate.ok,
            "k={k} imaginary time derivative, interior points: order gate failed: {} \
             (observed {})",
            gate.msg, gate.observed
        );
        if k >= 2 {
            let errs: Vec<f64> = ns
                .iter()
                .map(|&n| right_error(k, k - 1, 1.0 / n as f64, k + 1))
                .collect();
            assert!(!check_order_gate(&ns, &errs, (k + 1) as f64, 1e-8, 1e-13, 0.3).ok);
        }
    }
}

/// The order gate itself, on synthetic error series.
#[test]
fn config_order_gate_self_test() {
    let ns = [10, 20, 40, 80];
    let errs4: Vec<f64> = ns.iter().map(|n| 3.0 * (*n as f64).powi(-4)).collect();
    let g = check_order_gate(&ns, &errs4, 4.0, 1e-6, 1e-13, 0.3);
    assert!(g.ok);
    assert!((g.observed - 4.0).abs() < 1e-10);
    // plateau at the finest grid is tolerated if 3 points remain
    let mut errsp = errs4.clone();
    errsp[3] = 1e-15;
    assert!(check_order_gate(&ns, &errsp, 4.0, 1e-6, 1e-13, 0.3).ok);
    // fewer than 4 grids
    assert!(!check_order_gate(&ns[..3], &errs4[..3], 4.0, 1e-6, 1e-13, 0.3).ok);
    // fewer than 3 non-plateau points
    let bad = vec![errs4[0], errs4[1], 1e-15, 1e-16];
    assert!(!check_order_gate(&ns, &bad, 4.0, 1e-6, 1e-13, 0.3).ok);
    // finest-grid cap exceeded
    assert!(!check_order_gate(&ns, &errs4, 4.0, errs4[3] / 2.0, 1e-13, 0.3).ok);
    // non-increasing grids, bad errors
    let ni = [10, 20, 20, 40];
    assert!(!check_order_gate(&ni, &errs4, 4.0, 1e-6, 1e-13, 0.3).ok);
    let nanerr = vec![errs4[0], errs4[1], errs4[2], f64::NAN];
    assert!(!check_order_gate(&ns, &nanerr, 4.0, 1e-6, 1e-13, 0.3).ok);
    let zeroerr = vec![errs4[0], errs4[1], errs4[2], 0.0];
    assert!(!check_order_gate(&ns, &zeroerr, 4.0, 1e-6, 1e-13, 0.3).ok);
    // reduced-order mutants must not pass
    let errs3: Vec<f64> = ns.iter().map(|n| 0.5 * (*n as f64).powi(-3)).collect();
    assert!(!check_order_gate(&ns, &errs3, 4.0, 1.0, 1e-13, 0.3).ok);
    let ns5 = [8, 16, 32, 64, 128];
    let errs1: Vec<f64> = ns5
        .iter()
        .map(|n| 0.2 / *n as f64 + 1e-3 / (*n as f64).powi(2))
        .collect();
    assert!(!check_order_gate(&ns5, &errs1, 2.0, 1.0, 1e-13, 0.3).ok);
}
