// Project : KadanoffBaym
// File    : tests/steady/algorithms.rs
// Purpose : the steady-state algorithms: bath self-energy, Dyson
//           equation, DOS, equilibrium, density, bubbles, resampling
//
// Known deviations: the alias check (G === Sigma) and the invalid
// integer sign (0) of the reference are unrepresentable in the Rust
// API (enum signs, borrow checker); the ADAPTIVE method requires the
// window `lo`/`hi` because a plain closure carries no bounds.

use std::f64::consts::PI;

use kadanoffbaym::dyson::DysonBathType;
use kadanoffbaym::fourier::FftIntegralMethod;
use kadanoffbaym::math::{BetheDos, GaussianDos, OhmicSymDos};
use kadanoffbaym::types::{FftDomain, SteadyFunction, SteadyGreen, SteadyGrid};
use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::{
    bubble1, bubble1_steady, bubble1_steady_scalar, bubble2, bubble2_steady, bubble2_steady_scalar,
    convolution_density_matrix, steady_convolution_density_matrix,
};
use kadanoffbaym::dyson::{dyson_steady, sigma_bath};
use kadanoffbaym::equilibrium::{equilibrate_lesser, from_dos, from_dos_mat, from_dos_steady};
use kadanoffbaym::fourier::{
    contour_to_steady, downsample, downsample_function, resample, steady_to_contour, upsample,
};
use kadanoffbaym::observables::{density_matrix, steady_density, steady_density_matrix};

use super::tutil::panics_with;

use super::tutil::nan_max;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn steady_algorithms_contour(ntime: i64, ntau: i64, d: i64, h: f64, beta: f64) -> Contour {
    Contour::new(ntime - 1, ntau - 1, d, d, (ntime - 1) as f64 * h, beta)
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn algorithms_sigma_bath() {
    let (r, l) = sigma_bath(0.0, 0.1, DysonBathType::Const, 0.2, 10.0, 0.0);
    assert!(
        (r - Complex::new(0.0, -0.2)).abs() < 1e-14 && (l - Complex::new(0.0, 0.2)).abs() < 1e-14
    );
    assert_eq!(
        sigma_bath(0.3, 0.1, DysonBathType::None, 0.2, 10.0, 0.0),
        (Complex::ZERO, Complex::ZERO)
    );
    let (r1, l1) = sigma_bath(0.7, 0.1, DysonBathType::Gauss, 0.2, 10.0, 0.1);
    let (r2, l2) = sigma_bath(0.7, 0.01, DysonBathType::Gauss, 0.2, 10.0, 0.1);
    assert_eq!((r1, l1), (r2, l2));
    assert!((r1 - Complex::new(0.0, -0.2) * (-0.49f64).exp()).abs() < 1e-14);
    let want_l = Complex::new(0.0, 0.4) * (-0.49f64).exp() / (1.0 + (6.0f64).exp());
    assert!((l1 - want_l).abs() < 1e-14);
    let (r, l) = sigma_bath(0.0, 0.1, DysonBathType::Ohmic, 0.2, 10.0, 0.0);
    assert_eq!(r, Complex::ZERO);
    assert!((l - Complex::new(0.0, -0.04)).abs() < 1e-14);
    let (_, l) = sigma_bath(1e-9, 0.1, DysonBathType::Ohmic, 0.2, 10.0, 0.0);
    assert!(l.re.is_finite() && l.im.is_finite() && (l - Complex::new(0.0, -0.04)).abs() < 1e-10);
    let (_, l) = sigma_bath(0.5, 0.1, DysonBathType::Ohmic, 0.2, 10.0, 0.0);
    let want = Complex::new(0.0, -0.4) * 0.5 * (-0.25f64).exp() / ((5.0f64).exp() - 1.0);
    assert!((l - want).abs() < 1e-14);
    // cut-offs
    assert_eq!(
        sigma_bath(20.0, 0.1, DysonBathType::Const, 0.2, 10.0, 0.0).1,
        Complex::ZERO
    );
    let (_, l) = sigma_bath(-20.0, 0.1, DysonBathType::Const, 0.2, 10.0, 0.0);
    assert!((l - Complex::new(0.0, 0.4)).abs() < 1e-14);
    assert!(panics_with(
        || sigma_bath(0.0, 0.1, DysonBathType::Const, -0.2, 10.0, 0.0),
        "eta must be"
    ));
    assert!(panics_with(
        || sigma_bath(0.0, 0.1, DysonBathType::Const, 0.2, 0.0, 0.0),
        "beta must be positive"
    ));
    assert!(panics_with(
        || sigma_bath(f64::NAN, 0.1, DysonBathType::Const, 0.2, 1.0, 0.0),
        "omega must be finite"
    ));
}

#[test]
fn algorithms_dos_types() {
    let d = BetheDos::new(-2.0, 2.0);
    assert_eq!(d.at(3.0), 0.0);
    assert!(d.at(0.0) > 0.0);
    assert!((d.at(0.0) - 1.0 / PI).abs() < 1e-14);
    assert!(panics_with(
        || BetheDos::new(2.0, -2.0),
        "BetheDos: lo must be smaller than hi"
    ));
    let g = GaussianDos::new(0.0, 2.0);
    assert_eq!((g.lo, g.hi), (-12.0, 12.0));
    assert_eq!(g.at(0.0), 1.0 / (2.0 * (2.0 * PI).sqrt()));
    assert!(g.at(20.0) > 0.0);
    assert!(panics_with(
        || GaussianDos::new(0.0, 0.0),
        "GaussianDos: sigma must be positive"
    ));
    let o = OhmicSymDos::new(1.0);
    assert_eq!(o.at(-0.5), -o.at(0.5));
    assert_eq!(o.at(0.0), 0.0);
    assert_eq!((o.lo, o.hi), (-20.0, 20.0));
    assert!(panics_with(
        || OhmicSymDos::new(-1.0),
        "OhmicSymDos: omegac must be positive"
    ));
}

#[test]
fn algorithms_dyson_steady_single_level() {
    let (nft, h) = (8192i64, 0.01f64);
    let (eps, eta, beta, mu) = (0.3f64, 0.5, 5.0, 0.1);
    let mut g = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    let s = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    let mut h0 = DenseMat::zeros(1);
    h0.set(0, 0, Complex::new(eps, 0.0));
    dyson_steady(
        &mut g,
        mu,
        &h0,
        &s,
        FftIntegralMethod::Trapez,
        DysonBathType::Const,
        eta,
        beta,
        mu,
    );
    let mut e = 0.0f64;
    for n in 1..=399i64 {
        let t = n as f64 * h;
        let want = Complex::new(0.0, 1.0)
            * Complex::from_polar(1.0, 0.0)
            * (-(eta * t)).exp()
            * Complex::from_polar(1.0, -(eps - mu) * t);
        e = nan_max(e, (g.ret.time[n as usize] + want).abs());
    }
    assert!(e < 5e-3, "{e}");
    for n in (nft / 2) as usize..nft as usize {
        assert_eq!(g.ret.time[n], Complex::ZERO);
    }
    // (the alias check G === Sigma is subsumed by the borrow checker)
    assert!(panics_with(
        || {
            let mut g2 = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
            let h2 = DenseMat::zeros(2);
            dyson_steady(
                &mut g2,
                mu,
                &h2,
                &s,
                FftIntegralMethod::Trapez,
                DysonBathType::None,
                0.0,
                1.0,
                0.0,
            );
        },
        "H must have the size"
    ));
    assert!(panics_with(
        || {
            let mut g2 = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
            dyson_steady(
                &mut g2,
                mu,
                &h0,
                &s,
                FftIntegralMethod::Cubic,
                DysonBathType::None,
                0.0,
                1.0,
                0.0,
            );
        },
        "dyson_steady: only FftIntegralMethod::Trapez is implemented"
    ));
}

#[test]
fn algorithms_dyson_steady_sentinels() {
    let (nft, h) = (64i64, 0.1f64);
    let grid = SteadyGrid::new(nft, h);
    let sigma = |scale: f64| -> SteadyGreen {
        let mut s = SteadyGreen::new(grid, 2);
        for n in 0..nft {
            let t = grid.time_at(n);
            let w = Complex::new(scale * (-t * t).exp(), 0.0);
            let d = [
                w * Complex::new(1.0, 0.0),
                w * Complex::new(0.2, 0.0),
                w * Complex::new(0.2, 0.0),
                w * Complex::new(0.5, 0.0),
            ];
            let l: Vec<Complex> = d.iter().map(|z| Complex::new(0.0, 1.0) * *z).collect();
            s.set_les(n, FftDomain::Time, &l);
            if t >= 0.0 && n <= nft / 2 {
                let r: Vec<Complex> = d.iter().map(|z| Complex::new(0.0, -1.0) * *z).collect();
                s.set_ret(n, FftDomain::Time, &r);
            }
        }
        s
    };
    let s1 = sigma(0.3);
    let s0 = s1.clone();
    let mut g = SteadyGreen::new(grid, 2);
    for (q, z) in g.ret.freq.iter_mut().enumerate() {
        *z = Complex::new((q + 1) as f64, 0.5);
    }
    for (q, z) in g.les.freq.iter_mut().enumerate() {
        *z = Complex::new((g.ret.freq.len() - q) as f64, -0.25);
    }
    let mut h0 = DenseMat::zeros(2);
    h0.set(0, 0, Complex::new(0.2, 0.0));
    h0.set(0, 1, Complex::new(0.0, 0.1));
    h0.set(1, 0, Complex::new(0.0, -0.1));
    h0.set(1, 1, Complex::new(-0.3, 0.0));
    dyson_steady(
        &mut g,
        0.1,
        &h0,
        &s1,
        FftIntegralMethod::Trapez,
        DysonBathType::Const,
        0.1,
        2.0,
        0.0,
    );
    // the input self-energy is not changed
    assert_eq!(s1.ret.time, s0.ret.time);
    assert_eq!(s1.les.time, s0.les.time);
    // only the central band is filled
    let nfreq = (nft / 2 - 1) / 3;
    for n in 0..nft {
        let in_band = ((-nfreq + 1)..=(nfreq - 1)).any(|w| w.rem_euclid(nft) == n);
        if !in_band {
            assert!(
                g.ret.freq[n as usize * 4..(n as usize + 1) * 4]
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            );
            assert!(
                g.les.freq[n as usize * 4..(n as usize + 1) * 4]
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            );
        }
    }
    // second call with other sentinels and another self-energy
    let s2 = sigma(0.7);
    g.ret.freq.fill(Complex::new(7.0, 0.0));
    g.les.freq.fill(Complex::new(0.0, -3.0));
    dyson_steady(
        &mut g,
        0.1,
        &h0,
        &s2,
        FftIntegralMethod::Trapez,
        DysonBathType::Const,
        0.1,
        2.0,
        0.0,
    );
    let mut f = SteadyGreen::new(grid, 2);
    dyson_steady(
        &mut f,
        0.1,
        &h0,
        &s2,
        FftIntegralMethod::Trapez,
        DysonBathType::Const,
        0.1,
        2.0,
        0.0,
    );
    assert_eq!(g.ret.time, f.ret.time);
    assert_eq!(g.les.time, f.les.time);
    // lesser hermiticity and Nyquist
    for m in 1..(nft / 2) as usize {
        let a = g.les.block(FftDomain::Time, m as i64).to_vec();
        let b = g.les.block(FftDomain::Time, nft - m as i64).to_vec();
        for q in 0..4 {
            assert!((b[q] + a[(q % 2) * 2 + q / 2].conj()).abs() < 1e-12);
        }
    }
    assert!(
        g.les
            .block(FftDomain::Time, nft / 2)
            .iter()
            .all(|z| *z == Complex::ZERO)
    );
}

#[test]
fn algorithms_from_dos_steady_trapez_adaptive() {
    for &sign in &[Sign::Fermi, Sign::Bose] {
        let (dos, mu): (&dyn Fn(f64) -> f64, f64) = if sign == Sign::Fermi {
            (&|x| GaussianDos::new(0.0, 1.0).at(x), 0.3)
        } else {
            (&|x| OhmicSymDos::new(1.0).at(x), 0.0)
        };
        let (lo, hi) = if sign == Sign::Fermi {
            (-12.0, 12.0)
        } else {
            (-20.0, 20.0)
        };
        let mut a = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 2);
        let mut b = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 2);
        from_dos_steady(
            &mut a,
            sign,
            dos,
            2.0,
            mu,
            FftIntegralMethod::Trapez,
            None,
            None,
            100,
            20,
        );
        from_dos_steady(
            &mut b,
            sign,
            dos,
            2.0,
            mu,
            FftIntegralMethod::Adaptive,
            Some(lo),
            Some(hi),
            100,
            20,
        );
        for q in 0..(200 * 4) {
            assert!((a.ret.time[q] - b.ret.time[q]).abs() < 1e-5, "ret q {q}");
            assert!((a.les.time[q] - b.les.time[q]).abs() < 1e-3, "les q {q}");
        }
        // spectral normalization and diagonal structure
        if sign == Sign::Fermi {
            let want = Complex::new(0.0, -1.0);
            assert!((a.ret.time[0] - want).abs() < 1e-10);
        } else {
            assert!(a.ret.time[0].abs() < 1e-10);
        }
        assert_eq!(a.ret.time[4 * 5 + 1], Complex::ZERO);
        for q in (512 * 4)..(1024 * 4) {
            assert_eq!(a.ret.time[q], Complex::ZERO);
        }
        if sign == Sign::Fermi {
            // occupation n = integral A f, G^<(0) = i n
            let n: f64 = (0..24001)
                .map(|k| {
                    let x = -6.0 + 12.0 * k as f64 / 24000.0;
                    dos(x) / (1.0 + (2.0 * (x - mu)).exp())
                })
                .sum::<f64>()
                * 12.0
                / 24000.0;
            assert!((a.les.time[0] - Complex::new(0.0, n)).abs() < 1e-8);
        }
        // the adaptive method without a window is an error (a plain
        // closure carries no bounds)
        assert!(panics_with(
            || {
                let mut bb = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 2);
                from_dos_steady(
                    &mut bb,
                    sign,
                    dos,
                    2.0,
                    mu,
                    FftIntegralMethod::Adaptive,
                    None,
                    None,
                    100,
                    20,
                )
            },
            "from_dos_steady: pass `lo` for FftIntegralMethod::Adaptive (a closure carries no bounds)"
        ));
        // (the invalid integer sign of the reference is unrepresentable)
        assert!(panics_with(
            || {
                let mut bb = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 2);
                from_dos_steady(
                    &mut bb,
                    sign,
                    dos,
                    2.0,
                    mu,
                    FftIntegralMethod::Cubic,
                    None,
                    None,
                    100,
                    20,
                )
            },
            "method must be FftIntegralMethod::Trapez or FftIntegralMethod::Adaptive"
        ));
    }
}

#[test]
fn algorithms_from_dos_steady_vs_contour() {
    let (nft, beta, mu, h) = (64i64, 10.0f64, 0.0, 0.1);
    let dos = GaussianDos::new(0.0, 2.0);
    let cont = steady_algorithms_contour(nft / 2 + 1, 11, 1, h, beta);
    let mut gc = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    from_dos(
        &mut gc,
        &|x| dos.at(x),
        dos.lo,
        dos.hi,
        beta,
        h,
        mu,
        100,
        20,
    );
    let mut gf = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    contour_to_steady(&mut gf, &gc, nft / 2);
    let mut gd = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    from_dos_steady(
        &mut gd,
        Sign::Fermi,
        &|x| dos.at(x),
        beta,
        mu,
        FftIntegralMethod::Adaptive,
        Some(dos.lo),
        Some(dos.hi),
        100,
        20,
    );
    for q in 0..gd.ret.time.len() {
        assert!((gf.ret.time[q] - gd.ret.time[q]).abs() < 1e-12, "ret {q}");
        assert!((gf.les.time[q] - gd.les.time[q]).abs() < 1e-12, "les {q}");
    }
}

#[test]
fn algorithms_equilibrate_lesser() {
    // case: the retarded data is put into the frequency domain
    let (nft, beta, mu, h) = (64i64, 10.0f64, 0.0, 0.1);
    let dos = GaussianDos::new(0.0, 2.0);
    let mut gr = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    from_dos_steady(
        &mut gr,
        Sign::Fermi,
        &|x| dos.at(x),
        beta,
        mu,
        FftIntegralMethod::Adaptive,
        Some(dos.lo),
        Some(dos.hi),
        100,
        20,
    );
    let mut ge = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    ge.ret.freq.copy_from_slice(&gr.ret.time);
    equilibrate_lesser(&mut ge, Sign::Fermi, beta, mu);
    assert!((ge.distance(&gr, FftDomain::Freq) / nft as f64) < 1e-10);
    // physical case: agrees with from_dos_steady! (TRAPEZ)
    for &(sign, d, m) in &[
        (Sign::Fermi, GaussianDos::new(0.0, 1.0), 0.3),
        (Sign::Bose, GaussianDos::new(3.0, 0.5), -1.0),
    ] {
        let mut g = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 2);
        from_dos_steady(
            &mut g,
            sign,
            &|x| d.at(x),
            2.0,
            m,
            FftIntegralMethod::Trapez,
            None,
            None,
            100,
            20,
        );
        let mut f = g.clone();
        f.les.time.fill(Complex::ZERO);
        let t = f.ret.time.clone();
        equilibrate_lesser(&mut f, sign, 2.0, m);
        assert_eq!(f.ret.time, t);
        assert!((f.les.distance(&g.les, FftDomain::Time) / 1024.0) < 1e-10);
        assert!(
            f.les
                .block(FftDomain::Time, 512)
                .iter()
                .all(|z| *z == Complex::ZERO)
        );
    }
    // bosonic zero mode w = mu = 0 with a linear zero crossing
    let lin = |x: f64| x * (-x * x).exp();
    let mut g = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 1);
    from_dos_steady(
        &mut g,
        Sign::Bose,
        &lin,
        2.0,
        0.0,
        FftIntegralMethod::Trapez,
        None,
        None,
        100,
        20,
    );
    let mut f = g.clone();
    equilibrate_lesser(&mut f, Sign::Bose, 2.0, 0.0);
    assert!(
        f.les
            .time
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    );
    let r = &f.ret.freq;
    let spec = |n: usize| -(r[n] - r[n].conj()) / (2.0 * PI * Complex::new(0.0, 1.0));
    let slope = 0.5 * ((spec(1) - spec(0)) + (spec(0) - spec(1023))) / f.grid.dw;
    assert!(
        (f.les.freq[0] - (-2.0 * PI * Complex::new(0.0, 1.0) / 2.0) * slope).abs()
            < 1e-12 * slope.abs()
    );
    assert!((f.les.distance(&g.les, FftDomain::Time) / 1024.0) < 1e-4);
    // non-zero and non-linear zero modes
    let bads: Vec<&dyn Fn(f64) -> f64> =
        vec![&|x: f64| (-x * x).exp(), &|x: f64| x * x * (-x * x).exp()];
    for bad in bads {
        let mut g = SteadyGreen::new(SteadyGrid::new(1024, 0.1), 1);
        from_dos_steady(
            &mut g,
            Sign::Fermi,
            bad,
            2.0,
            0.0,
            FftIntegralMethod::Trapez,
            None,
            None,
            100,
            20,
        );
        assert!(panics_with(
            move || {
                let mut gg = g.clone();
                equilibrate_lesser(&mut gg, Sign::Bose, 2.0, 0.0);
            },
            "equilibrate_lesser: the spectral function does not vanish linearly at omega = mu"
        ));
    }
}

#[test]
fn algorithms_density_matrices() {
    // the density matrices at t = 0 read the Matsubara and mixing rows
    // alone, so the contour objects need no real-time extent (k + 1 = 6
    // suffices); the steady objects keep the full grid
    let (h, nt, ntc, ntau, beta, mu) = (0.01f64, 1024i64, 8i64, 100i64, 10.0, 0.0);
    let mut gn = SteadyGreen::new(SteadyGrid::new(nt, h), 1);
    let dos = GaussianDos::new(0.0, 2.0);
    from_dos_steady(
        &mut gn,
        Sign::Fermi,
        &|x| dos.at(x),
        beta,
        mu,
        FftIntegralMethod::Trapez,
        None,
        None,
        100,
        20,
    );
    let cont = steady_algorithms_contour(ntc + 1, ntau + 1, 1, h, beta);
    let mut gc = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    from_dos(
        &mut gc,
        &|x| dos.at(x),
        dos.lo,
        dos.hi,
        beta,
        h,
        mu,
        100,
        20,
    );
    let rhoc = density_matrix(&gc, 0);
    let rhon = steady_density_matrix(&gn, Sign::Fermi);
    assert!((rhoc.get(0, 0).re - rhon[0].re).abs() < 1e-6);
    // (the invalid integer sign is unrepresentable)
    // convolution density matrix
    let dosb = GaussianDos::new(0.0, 4.0);
    let an = gn.clone();
    let mut bn = SteadyGreen::new(SteadyGrid::new(nt, h), 1);
    from_dos_steady(
        &mut bn,
        Sign::Fermi,
        &|x| dosb.at(x),
        beta,
        mu,
        FftIntegralMethod::Trapez,
        None,
        None,
        100,
        20,
    );
    let mut bc = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    from_dos(
        &mut bc,
        &|x| dosb.at(x),
        dosb.lo,
        dosb.hi,
        beta,
        h,
        mu,
        100,
        20,
    );
    let a0 = an.clone();
    let b0 = bn.clone();
    let rhon = steady_convolution_density_matrix(&an, &bn, Sign::Fermi);
    assert_eq!(an.ret.time, a0.ret.time);
    assert_eq!(bn.ret.time, b0.ret.time);
    let rhoc =
        convolution_density_matrix(0, &gc, &gc, None, &bc, &bc, &Integrator::new(5), beta, h);
    assert!((rhoc.get(0, 0).re - rhon[0].re).abs() < 1e-3);
    assert!(panics_with(
        || steady_convolution_density_matrix(
            &an,
            &SteadyGreen::new(SteadyGrid::new(nt, h), 2),
            Sign::Fermi
        ),
        "convolution_density_matrix: input mismatch"
    ));
    assert!(panics_with(
        || steady_convolution_density_matrix(
            &an,
            &SteadyGreen::new(SteadyGrid::new(2 * nt, h), 1),
            Sign::Fermi
        ),
        "convolution_density_matrix: input mismatch"
    ));
}

#[test]
fn algorithms_bubble_vs_contour() {
    let (nft, ntau, beta, h) = (32i64, 20i64, 10.0f64, 0.1);
    let nt = nft / 2 - 1;
    let ca = steady_algorithms_contour(nt + 1, ntau + 1, 2, h, beta);
    let cb = steady_algorithms_contour(nt + 1, ntau + 1, 1, h, beta);
    let mut a = ContourGreen::new(&ca, Sign::Fermi, Complex::ZERO);
    let mut b = ContourGreen::new(&cb, Sign::Fermi, Complex::ZERO);
    for t in 0..=nt {
        for t1 in 0..=t {
            let mr_base = |i: i64, j: i64| {
                Complex::new(
                    0.1 * t as f64 + 0.01 * t1 as f64 * t1 as f64 + 0.01 * i as f64,
                    -0.02 * j as f64,
                )
            };
            let ml_base = |i: i64, j: i64| {
                Complex::new(
                    0.05 * t1 as f64 + 0.02 * i as f64 + 0.01 * t as f64 * t as f64,
                    0.03 * j as f64 + 0.005 * t as f64 * t1 as f64,
                )
            };
            let mut mr = vec![Complex::ZERO; 4];
            let mut ml = vec![Complex::ZERO; 4];
            for i in 0..2i64 {
                for j in 0..2i64 {
                    mr[(i * 2 + j) as usize] = mr_base(i, j);
                    ml[(i * 2 + j) as usize] = ml_base(i, j);
                }
            }
            let br0 = Complex::new(0.2 * t as f64 + 0.05 * t1 as f64, -0.1 * t1 as f64 + 0.03);
            let bl0 = Complex::new(0.1 * t1 as f64 + 0.03 * t as f64, 0.1 * t as f64 + 0.02);
            let (mut mr, mut ml) = (mr, ml);
            let (mut br, mut bl) = (vec![br0], vec![bl0]);
            if t == t1 {
                let ml0 = ml.clone();
                let mr0 = mr.clone();
                for q in 0..4usize {
                    let j2 = (q % 2) * 2 + q / 2;
                    ml[q] = ml0[q] - ml0[j2].conj();
                    mr[q] = mr0[q] - mr0[j2].conj();
                }
                br[0] = br[0] - br[0].conj();
                bl[0] = bl[0] - bl[0].conj();
            }
            a.ret.raw_block_at_mut(t, t1).copy_from_slice(&mr);
            a.less.raw_block_at_mut(t1, t).copy_from_slice(&ml);
            b.ret.raw_block_at_mut(t, t1).copy_from_slice(&br);
            b.less.raw_block_at_mut(t1, t).copy_from_slice(&bl);
        }
    }
    let mut an = SteadyGreen::new(SteadyGrid::new(nft, h), 2);
    let mut bn = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    contour_to_steady(&mut an, &a, nt);
    contour_to_steady(&mut bn, &b, nt);
    for bc in [0, 1] {
        for order in 1..=2 {
            let mut cc = ContourGreen::new(&ca, Sign::Bose, Complex::ZERO);
            let mut cn2 = SteadyGreen::new(SteadyGrid::new(nft, h), 2);
            for i in 0..2usize {
                for j in 0..2usize {
                    if order == 1 {
                        if bc == 0 {
                            bubble1(nt, &mut cc, i, j, &a, &a, i, j, &b, &b, 0, 0);
                            bubble1_steady(&mut cn2, i, j, &an, i, j, &bn, 0, 0);
                        } else {
                            bubble2(nt, &mut cc, i, j, &a, &a, i, j, &b, &b, 0, 0);
                            bubble2_steady(&mut cn2, i, j, &an, i, j, &bn, 0, 0);
                        }
                    } else if bc == 0 {
                        bubble1(nt, &mut cc, i, j, &b, &b, 0, 0, &a, &a, i, j);
                        bubble1_steady(&mut cn2, i, j, &bn, 0, 0, &an, i, j);
                    } else {
                        bubble2(nt, &mut cc, i, j, &b, &b, 0, 0, &a, &a, i, j);
                        bubble2_steady(&mut cn2, i, j, &bn, 0, 0, &an, i, j);
                    }
                }
            }
            let mut cn1 = SteadyGreen::new(SteadyGrid::new(nft, h), 2);
            contour_to_steady(&mut cn1, &cc, nt);
            assert!(cn1.distance(&cn2, FftDomain::Time) < 1e-10);
        }
    }
    // scalar version resets the output
    let mut cs = SteadyGreen::new(SteadyGrid::new(nft, h), 1);
    cs.ret.time.fill(Complex::new(9.0, 0.0));
    cs.les.time.fill(Complex::new(9.0, 0.0));
    bubble1_steady_scalar(&mut cs, &bn, &bn);
    for q in (nft / 2) as usize..nft as usize {
        assert_eq!(cs.ret.time[q], Complex::ZERO);
    }
    assert_eq!(cs.les.time[(nft / 2) as usize], Complex::ZERO);
    assert!(panics_with(
        || bubble2_steady(&mut cs, 0, 1, &bn, 0, 0, &bn, 0, 0),
        "orbital index of C out of range"
    ));
    assert!(panics_with(
        || bubble2_steady_scalar(
            &mut cs,
            &bn,
            &SteadyGreen::new(SteadyGrid::new(2 * nft, h), 1)
        ),
        "A, B, and C must have the same number of grid points"
    ));
}

#[test]
fn algorithms_contour_round_trip() {
    let (nft, sz, ntau) = (32i64, 2usize, 20i64);
    let nt = nft / 2 - 1;
    let h = 0.1f64;
    let mut gn = SteadyGreen::new(SteadyGrid::new(nft, h), sz);
    for t in 0..=nt {
        let mut mr = vec![Complex::ZERO; sz * sz];
        let mut ml = vec![Complex::ZERO; sz * sz];
        for i in 0..sz as i64 {
            for j in 0..sz as i64 {
                mr[(i * sz as i64 + j) as usize] = Complex::new(
                    0.01 * t as f64 + 0.001 * i as f64,
                    -0.002 * j as f64 + 0.1 * t as f64,
                );
                ml[(i * sz as i64 + j) as usize] = Complex::new(
                    0.002 * t as f64 + 0.001 * i as f64,
                    0.001 * j as f64 + 0.1 * t as f64 * t as f64,
                );
            }
        }
        if t == 0 {
            let ml0 = ml.clone();
            let mr0 = mr.clone();
            for q in 0..(sz * sz) {
                let j2 = (q % sz) * sz + q / sz;
                mr[q] = mr0[q] - mr0[j2].conj();
                ml[q] = ml0[q] - ml0[j2].conj();
            }
        }
        gn.set_ret(t, FftDomain::Time, &mr);
        gn.set_les(t, FftDomain::Time, &ml);
        if t > 0 {
            let mut neg = vec![Complex::ZERO; sz * sz];
            for i in 0..sz {
                for j in 0..sz {
                    neg[i * sz + j] = -ml[j * sz + i].conj();
                }
            }
            gn.set_les(nft - t, FftDomain::Time, &neg);
        }
    }
    let cont = steady_algorithms_contour(nt + 1, ntau + 1, sz as i64, h, 1.0);
    let mut g = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    // sentinels in the Matsubara and mixing components
    g.mat.block_mut(3).fill(Complex::new(7.0, 0.0));
    g.lmix.raw_block_at_mut(2, 4).fill(Complex::new(-5.0, 0.0));
    steady_to_contour(&mut g, &gn);
    assert!(g.mat.block(3).iter().all(|z| *z == Complex::new(7.0, 0.0)));
    assert!(
        g.lmix
            .raw_block_at(2, 4)
            .iter()
            .all(|z| *z == Complex::new(-5.0, 0.0))
    );
    let mut gb = SteadyGreen::new(SteadyGrid::new(nft, h), sz);
    contour_to_steady(&mut gb, &g, nt);
    assert!(gn.distance(&gb, FftDomain::Time) < 1e-12);
    // translation invariance
    assert_eq!(
        g.ret.raw_block_at(nt, 2).to_vec(),
        g.ret.raw_block_at(nt - 2, 0).to_vec()
    );
    // beyond the half grid the values are zero
    let cont2 = steady_algorithms_contour(nft, ntau + 1, sz as i64, h, 1.0);
    let mut g2 = ContourGreen::new(&cont2, Sign::Fermi, Complex::ZERO);
    g2.ret.raw_block_at_mut(nft - 1, 0).fill(Complex::ONE);
    steady_to_contour(&mut g2, &gn);
    assert!(
        g2.ret
            .raw_block_at(nft - 1, 0)
            .iter()
            .all(|z| *z == Complex::ZERO)
    );
    assert!(
        g2.less
            .raw_block_at(0, nft - 1)
            .iter()
            .all(|z| *z == Complex::ZERO)
    );
    assert_eq!(
        g2.ret.raw_block_at(nft - 1, nft / 2).to_vec(),
        gn.ret.block(FftDomain::Time, nft / 2 - 1).to_vec()
    );
    // tstp smaller than the half grid: the tail is zero
    let mut gt = SteadyGreen::new(SteadyGrid::new(nft, h), sz);
    contour_to_steady(&mut gt, &g, 3);
    for q in (4 * sz * sz)..(nft as usize * sz * sz) {
        assert_eq!(gt.ret.time[q], Complex::ZERO);
    }
    assert_eq!(
        gt.ret.block(FftDomain::Time, 3).to_vec(),
        g.ret.raw_block_at(3, 0).to_vec()
    );
    assert!(panics_with(
        || contour_to_steady(&mut gt, &g, -1),
        "contour_to_steady: tstp must be in"
    ));
    assert!(panics_with(
        || contour_to_steady(&mut gt, &g, nt + 1),
        "contour_to_steady: tstp must be in"
    ));
    assert!(panics_with(
        || contour_to_steady(&mut SteadyGreen::new(SteadyGrid::new(nft, h), 1), &g, 2),
        "contour_to_steady: matrix size mismatch"
    ));
    assert!(panics_with(
        || steady_to_contour(&mut g, &SteadyGreen::new(SteadyGrid::new(nft, h), 1)),
        "steady_to_contour: matrix size mismatch"
    ));
}

#[test]
fn algorithms_resampling() {
    let (h1, h2, n1, n2) = (0.01f64, 0.1f64, 1000i64, 100i64);
    let (beta, mu) = (10.0f64, 0.0);
    let dos = GaussianDos::new(0.0, 2.0);
    let mut g1 = SteadyGreen::new(SteadyGrid::new(n1, h1), 1);
    let mut g2 = SteadyGreen::new(SteadyGrid::new(n2, h2), 1);
    from_dos_steady(
        &mut g1,
        Sign::Fermi,
        &|x| dos.at(x),
        beta,
        mu,
        FftIntegralMethod::Trapez,
        None,
        None,
        100,
        20,
    );
    from_dos_steady(
        &mut g2,
        Sign::Fermi,
        &|x| dos.at(x),
        beta,
        mu,
        FftIntegralMethod::Trapez,
        None,
        None,
        100,
        20,
    );
    let g10 = g1.clone();
    let gdo = downsample(&g1, 10);
    assert!((gdo.grid.h - h2).abs() < 1e-14);
    assert!((gdo.grid.dw - g1.grid.dw).abs() < 1e-14);
    assert!((gdo.distance(&g2, FftDomain::Time) / n2 as f64) < 1e-6);
    let gup = upsample(&g2, 10);
    assert!((gup.grid.h - h1).abs() < 1e-14);
    assert_eq!(gup.grid.nft, n1);
    assert!((gup.distance(&g1, FftDomain::Time) / n1 as f64) < 1e-6);
    assert!((resample(&g1, 10).distance(&g2, FftDomain::Time) / n2 as f64) < 1e-6);
    assert!((resample(&g2, -10).distance(&g1, FftDomain::Time) / n1 as f64) < 1e-6);
    assert_eq!(g1.ret.time, g10.ret.time);
    assert!(panics_with(
        || resample(&g1, 0),
        "resample: factor must not be"
    ));
    assert!(panics_with(
        || downsample(&g1, 3),
        "downsample: wrong factor"
    ));
    assert!(panics_with(|| upsample(&g1, 0), "upsample: wrong factor"));
    // SteadyFunction: every factor-th time point
    let mut a = SteadyFunction::new(8, 1);
    for k in 0..8 {
        a.time[k] = Complex::new((k + 1) as f64, 0.0);
        a.freq[k] = Complex::new((k + 11) as f64, 0.0);
    }
    let b = downsample_function(&a, 2);
    assert_eq!(
        b.time,
        vec![
            Complex::new(1.0, 0.0),
            Complex::new(3.0, 0.0),
            Complex::new(5.0, 0.0),
            Complex::new(7.0, 0.0)
        ]
    );
    assert_eq!(
        b.freq,
        vec![
            Complex::new(11.0, 0.0),
            Complex::new(12.0, 0.0),
            Complex::new(17.0, 0.0),
            Complex::new(18.0, 0.0)
        ]
    );
}

/// `observables::steady_density` is the trace of the density matrix: for a
/// diagonal block of independent levels it is (up to the sign of the
/// statistics) the sum of the occupation numbers `f(eps)`, and the
/// off-diagonal entries do not contribute.
#[test]
fn algorithms_steady_density() {
    let (beta, h) = (5.0f64, 0.01f64);
    let mut g = SteadyGreen::new(SteadyGrid::new(64, h), 2);
    let f: Vec<f64> = [-0.4f64, 0.7]
        .iter()
        .map(|e| 1.0 / (1.0 + (beta * e).exp()))
        .collect();
    // fermions: rho = -i G<(0), i.e. G<(0) = diag(i f(eps)) plus an
    // off-diagonal entry
    g.set_les(
        0,
        FftDomain::Time,
        &[
            Complex::new(0.0, f[0]),
            Complex::new(0.3, -0.2),
            Complex::new(-0.1, 0.4),
            Complex::new(0.0, f[1]),
        ],
    );
    assert_eq!(
        steady_density(&g, Sign::Fermi),
        Complex::new(f[0] + f[1], 0.0)
    );
    // bosons: rho = +i G<(0)
    assert_eq!(
        steady_density(&g, Sign::Bose),
        Complex::new(-(f[0] + f[1]), 0.0)
    );
}

/// `equilibrium::from_dos_mat` fills the Matsubara component alone: for a
/// normalized, particle-hole symmetric density of states at `mu = 0` the
/// diagonal is the real, symmetric `G^M(tau)` with
/// `G^M(0) = G^M(beta) = -1/2` (fermions), the off-diagonal entries are
/// zero and the real-time components are left alone.
#[test]
fn algorithms_from_dos_mat() {
    let (h, beta, mu) = (0.01f64, 10.0, 0.0);
    let cont = steady_algorithms_contour(8, 100, 2, h, beta);
    let dos = GaussianDos::new(0.0, 2.0);
    // the default window of the type cuts the tails at 6 sigma (a mass of
    // 2e-9): integrate the whole normalized density of states
    let (lo, hi) = (-40.0f64, 40.0);
    let fill = Complex::new(7.0, -3.0);
    let mut g = ContourGreen::new(&cont, Sign::Fermi, fill);
    from_dos_mat(&mut g, &|x| dos.at(x), lo, hi, beta, mu, 100, 20);
    assert!(
        g.ret
            .raw()
            .iter()
            .chain(g.less.raw())
            .chain(g.lmix.raw())
            .all(|z| *z == fill),
        "from_dos_mat wrote a real-time component"
    );
    let ntau = cont.ntau;
    for m in 0..=ntau {
        let v = g.get_mat(m, 0, 0);
        assert_eq!(v.im, 0.0, "m {m}: G^M is not real");
        assert!(
            (v - g.get_mat(ntau - m, 0, 0)).abs() < 1e-10,
            "m {m}: G^M(tau) != G^M(beta - tau)"
        );
        assert_eq!(g.get_mat(m, 1, 1), v);
        assert_eq!(
            (g.get_mat(m, 0, 1), g.get_mat(m, 1, 0)),
            (Complex::ZERO, Complex::ZERO)
        );
    }
    // G^M(0) + G^M(beta) = -1 for any normalized fermionic density of
    // states; here both equal -1/2
    assert!(
        (g.get_mat(0, 0, 0) + Complex::new(0.5, 0.0)).abs() < 1e-10,
        "G^M(0) = {}",
        g.get_mat(0, 0, 0)
    );
    assert!(
        (g.get_mat(ntau, 0, 0) + Complex::new(0.5, 0.0)).abs() < 1e-10,
        "G^M(beta) = {}",
        g.get_mat(ntau, 0, 0)
    );
    // rejected arguments
    let mut q = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    assert!(panics_with(
        || from_dos_mat(&mut q, &|x| dos.at(x), lo, hi, beta, mu, 100, 21),
        "nn must be even and >= 20, got 21"
    ));
    assert!(panics_with(
        || from_dos_mat(&mut q, &|x| dos.at(x), lo, hi, beta, mu, 0, 20),
        "limit must be >= 1"
    ));
    assert!(panics_with(
        || from_dos_mat(&mut q, &|x| dos.at(x), lo, hi, 0.0, mu, 100, 20),
        "beta must be positive"
    ));
    let rect = Contour::new(7, 99, 1, 2, 7.0 * h, beta);
    let mut q = ContourGreen::new(&rect, Sign::Fermi, Complex::ZERO);
    assert!(panics_with(
        || from_dos_mat(&mut q, &|x| dos.at(x), lo, hi, beta, mu, 100, 20),
        "G must be square"
    ));
}
