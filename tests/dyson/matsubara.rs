// Project : KadanoffBaym
// File    : tests/dyson/matsubara.rs
// Purpose : the Matsubara Dyson equation solvers
//

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::weights::Integrator;

use kadanoffbaym::base::matsubara_seed;
use kadanoffbaym::dyson::{dyson_mat, dyson_mat_cg, dyson_mat_fixpoint, dyson_mat_kernel};
use kadanoffbaym::equilibrium::from_ham_mat;
use kadanoffbaym::fourier::{matsubara_dft, matsubara_ft_direct};

use super::tutil::{
    constant_time_function, embed_sigma, embedded_hamiltonian, nan_max, test_hamiltonian_a,
    test_hamiltonian_b, test_interaction,
};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, MatComp, Sign, TimeFunction};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Embedding model: the (a,a) block of the free Green's function of
/// `Hfull = [Ha V; V' Hb]` solves the Dyson equation for Ha with
/// `Sigma = V gb V'` .
fn embedded_green(
    ha: &DenseMat,
    hb: &DenseMat,
    v: &DenseMat,
    mu: f64,
    beta: f64,
    ntau: usize,
    sign: Sign,
) -> (Contour, ContourGreen, ContourGreen, TimeFunction) {
    let (da, db) = (ha.nrows(), hb.nrows());
    let gfull = free_matsubara_green(&embedded_hamiltonian(ha, hb, v), mu, beta, ntau, sign);

    let contour = Contour::new(1, ntau as i64, da as i64, da as i64, 1.0, beta);
    let mut g_exact = ContourGreen::new(&contour, sign, Complex::ZERO);
    for m in 0..=(ntau as i64) {
        for i in 0..da {
            for j in 0..da {
                g_exact.set_mat(m, i, j, gfull.block(m as usize)[i * (da + db) + j]);
            }
        }
    }
    let sigma = embed_sigma(&contour, hb, v, mu, beta, 1.0, sign);
    let h = constant_time_function(1, ha);
    (contour, sigma, g_exact, h)
}

/// Matsubara Green's function of the free hermitian Hamiltonian `h0`
/// ; `ntau` is the number of imaginary time
/// intervals.
fn free_matsubara_green(h0: &DenseMat, mu: f64, beta: f64, ntau: usize, sign: Sign) -> MatComp {
    let d = h0.nrows();
    let mut g = MatComp::new(ntau, d, d, Complex::ZERO);
    let h = constant_time_function(1, h0);
    from_ham_mat(&mut g, mu, &h, beta, sign);
    g
}

/// Hamiltonian `B` of the Matsubara tests: real and symmetric.
fn hamiltonian_b() -> DenseMat {
    DenseMat::from_rows(&[
        vec![Complex::new(1.0, 0.0), Complex::new(0.2, 0.0)],
        vec![Complex::new(0.2, 0.0), Complex::new(1.5, 0.0)],
    ])
}

fn max_abs(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0, nan_max)
}

/// The embedding model of the Matsubara tests: the fixture Hamiltonian `A`
/// and interaction coupled to `hamiltonian_b`, for fermions at `mu = 0`
/// and `beta = 5` on a grid of `ntau` imaginary time intervals.
fn model(ntau: usize) -> (Contour, ContourGreen, ContourGreen, TimeFunction) {
    embedded_green(
        &test_hamiltonian_a(),
        &hamiltonian_b(),
        &test_interaction(),
        0.0,
        5.0,
        ntau,
        Sign::Fermi,
    )
}

/// `dyson_mat` on `g` with the self-energy `sigma` and the Hamiltonian
/// `h` of the solution order `k` (the fixed-point method at `mu = 0`,
/// `beta = 5`).
fn solve_matsubara(g: &mut ContourGreen, sigma: &ContourGreen, h: &TimeFunction, k: i64) {
    dyson_mat(
        g,
        sigma,
        0.0,
        h,
        5.0,
        k,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
#[should_panic(expected = "matsubara_ft_direct: unsupported order")]
fn ft_direct_rejects_order_two() {
    let a = MatComp::new(64, 1, 1, Complex::ONE);
    let mdft = matsubara_dft(&a, Sign::Fermi);
    let _ = matsubara_ft_direct(1, &a, &mdft, Sign::Fermi, 4.0, 2);
}

#[test]
fn matsubara_seed_embedding() {
    let beta = 5.0f64;
    let ntau = 200usize; // 201 points
    for &sign in &[Sign::Fermi, Sign::Bose] {
        let mu = if sign == Sign::Fermi { 0.0 } else { -2.0 };
        let (_c, sigma, g_exact, h) = embedded_green(
            &test_hamiltonian_a(),
            &hamiltonian_b(),
            &test_interaction(),
            mu,
            beta,
            ntau,
            sign,
        );
        let i5 = Integrator::new(5);
        let (g0, f) = dyson_mat_kernel(&g_exact, &sigma, mu, &h, beta, &i5);

        // (1 + F) X = G0: the seed is limited by the truncated sum
        let mut x = MatComp::new(ntau, 2, 2, Complex::ZERO);
        matsubara_seed(&mut x, &f, &g0, beta, sign, 5, 3);
        let d = max_abs(x.raw(), g_exact.mat.raw());
        assert!(d < 2e-3, "seed vs exact: {d}");

        // F = 0: the seed reproduces B
        let z = MatComp::new(ntau, 2, 2, Complex::ZERO);
        matsubara_seed(&mut x, &z, &g0, beta, sign, 5, 3);
        let d = max_abs(x.raw(), g0.raw());
        assert!(d < 1e-3, "zero kernel: {d}");
    }
}

#[test]
#[should_panic(expected = "the number of imaginary time intervals must be even and")]
fn seed_rejects_odd_intervals() {
    let mut x = MatComp::new(41, 2, 2, Complex::ZERO);
    let f = MatComp::new(41, 2, 2, Complex::ZERO);
    let b = MatComp::new(41, 2, 2, Complex::ONE);
    matsubara_seed(&mut x, &f, &b, 5.0, Sign::Fermi, 5, 3);
}

#[test]
#[should_panic(expected = "X and F are not compatible")]
fn seed_rejects_mismatched_grids() {
    let mut x = MatComp::new(41, 2, 2, Complex::ZERO);
    let f = MatComp::new(40, 2, 2, Complex::ZERO);
    let b = MatComp::new(40, 2, 2, Complex::ONE);
    matsubara_seed(&mut x, &f, &b, 5.0, Sign::Fermi, 5, 3);
}

#[test]
#[should_panic(expected = "Matsubara seed is not finite")]
fn seed_rejects_nan() {
    let mut x = MatComp::new(40, 2, 2, Complex::ZERO);
    let f = MatComp::new(40, 2, 2, Complex::ZERO);
    let mut b = MatComp::new(40, 2, 2, Complex::ONE);
    b.block_mut(3).fill(Complex::new(f64::NAN, 0.0));
    matsubara_seed(&mut x, &f, &b, 5.0, Sign::Fermi, 5, 3);
}

#[test]
fn matsubara_embedding_crosscheck() {
    let (eps1, eps2, lam) = (-1.0f64, 1.0f64, 0.2f64);
    let (mu, beta, ntau) = (0.0f64, 20.0, 400usize); // 401 points
    let mut h2x2 = DenseMat::zeros(2);
    h2x2.set(0, 0, Complex::new(eps1, 0.0));
    h2x2.set(0, 1, Complex::new(0.0, lam));
    h2x2.set(1, 0, Complex::new(0.0, -lam));
    h2x2.set(1, 1, Complex::new(eps2, 0.0));
    let g2x2 = free_matsubara_green(&h2x2, mu, beta, ntau, Sign::Fermi);
    let mut h1 = DenseMat::zeros(1);
    h1.set(0, 0, Complex::new(eps2, 0.0));
    let g22 = free_matsubara_green(&h1, mu, beta, ntau, Sign::Fermi);

    let contour = Contour::new(1, ntau as i64, 1, 1, 1.0, beta);
    let mut g_exact = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut sigma = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=(ntau as i64) {
        g_exact.set_mat(m, 0, 0, g2x2.block(m as usize)[0]);
        sigma.set_mat(
            m,
            0,
            0,
            Complex::new(lam * lam, 0.0) * g22.block(m as usize)[0],
        );
    }
    let mut he = DenseMat::zeros(1);
    he.set(0, 0, Complex::new(eps1, 0.0));
    let h = constant_time_function(1, &he);

    for &method in &[MatsubaraMethod::Fixpoint, MatsubaraMethod::Cg] {
        let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        dyson_mat(&mut g, &sigma, mu, &h, beta, 5, method, true, None, 1e-12);
        let d = g.distance_at(&g_exact, MATSUBARA);
        assert!(d < 1e-7, "{method:?}: {d}");
    }
}

#[test]
fn embedding_model() {
    let beta = 5.0f64;
    let ntau = 160usize; // 161 points
    for &sign in &[Sign::Fermi, Sign::Bose] {
        let mu = if sign == Sign::Fermi { 0.1 } else { -2.0 };
        let (contour, sigma, g_exact, h) = embedded_green(
            &test_hamiltonian_a(),
            &test_hamiltonian_b(),
            &test_interaction(),
            mu,
            beta,
            ntau,
            sign,
        );

        let mut results = Vec::new();
        for &method in &[MatsubaraMethod::Fixpoint, MatsubaraMethod::Cg] {
            let mut g = ContourGreen::new(&contour, sign, Complex::ZERO);
            dyson_mat(&mut g, &sigma, mu, &h, beta, 5, method, true, None, 1e-12);
            let d = g.distance_at(&g_exact, MATSUBARA);
            assert!(d / (ntau as f64) < 1e-7, "{method:?} sign {sign:?}: {d}");
            // hermitian Matsubara component
            for m in 0..=(ntau as i64) {
                let blk = g.mat.block(m as usize);
                let dm = nan_max(
                    (blk[0] - blk[0].conj()).abs(),
                    nan_max(
                        (blk[1] - blk[2].conj()).abs(),
                        (blk[3] - blk[3].conj()).abs(),
                    ),
                );
                assert!(dm < 1e-14, "hermitian at m = {m}");
            }
            results.push(g);
        }
        let d = max_abs(results[0].mat.raw(), results[1].mat.raw());
        assert!(d < 1e-9, "fixpoint vs cg: {d}");

        // the accuracy depends on the integration order
        let mut g1 = ContourGreen::new(&contour, sign, Complex::ZERO);
        dyson_mat(
            &mut g1,
            &sigma,
            mu,
            &h,
            beta,
            1,
            MatsubaraMethod::Fixpoint,
            true,
            None,
            1e-12,
        );
        assert!(
            g1.distance_at(&g_exact, MATSUBARA)
                > 100.0 * results[0].distance_at(&g_exact, MATSUBARA),
            "order 1 must be worse"
        );

        // without the symmetrization the result is still hermitian up to
        // the discretization error
        let mut gn = ContourGreen::new(&contour, sign, Complex::ZERO);
        dyson_mat(
            &mut gn,
            &sigma,
            mu,
            &h,
            beta,
            5,
            MatsubaraMethod::Fixpoint,
            false,
            None,
            1e-12,
        );
        let d = max_abs(gn.mat.raw(), results[0].mat.raw());
        assert!(d < 1e-8, "force_hermitian: {d}");
    }
}

#[test]
fn fixpoint_and_cg_iterations() {
    let (beta, mu) = (5.0f64, 0.0);
    let (contour, sigma, _g_exact, h) = model(80); // 81 points
    let i5 = Integrator::new(5);

    // fixpoint: maxiter = 0 is the seed, the corrections converge
    let mut gref = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat_fixpoint(&mut gref, &sigma, mu, &h, beta, &i5, 30);
    let mut errs = Vec::new();
    for n in 0..=6 {
        let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        dyson_mat_fixpoint(&mut g, &sigma, mu, &h, beta, &i5, n);
        errs.push(g.distance_at(&gref, MATSUBARA));
    }
    assert!(errs[1] < errs[0], "first correction must improve");
    assert!(errs[6] < 1e-10, "converged: {}", errs[6]);

    // CG: no iteration
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    assert_eq!(dyson_mat_cg(&mut g, &sigma, mu, &h, beta, &i5, 0, 1e-12), 0);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    assert_eq!(dyson_mat_cg(&mut g, &sigma, mu, &h, beta, &i5, 40, 1e3), 0);
    // CG: the iteration limit is exhausted
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    assert_eq!(dyson_mat_cg(&mut g, &sigma, mu, &h, beta, &i5, 2, 0.0), 2);
    // CG: stop inside the loop
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let niter = dyson_mat_cg(&mut g, &sigma, mu, &h, beta, &i5, 40, 1e-8);
    assert!((1..40).contains(&niter), "niter = {niter}");
    assert!(g.distance_at(&gref, MATSUBARA) < 1e-6);
    // CG: the default parameters
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat_cg(&mut g, &sigma, mu, &h, beta, &i5, 40, 1e-12);
    assert!(g.distance_at(&gref, MATSUBARA) < 1e-7);
}

#[test]
fn dyson_mat_fourier_matches_exact() {
    let (beta, mu) = (5.0f64, 0.0);
    let (contour, sigma, g_exact, h) = model(40);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat(
        &mut g,
        &sigma,
        mu,
        &h,
        beta,
        5,
        MatsubaraMethod::Fourier,
        true,
        None,
        1e-12,
    );
    // limited by the frequency truncation: 1.5e-3 on 41 Matsubara points
    let d = g.distance_at(&g_exact, MATSUBARA);
    assert!(d < 5e-3, "fourier vs exact: {d}");
}

#[test]
#[should_panic(expected = "solve_order must be in")]
fn reject_solve_order_zero() {
    let (contour, sigma, _g, h) = model(40);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 0);
}

#[test]
#[should_panic(expected = "solve_order must be in")]
fn reject_solve_order_six() {
    let (contour, sigma, _g, h) = model(40);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 6);
}

#[test]
#[should_panic(expected = "G and Sigma must have the same statistics")]
fn reject_statistics_mismatch() {
    let (contour, sigma, _g, h) = model(40);
    let mut g = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 5);
}

#[test]
#[should_panic(expected = "G and Sigma have different sizes")]
fn reject_dimension_mismatch() {
    let (_c, sigma, _g, h) = model(40);
    let c1 = Contour::new(1, 40, 1, 1, 1.0, 5.0);
    let mut g = ContourGreen::new(&c1, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 5);
}

#[test]
#[should_panic(expected = "G and Sigma have different imaginary time grids")]
fn reject_grid_mismatch() {
    let (beta, ntau) = (5.0f64, 40usize);
    let (_c, sigma, _g, h) = model(ntau);
    let c2 = Contour::new(1, (ntau + 2) as i64, 2, 2, 1.0, beta);
    let mut g = ContourGreen::new(&c2, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 5);
}

#[test]
#[should_panic(expected = "the number of imaginary time intervals must be even and")]
fn reject_odd_intervals_in_solver() {
    let (beta, ntau) = (5.0f64, 40usize);
    let (_c, _sigma, _g, h) = model(ntau);
    // ntau + 1 points = odd number of intervals: the seed rejects it
    let c3 = Contour::new(1, (ntau + 1) as i64, 2, 2, 1.0, beta);
    let mut sigma3 = ContourGreen::new(&c3, Sign::Fermi, Complex::ZERO);
    for m in 0..=(ntau as i64 + 1) {
        sigma3.set_mat(m, 0, 0, Complex::new(0.01, 0.0));
        sigma3.set_mat(m, 1, 1, Complex::new(0.01, 0.0));
    }
    let mut g = ContourGreen::new(&c3, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma3, &h, 5);
}

#[test]
#[should_panic(expected = "H is not hermitian at time step")]
fn reject_non_hermitian_hamiltonian() {
    let (contour, sigma, _g, _h) = model(40);
    let mut hn = DenseMat::zeros(2);
    hn.set(0, 0, Complex::new(-1.0, 0.0));
    hn.set(0, 1, Complex::new(0.3, 0.0));
    hn.set(1, 0, Complex::ZERO);
    hn.set(1, 1, Complex::new(0.5, 0.0));
    let h = constant_time_function(1, &hn);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 5);
}

#[test]
#[should_panic(expected = "H is not finite at time step")]
fn reject_nan_hamiltonian() {
    let (contour, sigma, _g, _h) = model(40);
    let mut hn = DenseMat::zeros(2);
    hn.set(0, 0, Complex::new(f64::NAN, 0.0));
    hn.set(1, 1, Complex::new(0.5, 0.0));
    let h = constant_time_function(1, &hn);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigma, &h, 5);
}

#[test]
#[should_panic(expected = "Sigma is not finite")]
fn reject_nan_self_energy() {
    let ntau = 40usize;
    let (contour, _sigma, _g, h) = model(ntau);
    let mut sigman = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=(ntau as i64) {
        sigman.set_mat(m, 0, 0, Complex::new(0.01, 0.0));
        sigman.set_mat(m, 1, 1, Complex::new(0.01, 0.0));
    }
    sigman.set_mat(2, 0, 0, Complex::new(f64::NAN, 0.0));
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    solve_matsubara(&mut g, &sigman, &h, 5);
}

#[test]
fn non_hermitian_self_energy_is_accepted() {
    let (beta, ntau, mu) = (5.0f64, 40usize, 0.0);
    let (contour, sigma, _g, h) = model(40);
    let mut sigmah = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=(ntau as i64) {
        for i in 0..2 {
            for j in 0..2 {
                let mut v2 = sigma.get_mat(m, i, j);
                if i == 0 && j == 1 {
                    v2 += Complex::new(0.0, 0.01);
                }
                sigmah.set_mat(m, i, j, v2);
            }
        }
    }
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat(
        &mut g,
        &sigmah,
        mu,
        &h,
        beta,
        5,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    // the fixed-point and the CG solutions of the same equation agree
    let mut gc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat(
        &mut gc,
        &sigmah,
        mu,
        &h,
        beta,
        5,
        MatsubaraMethod::Cg,
        true,
        None,
        1e-12,
    );
    let d = max_abs(g.mat.raw(), gc.mat.raw());
    assert!(d < 1e-8, "fixpoint vs cg: {d}");
    // the non-hermitian part enters the solution as is
    let mut gh = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    dyson_mat(
        &mut gh,
        &sigma,
        mu,
        &h,
        beta,
        5,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    let d = g.distance_at(&gh, MATSUBARA);
    assert!(d > 1e-6, "non-hermitian vs hermitian self-energy: {d}");
}
