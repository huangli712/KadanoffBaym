// Project : KadanoffBaym
// File    : tests/moving/vie2.rs
// Purpose : the truncated (moving) VIE2 equation
//
// reference has no moving VIE2; the truncated formulas are those of the
// full kernels without the mixed initial correlations. The random
// data use the deterministic splitmix64 generator (self-consistent).
// The alias check (Q === G) of the reference is subsumed by the Rust
// borrow checker (known deviation).

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::types::MovingGreen;
use kadanoffbaym::weights::Integrator;

use kadanoffbaym::vie2::{MovingVie2Workspace, vie2, vie2_moving_timestep};

use super::tutil::{
    moving_from_full, moving_row_error, nan_max, negative_adjoint, panics_with,
    random_realtime_green,
};
use kadanoffbaym::math::rand_c64_scaled;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Full function with random real-time data, exponentially decaying in
/// t - t'. The Matsubara and mixing components are zero (reference
/// `full_green`).
fn decaying_random_green(cont: &Contour, state: &mut u64, scale: f64) -> ContourGreen {
    let mut x = random_realtime_green(cont, Sign::Fermi, state);
    for n in 1..=(cont.nt + 1) {
        for m in 1..=n {
            let w = Complex::new(scale * (-((n - m) as f64 * 0.05)).exp(), 0.0);
            for z in x.ret.raw_block_at_mut(n - 1, m - 1).iter_mut() {
                *z *= w;
            }
            for z in x.less.raw_block_at_mut(m - 1, n - 1).iter_mut() {
                *z *= w;
            }
        }
    }
    x
}

/// Kernel `F` and its hermitian conjugate partner (shared equal-time
/// lesser; reference `kernel`).
fn kernel(cont: &Contour, state: &mut u64) -> (ContourGreen, ContourGreen) {
    let d = cont.size1 as usize;
    let f = decaying_random_green(cont, state, 0.3);
    let mut fcc = decaying_random_green(cont, state, 0.3);
    for m in 0..=cont.nt {
        let src = f.less.raw_block_at(m, m).to_vec();
        let blk = fcc.less.raw_block_at_mut(m, m);
        blk.copy_from_slice(&negative_adjoint(&src, d));
    }
    (f, fcc)
}
// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn vie2_moving_zero_kernel_gives_q() {
    let (h, beta) = (0.05f64, 1.0);
    for &d in &[1usize, 2] {
        let (nt, tc, k) = (20i64, 9i64, 3i64);
        let mut state = 1u64;
        let cont = Contour::new(nt - 1, 4, d as i64, d as i64, (nt - 1) as f64 * h, beta);
        let q = decaying_random_green(&cont, &mut state, 1.0);
        let z = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
        let n = nt - 1;
        let mut gm = moving_from_full(&z, &z, tc, n);
        let fm = moving_from_full(&z, &z, tc, n);
        let qm = moving_from_full(&q, &q, tc, n);
        let integ = Integrator::new(k);
        let mut ws = MovingVie2Workspace::new(k, gm.ret.size1);
        vie2_moving_timestep(n, &mut gm, &fm, &fm, &qm, h, &integ, &mut ws);
        let mut e = 0.0f64;
        for j in 0..=tc {
            for q in 0..(d * d) {
                e = nan_max(e, (gm.ret.mblock(0, j)[q] - qm.ret.mblock(0, j)[q]).abs());
                e = nan_max(e, (gm.less.mblock(0, j)[q] - qm.less.mblock(0, j)[q]).abs());
            }
        }
        assert!(e < 1e-13, "d = {d}: {e}");
    }
}

#[test]
fn vie2_moving_window_covers_history() {
    let (h, beta) = (0.05f64, 1.0);
    for k in 1..=5i64 {
        for &d in &[1usize, 2] {
            let nt = 2 * k + 6; // KB points
            let mut state = (10 * k + d as i64) as u64;
            // the Matsubara solver of order k needs enough points
            let cont = Contour::new(nt - 1, 12, d as i64, d as i64, (nt - 1) as f64 * h, beta);
            let (f, fcc) = kernel(&cont, &mut state);
            let q = decaying_random_green(&cont, &mut state, 1.0);
            let mut g = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
            let integ = Integrator::new(k);
            vie2(
                &mut g,
                &f,
                &fcc,
                &q,
                &integ,
                beta,
                h,
                MatsubaraMethod::Fixpoint,
            );
            // the full mixing components vanish for this input
            assert!(g.lmix.raw().iter().all(|z| *z == Complex::ZERO));
            for &n0 in &[(2 * k + 3), nt] {
                let n0_r = n0 - 1;
                let tc = n0_r;
                let mut gm = moving_from_full(&g, &g, tc, n0_r);
                let fm = moving_from_full(&f, &fcc, tc, n0_r);
                let fccm = moving_from_full(&fcc, &f, tc, n0_r);
                let qm = moving_from_full(&q, &q, tc, n0_r);
                let integ = Integrator::new(k);
                let mut ws = MovingVie2Workspace::new(k, gm.ret.size1);
                vie2_moving_timestep(n0_r, &mut gm, &fm, &fccm, &qm, h, &integ, &mut ws);
                let (er, el) = moving_row_error(&gm, &g, n0_r);
                assert!(er < 1e-10, "k = {k}, d = {d}: ret {er}");
                assert!(el < 1e-10, "k = {k}, d = {d}: less {el}");
            }
        }
    }
}

#[test]
fn vie2_moving_short_window_finite_history_unchanged() {
    let (h, beta) = (0.05f64, 1.0);
    let (d, nt, tc, k) = (2usize, 30i64, 9i64, 3i64);
    let mut state = 5u64;
    let cont = Contour::new(nt - 1, 4, d as i64, d as i64, (nt - 1) as f64 * h, beta);
    let (f, fcc) = kernel(&cont, &mut state);
    let q = decaying_random_green(&cont, &mut state, 1.0);
    let mut g = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    vie2(
        &mut g,
        &f,
        &fcc,
        &q,
        &Integrator::new(k),
        beta,
        h,
        MatsubaraMethod::Fixpoint,
    );
    let n = nt - 1;
    let mut gm = moving_from_full(&g, &g, tc, n);
    let before = gm.ret.mblock(2, 4).to_vec();
    let fm = moving_from_full(&f, &fcc, tc, n);
    let fccm = moving_from_full(&fcc, &f, tc, n);
    let qm = moving_from_full(&q, &q, tc, n);
    let integ = Integrator::new(k);
    let mut ws = MovingVie2Workspace::new(k, gm.ret.size1);
    vie2_moving_timestep(n, &mut gm, &fm, &fccm, &qm, h, &integ, &mut ws);
    for j in 0..=tc {
        for z in gm.ret.mblock(0, j) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }
        for z in gm.less.mblock(0, j) {
            assert!(z.re.is_finite() && z.im.is_finite());
        }
    }
    assert_eq!(gm.ret.mblock(2, 4), before);
    // the truncation changes the result
    let (er, el) = moving_row_error(&gm, &g, n);
    assert!(nan_max(er, el) > 1e-8, "er {er} el {el}");
}

#[test]
fn vie2_moving_nonzero_mixing_no_full_equivalence() {
    let (h, beta) = (0.05f64, 1.0);
    let (d, nt, k) = (2usize, 14i64, 2i64);
    let mut state = 7u64;
    let cont = Contour::new(nt - 1, 4, d as i64, d as i64, (nt - 1) as f64 * h, beta);
    let (mut f, mut fcc) = kernel(&cont, &mut state);
    let mut q = decaying_random_green(&cont, &mut state, 1.0);
    // nonzero mixing components of the kernel and the source
    for x in [&mut f, &mut fcc, &mut q] {
        for z in x.lmix.raw_mut().iter_mut() {
            *z = Complex::new(0.2, 0.0) * rand_c64_scaled(&mut state, 1.0);
        }
    }
    let mut g = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    vie2(
        &mut g,
        &f,
        &fcc,
        &q,
        &Integrator::new(k),
        beta,
        h,
        MatsubaraMethod::Fixpoint,
    );
    let lmax = g.lmix.raw().iter().map(|z| z.abs()).fold(0.0, nan_max);
    assert!(lmax > 0.01, "{lmax}");
    let n = nt - 1;
    let mut gm = moving_from_full(&g, &g, n - 1, n);
    let fm = moving_from_full(&f, &fcc, n - 1, n);
    let fccm = moving_from_full(&fcc, &f, n - 1, n);
    let qm = moving_from_full(&q, &q, n - 1, n);
    let integ = Integrator::new(k);
    let mut ws = MovingVie2Workspace::new(k, gm.ret.size1);
    vie2_moving_timestep(n, &mut gm, &fm, &fccm, &qm, h, &integ, &mut ws);
    // the retarded component does not depend on the mixing components,
    // the lesser component misses the tv*vt term
    let (er, el) = moving_row_error(&gm, &g, n);
    assert!(er < 1e-10, "ret {er}");
    assert!(el > 1e-6, "less {el}");
}

#[test]
fn vie2_moving_failure_paths() {
    let (h, beta) = (0.05f64, 1.0);
    let (d, nt) = (2usize, 20i64);
    let mut state = 9u64;
    let cont = Contour::new(nt - 1, 4, d as i64, d as i64, (nt - 1) as f64 * h, beta);
    let (f, fcc) = kernel(&cont, &mut state);
    let q = decaying_random_green(&cont, &mut state, 1.0);
    let n = nt - 1;
    let gm = moving_from_full(&q, &q, 7, n);
    let fm = moving_from_full(&f, &fcc, 7, n);
    let fccm = moving_from_full(&fcc, &f, 7, n);
    let qm = moving_from_full(&q, &q, 7, n);
    // tc >= 2k + 2: tc = 7 < 2*3 + 2
    let mut g1 = gm.clone();
    assert!(panics_with(
        || {
            let integ = Integrator::new(3);
            let mut ws = MovingVie2Workspace::new(3, g1.ret.size1);
            vie2_moving_timestep(n, &mut g1, &fm, &fccm, &qm, h, &integ, &mut ws);
        },
        "the truncated solver of order"
    ));
    // wrong leading time step
    let mut g2 = gm.clone();
    assert!(panics_with(
        || {
            let integ = Integrator::new(2);
            let mut ws = MovingVie2Workspace::new(2, g2.ret.size1);
            vie2_moving_timestep(n + 1, &mut g2, &fm, &fccm, &qm, h, &integ, &mut ws);
        },
        "is not the leading time step"
    ));
    // (the alias check Q === G is subsumed by the borrow checker)
    // cut-off mismatch of Q
    let q8 = moving_from_full(&q, &q, 8, n);
    let mut g3 = gm.clone();
    assert!(panics_with(
        || {
            let integ = Integrator::new(2);
            let mut ws = MovingVie2Workspace::new(2, g3.ret.size1);
            vie2_moving_timestep(n, &mut g3, &fm, &fccm, &q8, h, &integ, &mut ws);
        },
        "the cut-offs differ"
    ));
    // uninitialized G
    let mut gun = MovingGreen::new(7, d, Sign::Fermi);
    assert!(panics_with(
        || {
            let integ = Integrator::new(2);
            let mut ws = MovingVie2Workspace::new(2, gun.ret.size1);
            vie2_moving_timestep(n, &mut gun, &fm, &fccm, &qm, h, &integ, &mut ws);
        },
        "the moving object is not initialized"
    ));
    // negative h
    let mut g4 = gm.clone();
    assert!(panics_with(
        || {
            let integ = Integrator::new(2);
            let mut ws = MovingVie2Workspace::new(2, g4.ret.size1);
            vie2_moving_timestep(n, &mut g4, &fm, &fccm, &qm, -h, &integ, &mut ws);
        },
        "h must be positive"
    ));
}
