// Project : KadanoffBaym
// File    : tests/moving/solvers.rs
// Purpose : point-wise comparison of the moving solvers with the
//           reference data
//
// The reference time step `step` of a series record is the 0-based time
// step of the Rust moving types. The primary condition is
// |actual - expected| <= 1e-10 + 1e-10 |expected| for every record.

use std::collections::BTreeMap;

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::types::{MovingGreen, MovingTimeFunction};
use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::{bubble1_moving_herm, bubble2_moving_herm};
use kadanoffbaym::dyson::{MovingDysonWorkspace, dyson, dyson_moving_timestep};
use kadanoffbaym::equilibrium::from_ham;
use kadanoffbaym::observables::kinetic_energy_trunc;
use kadanoffbaym::variants::{init_from_function, init_from_green_herm};
use kadanoffbaym::vie2::{MovingVie2Workspace, vie2_moving_timestep};

use super::util::RefData;

use super::util::read_ref;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

// ------------------------------------------------------------------
// helper types
// ------------------------------------------------------------------

struct MovCase {
    gm: MovingGreen,
    sm: MovingGreen,
    wm: MovingGreen,
    hm: MovingTimeFunction,
    n: i64,
    mu: f64,
    h: f64,
}

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn constant_hamiltonian(size: usize) -> DenseMat {
    if size == 1 {
        let mut m = DenseMat::zeros(1);
        m.set(0, 0, Complex::new(-0.3, 0.0));
        m
    } else {
        let mut m = DenseMat::zeros(2);
        m.set(0, 0, Complex::new(-0.3, 0.0));
        m.set(0, 1, Complex::new(0.0, 0.2));
        m.set(1, 0, Complex::new(0.0, -0.2));
        m.set(1, 1, Complex::new(0.4, 0.0));
        m
    }
}

fn reference_ok(a: Complex, b: Complex) -> bool {
    (a - b).abs() <= 1e-10 + 1e-10 * b.abs()
}

fn reference_ok_real(a: f64, b: Complex) -> bool {
    (a - b.re).abs() <= 1e-10 + 1e-10 * b.re.abs()
}

fn reference_path(name: &str) -> String {
    format!("{}/data/test/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Inputs of the reference generator (reference `reference_solver_case`;
fn reference_solver_case(size: usize, k: i64, md: &BTreeMap<String, String>) -> MovCase {
    let nt: i64 = md["nt"].parse().unwrap();
    let ntau: i64 = md["ntau"].parse().unwrap();
    let tc: i64 = md["tc"].parse().unwrap();
    let (beta, h, mu) = (1.0f64, 0.02, -0.1);
    let cont = Contour::new(nt, ntau, size as i64, size as i64, nt as f64 * h, beta);
    let h0 = constant_hamiltonian(size);
    let mut sigma = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    from_ham(&mut sigma, mu, &h0, beta, h);
    for n in 0..=nt {
        for m in 0..=n {
            let f = Complex::new(0.3 * (-(((n - m) as f64) * h).powi(2)).exp(), 0.0);
            let blk = sigma.ret.raw_block_at_mut(n, m);
            for z in blk.iter_mut() {
                *z *= f;
            }
            let blk = sigma.less.raw_block_at_mut(m, n);
            for z in blk.iter_mut() {
                *z *= f;
            }
        }
    }
    for z in sigma.lmix.raw_mut().iter_mut() {
        *z = Complex::ZERO;
    }
    for z in sigma.mat.raw_mut().iter_mut() {
        *z = Complex::ZERO;
    }
    let mut hf = TimeFunction::new(nt as usize, size, size, Complex::ZERO);
    for t in -1..=nt {
        for a in 0..size {
            for b in 0..size {
                hf.set(t, a, b, h0.get(a, b));
            }
        }
    }
    let mut g = ContourGreen::new(&cont, Sign::Fermi, Complex::ZERO);
    dyson(
        &mut g,
        mu,
        &hf,
        &sigma,
        beta,
        h,
        k,
        MatsubaraMethod::Fixpoint,
        true,
    );
    let mk = |x: &ContourGreen| -> MovingGreen {
        let mut m = MovingGreen::new(tc, x.ret.size1, x.sign);
        init_from_green_herm(&mut m, x, nt);
        m
    };
    let w_full = ContourGreen::new(&cont, Sign::Bose, Complex::ZERO);
    let mut hm = MovingTimeFunction::new(tc, size);
    init_from_function(&mut hm, &hf, nt);
    MovCase {
        gm: mk(&g),
        sm: mk(&sigma),
        wm: mk(&w_full),
        hm,
        n: nt,
        mu,
        h,
    }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn solvers_reference() {
    let d: RefData = read_ref(&reference_path("moving_solver.dat")).unwrap();
    let cases = [(1usize, 1i64), (1, 3), (1, 5), (2, 1), (2, 3), (2, 5)];
    let mut used = 0usize;
    for (ci, &(size, k)) in cases.iter().enumerate() {
        let x = reference_solver_case(size, k, &d.metadata);
        let n = x.n;
        let rows: Vec<_> = d.rows.iter().filter(|r| r.i == ci as i64).collect();
        assert!(!rows.is_empty(), "case {ci} has no rows");
        // bubbles of the orbitals a (G) and b (Sigma), before the Dyson step
        let mut b1: Vec<MovingGreen> = Vec::new();
        let mut b2: Vec<MovingGreen> = Vec::new();
        for a in 0..size {
            for b in 0..size {
                let mut w1 = x.wm.clone();
                bubble1_moving_herm(n, &mut w1, 0, 0, &x.gm, a, a, &x.sm, b, b);
                let mut w2 = x.wm.clone();
                bubble2_moving_herm(n, &mut w2, 0, 0, &x.gm, a, a, &x.sm, b, b);
                b1.push(w1);
                b2.push(w2);
            }
        }
        let kin = kinetic_energy_trunc(n, &x.gm, &x.sm, &Integrator::new(k), x.h);
        // truncated VIE2 G + Sigma * G = G (Q = the window of G), before
        // the Dyson step changes the leading row of x.gm
        let mut gv = x.gm.clone();
        let integ = Integrator::new(k);
        let mut ws = MovingVie2Workspace::new(k, gv.ret.size1);
        vie2_moving_timestep(n, &mut gv, &x.sm, &x.sm, &x.gm, x.h, &integ, &mut ws);
        let mut gm = x.gm.clone();
        let integ = Integrator::new(k);
        let mut ws = MovingDysonWorkspace::new(k, gm.ret.size1);
        dyson_moving_timestep(n, &mut gm, x.mu, &x.hm, &x.sm, x.h, &integ, &mut ws);
        for r in &rows {
            let (a, b) = (r.a as usize, r.b as usize);
            let comp = r.component.as_str();
            let v: Complex = if comp == "kinetic" {
                Complex::new(kin, 0.0)
            } else if comp.starts_with("dyson") {
                let blk = if comp == "dyson_ret" {
                    gm.ret.mblock(0, r.j)
                } else {
                    gm.less.mblock(0, r.j)
                };
                blk[a * size + b]
            } else if comp.starts_with("vie2") {
                let blk = if comp == "vie2_ret" {
                    gv.ret.mblock(0, r.j)
                } else {
                    gv.less.mblock(0, r.j)
                };
                blk[a * size + b]
            } else if comp.starts_with("bubble1") {
                let w = &b1[a * size + b];
                let blk = if comp.ends_with("ret") {
                    w.ret.mblock(0, r.j)
                } else {
                    w.less.mblock(0, r.j)
                };
                blk[0]
            } else {
                let w = &b2[a * size + b];
                let blk = if comp.ends_with("ret") {
                    w.ret.mblock(0, r.j)
                } else {
                    w.less.mblock(0, r.j)
                };
                blk[0]
            };
            let close = if comp == "kinetic" {
                reference_ok_real(kin, r.value)
            } else {
                reference_ok(v, r.value)
            };
            assert!(
                close,
                "case {ci} {comp} ({},{},{},{}): got {v}, want {}",
                r.i, r.j, r.a, r.b, r.value
            );
            used += 1;
        }
    }
    assert_eq!(used, d.rows.len());
}
