// Project : KadanoffBaym
// File    : tests/convolution/workspace.rs
// Purpose : a reused ConvWorkspace gives the result of a fresh one: the
//           cached f_0 * B^M blocks follow their inputs, and the scratch
//           matrices follow the block shapes
//

use kadanoffbaym::convolution::ConvWorkspace;
use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::convolution_timestep;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, TimeFunction};

use kadanoffbaym::math::rand_c64_scaled;

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const WS_NT: i64 = 7;

const WS_NTAU: i64 = 4;

const WS_BETA: f64 = 2.0;

const WS_H: f64 = 0.1;

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

fn contour(d: usize) -> Contour {
    Contour::new(
        WS_NT,
        WS_NTAU,
        d as i64,
        d as i64,
        WS_NT as f64 * WS_H,
        WS_BETA,
    )
}

/// A square object with all stored blocks drawn from the random stream.
fn green(d: usize, seed: &mut u64) -> ContourGreen {
    let mut g = ContourGreen::zeros(&contour(d));
    for t in 0..=WS_NT {
        for j in 0..=t {
            for x in g.ret_raw_block_mut(t, j) {
                *x = rand_c64_scaled(seed, 1.0);
            }
        }
        for i in 0..=t {
            for x in g.less_raw_block_mut(i, t) {
                *x = rand_c64_scaled(seed, 1.0);
            }
        }
        for m in 0..=WS_NTAU {
            for x in g.lmix_raw_block_mut(t, m) {
                *x = rand_c64_scaled(seed, 1.0);
            }
        }
    }
    for m in 0..=WS_NTAU {
        for x in g.mat_raw_block_mut(m) {
            *x = rand_c64_scaled(seed, 1.0);
        }
    }
    g
}

/// A contour function with all blocks drawn from the random stream.
fn middle(d: usize, seed: &mut u64) -> TimeFunction {
    let mut f = TimeFunction::zeros(WS_NT as usize, d, d);
    for x in f.raw_mut() {
        *x = rand_c64_scaled(seed, 1.0);
    }
    f
}

/// One time step of `C = A * f * B` on the workspace `ws` (`None`: a fresh one).
#[allow(clippy::too_many_arguments)]
fn step(
    n: i64,
    c: &mut ContourGreen,
    a: &ContourGreen,
    acc: &ContourGreen,
    f: Option<&TimeFunction>,
    b: &ContourGreen,
    bcc: &ContourGreen,
    ws: Option<&mut ConvWorkspace>,
) {
    convolution_timestep(
        n,
        c,
        a,
        acc,
        f,
        b,
        bcc,
        &Integrator::new(2),
        WS_BETA,
        WS_H,
        ws,
    );
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// One workspace serves a step without `f` and then steps with `f`, with
/// the Matsubara blocks of `B` changed in place, with a changed `f_0`, and
/// with a `reset()` in between: every step equals the step of a fresh
/// workspace.
#[test]
fn cached_blocks_follow_their_inputs() {
    let d = 2;
    let mut seed = 0x5eed_1a2b_3c4d_5e6f;
    let (a, acc, mut b, bcc) = (
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
    );
    let mut f = middle(d, &mut seed);
    let mut c = ContourGreen::zeros(&contour(d));
    let mut ws = ConvWorkspace::new(d, d, d, d);

    // without `f`, then with `f`
    step(2, &mut c, &a, &acc, None, &b, &bcc, Some(&mut ws));
    let (mut n, mut fresh) = (3, c.clone());
    step(n, &mut c, &a, &acc, Some(&f), &b, &bcc, Some(&mut ws));
    step(n, &mut fresh, &a, &acc, Some(&f), &b, &bcc, None);
    assert!(c.equal(&fresh), "without f, then with f");

    // the Matsubara blocks of B change in place
    n += 1;
    for x in b.mat.raw_mut() {
        *x *= Complex::new(2.0, 0.5);
    }
    fresh = c.clone();
    step(n, &mut c, &a, &acc, Some(&f), &b, &bcc, Some(&mut ws));
    step(n, &mut fresh, &a, &acc, Some(&f), &b, &bcc, None);
    assert!(c.equal(&fresh), "Matsubara blocks of B changed");

    // f_0 changes in place
    n += 1;
    for i in 0..d {
        for j in 0..d {
            let z = f.get(MATSUBARA, i, j);
            f.set(MATSUBARA, i, j, z * Complex::new(0.5, -1.0));
        }
    }
    fresh = c.clone();
    step(n, &mut c, &a, &acc, Some(&f), &b, &bcc, Some(&mut ws));
    step(n, &mut fresh, &a, &acc, Some(&f), &b, &bcc, None);
    assert!(c.equal(&fresh), "f_0 changed");

    // back to a step without `f`
    n += 1;
    fresh = c.clone();
    step(n, &mut c, &a, &acc, None, &b, &bcc, Some(&mut ws));
    step(n, &mut fresh, &a, &acc, None, &b, &bcc, None);
    assert!(c.equal(&fresh), "back to a step without f");

    // `reset()` in between changes nothing
    n += 1;
    ws.reset();
    fresh = c.clone();
    step(n, &mut c, &a, &acc, Some(&f), &b, &bcc, Some(&mut ws));
    step(n, &mut fresh, &a, &acc, Some(&f), &b, &bcc, None);
    assert!(c.equal(&fresh), "after reset");
    assert_eq!(n, WS_NT);
}

/// One workspace over the whole time-step loop equals a fresh workspace at
/// every step, with and without `f`.
#[test]
fn reuse_matches_fresh_workspaces() {
    let d = 2;
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let (a, acc, b, bcc, f) = (
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
        middle(d, &mut seed),
    );
    for with_f in [false, true] {
        let fp = if with_f { Some(&f) } else { None };
        let mut c = ContourGreen::zeros(&contour(d));
        let mut fresh = c.clone();
        let mut ws = ConvWorkspace::new(d, d, d, d);
        for n in 1..=WS_NT {
            step(n, &mut c, &a, &acc, fp, &b, &bcc, Some(&mut ws));
            step(n, &mut fresh, &a, &acc, fp, &b, &bcc, None);
            assert!(c.equal(&fresh), "step {n}, f present: {with_f}");
        }
    }
}

/// A workspace built for other block shapes serves operands with larger
/// blocks, with and without `f`.
#[test]
fn workspace_of_another_shape() {
    let d = 2;
    let mut seed = 0xd1b5_4a32_d0c7_f9e1;
    let (a, acc, b, bcc, f) = (
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
        green(d, &mut seed),
        middle(d, &mut seed),
    );
    for with_f in [false, true] {
        let fp = if with_f { Some(&f) } else { None };
        let mut c = ContourGreen::zeros(&contour(d));
        let mut fresh = c.clone();
        let mut ws = ConvWorkspace::new(1, 1, 1, 1);
        for n in 1..=3 {
            step(n, &mut c, &a, &acc, fp, &b, &bcc, Some(&mut ws));
            step(n, &mut fresh, &a, &acc, fp, &b, &bcc, None);
            assert!(c.equal(&fresh), "step {n}, f present: {with_f}");
        }
    }
}
