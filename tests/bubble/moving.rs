// Project : KadanoffBaym
// File    : tests/bubble/moving.rs
// Purpose : the moving Bubble1/Bubble2 diagrams against the full contour
//           bubbles
//
// The full Green's functions have zero mixing components (the moving
// types do not store them), so the real-time components of the full
// and the moving bubbles agree. The random data use the deterministic
// splitmix64 generator (self-consistent).

use kadanoffbaym::types::MovingGreen;

use kadanoffbaym::convolution::{
    bubble1, bubble1_moving, bubble1_moving_herm, bubble2, bubble2_moving, bubble2_moving_herm,
};
use kadanoffbaym::variants::{forward, init_from_green_herm};

use super::tutil::{
    fill_row, moving_from_full, moving_row_error, nan_max, panics_with, random_realtime_green,
};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};

// ------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------

/// Full Green's function with fixed random real-time data on the contour
/// of `nt_points` (the reference point count); the Matsubara and mixing
/// components are zero .
fn seeded_random_green(nt_points: i64, d: usize, sign: Sign, seed: u64) -> ContourGreen {
    let mut state = seed;
    let cont = Contour::new(
        nt_points - 1,
        3,
        d as i64,
        d as i64,
        (nt_points - 1) as f64 * 0.1,
        1.0,
    );
    random_realtime_green(&cont, sign, &mut state)
}

fn sign_product(sa: Sign, sb: Sign) -> Sign {
    // reference convention: Fermi = -1, Bose = +1; the product +1 is Bose
    if sa.as_i64() * sb.as_i64() == -1 {
        Sign::Fermi
    } else {
        Sign::Bose
    }
}

#[allow(clippy::too_many_arguments)]
fn step_bubble(
    name: i32,
    cm: &mut MovingGreen,
    t: i64,
    d: usize,
    imap: i32,
    am: &MovingGreen,
    accm: &MovingGreen,
    bm: &MovingGreen,
    bccm: &MovingGreen,
) {
    for c1 in 0..d {
        for c2 in 0..d {
            let idx: [usize; 4] = if imap == 0 {
                [d - 1 - c1, d - 1 - c2, c1, c2]
            } else {
                [d - 1 - c1, c2, c1, d - 1 - c2]
            };
            let (a1, a2, b1, b2) = (idx[0], idx[1], idx[2], idx[3]);
            if name == 0 {
                bubble1_moving(t, cm, c1, c2, am, accm, a1, a2, bm, bccm, b1, b2);
            } else {
                bubble2_moving(t, cm, c1, c2, am, accm, a1, a2, bm, bccm, b1, b2);
            }
        }
    }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[test]
fn moving_bubble_full_equivalence() {
    for name in [0i32, 1] {
        for &d in &[1usize, 2] {
            for &(sa, sb) in &[
                (Sign::Fermi, Sign::Fermi),
                (Sign::Fermi, Sign::Bose),
                (Sign::Bose, Sign::Bose),
            ] {
                for &tc in &[3i64, 6] {
                    for &herm in &[true, false] {
                        // both index maps coincide for d = 1
                        let maps: &[i32] = if d == 1 { &[0] } else { &[0, 1] };
                        for &imap in maps {
                            let nt_points = 12i64;
                            let n = 7i64;
                            let a_full = seeded_random_green(nt_points, d, sa, 1);
                            let b_full = seeded_random_green(nt_points, d, sb, 3);
                            let acc_full = if herm {
                                a_full.clone()
                            } else {
                                seeded_random_green(nt_points, d, sa, 2)
                            };
                            let bcc_full = if herm {
                                b_full.clone()
                            } else {
                                seeded_random_green(nt_points, d, sb, 4)
                            };
                            let sp = sign_product(sa, sb);
                            let cont = Contour::new(
                                nt_points - 1,
                                3,
                                d as i64,
                                d as i64,
                                (nt_points - 1) as f64 * 0.1,
                                1.0,
                            );
                            let mut cf = ContourGreen::new(&cont, sp, Complex::ZERO);
                            let cmpless = herm && imap == 0;
                            for m in 0..=(nt_points - 1) {
                                for c1 in 0..d {
                                    for c2 in 0..d {
                                        let idx: [usize; 4] = if imap == 0 {
                                            [d - 1 - c1, d - 1 - c2, c1, c2]
                                        } else {
                                            [d - 1 - c1, c2, c1, d - 1 - c2]
                                        };
                                        let (a1, a2, b1, b2) = (idx[0], idx[1], idx[2], idx[3]);
                                        if name == 0 {
                                            bubble1(
                                                m, &mut cf, c1, c2, &a_full, &acc_full, a1, a2,
                                                &b_full, &bcc_full, b1, b2,
                                            );
                                        } else {
                                            bubble2(
                                                m, &mut cf, c1, c2, &a_full, &acc_full, a1, a2,
                                                &b_full, &bcc_full, b1, b2,
                                            );
                                        }
                                    }
                                }
                            }
                            let mut am = moving_from_full(&a_full, &acc_full, tc, n);
                            let mut accm = moving_from_full(&acc_full, &a_full, tc, n);
                            let mut bm = moving_from_full(&b_full, &bcc_full, tc, n);
                            let mut bccm = moving_from_full(&bcc_full, &b_full, tc, n);
                            let mut cm = MovingGreen::new(tc, d, sp);
                            let empty = ContourGreen::new(&cont, sp, Complex::ZERO);
                            init_from_green_herm(&mut cm, &empty, n);
                            step_bubble(name, &mut cm, n, d, imap, &am, &accm, &bm, &bccm);
                            let (er, el) = moving_row_error(&cm, &cf, n);
                            let e0 = if cmpless { nan_max(er, el) } else { er };
                            assert!(e0 < 1e-12, "row {n}: {e0}");
                            // two forward! steps
                            for s in 1..=2i64 {
                                let pairs: Vec<(&mut MovingGreen, &ContourGreen, &ContourGreen)> = vec![
                                    (&mut am, &a_full, &acc_full),
                                    (&mut accm, &acc_full, &a_full),
                                    (&mut bm, &b_full, &bcc_full),
                                    (&mut bccm, &bcc_full, &b_full),
                                ];
                                for (xm, xf, xccf) in pairs {
                                    forward(xm);
                                    fill_row(xm, xf, xccf);
                                }
                                forward(&mut cm);
                                step_bubble(name, &mut cm, n + s, d, imap, &am, &accm, &bm, &bccm);
                                let (er, el) = moving_row_error(&cm, &cf, n + s);
                                let e = if cmpless { nan_max(er, el) } else { er };
                                assert!(e < 1e-12, "row {}: {e}", n + s);
                            }
                            let (er, el) = moving_row_error(&cm, &cf, n);
                            let eh = if cmpless { nan_max(er, el) } else { er };
                            assert!(eh < 1e-12, "history {n}: {eh}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn moving_bubble_failure_paths() {
    let (d, tc, n) = (2usize, 3i64, 5i64);
    let ffull = seeded_random_green(8, d, Sign::Fermi, 1);
    let bfull = seeded_random_green(8, d, Sign::Bose, 2);
    let a = moving_from_full(&ffull, &ffull, tc, n);
    let mut cb = moving_from_full(&bfull, &bfull, tc, n);
    let mut cf = moving_from_full(&ffull, &ffull, tc, n);
    let a_tc = moving_from_full(&ffull, &ffull, tc + 1, n);
    // wrong leading time step
    assert!(panics_with(
        || {
            bubble1_moving_herm(n + 1, &mut cb, 1, 1, &a, 0, 0, &a, 0, 0);
        },
        "is not the leading time step"
    ));
    // statistics mismatch
    assert!(panics_with(
        || {
            let mut am = moving_from_full(&ffull, &ffull, tc, n);
            bubble1_moving_herm(n, &mut am, 1, 1, &a, 0, 0, &a, 0, 0);
        },
        "the statistics of C must be sign(A) * sign(B)"
    ));
    assert!(panics_with(
        || {
            bubble2_moving_herm(n, &mut cf, 1, 1, &a, 0, 0, &a, 0, 0);
        },
        "the statistics of C must be sign(A) * sign(B)"
    ));
    // orbital index out of bounds
    assert!(panics_with(
        || {
            bubble2_moving(n, &mut cb, 3, 1, &a, &a, 1, 1, &a, &a, 1, 1);
        },
        "orbital index"
    ));
    // cut-off mismatch
    assert!(panics_with(
        || {
            bubble1_moving_herm(n, &mut cb, 1, 1, &a, 0, 0, &a_tc, 0, 0);
        },
        "the cut-offs differ"
    ));
    // uninitialized partner
    assert!(panics_with(
        || {
            let un = MovingGreen::new(tc, d, Sign::Fermi);
            bubble1_moving_herm(n, &mut cb, 1, 1, &a, 0, 0, &un, 0, 0);
        },
        "the moving object is not initialized"
    ));
}
