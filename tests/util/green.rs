// Project : KadanoffBaym
// File    : tests/util/green.rs
// Purpose : the block norm, the random full Green's function, the
//           moving-window helpers and the moving-window row error
//

use super::support::nan_max;

use kadanoffbaym::variants::init_from_green;

use kadanoffbaym::math::rand_c64_scaled;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, MovingGreen, Sign};

// ------------------------------------------------------------------
// block norm
// ------------------------------------------------------------------

/// Frobenius norm of a block of components.
pub fn block_norm(block: &[Complex]) -> f64 {
    block.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

// ------------------------------------------------------------------
// random full Green's function
// ------------------------------------------------------------------

/// A full Green's function with random retarded and lesser components;
/// the equal-time blocks are made anti-hermitian. The Matsubara and
/// mixing components are zero.
pub fn random_realtime_green(cont: &Contour, sign: Sign, state: &mut u64) -> ContourGreen {
    let d = cont.size1 as usize;
    let anti_hermitian = |r: &[Complex]| {
        let mut a = r.to_vec();
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] = (r[i * d + j] - r[j * d + i].conj()) / 2.0;
            }
        }
        a
    };
    let mut f = ContourGreen::new(cont, sign, Complex::ZERO);
    for n in 1..=(cont.nt + 1) {
        for m in 1..=n {
            let r: Vec<Complex> = (0..(d * d)).map(|_| rand_c64_scaled(state, 1.0)).collect();
            let rr = if m == n { anti_hermitian(&r) } else { r };
            f.ret.raw_block_at_mut(n - 1, m - 1).copy_from_slice(&rr);
            let l: Vec<Complex> = (0..(d * d)).map(|_| rand_c64_scaled(state, 1.0)).collect();
            let ll = if m == n { anti_hermitian(&l) } else { l };
            f.less.raw_block_at_mut(m - 1, n - 1).copy_from_slice(&ll);
        }
    }
    f
}

// ------------------------------------------------------------------
// moving-window helpers
// ------------------------------------------------------------------

/// Moving copy of the full function `x` (hermitian partner `xcc`) with
/// the leading 0-based time step `n` .
pub fn moving_from_full(x: &ContourGreen, xcc: &ContourGreen, tc: i64, n: i64) -> MovingGreen {
    let mut m = MovingGreen::new(tc, x.ret.size1, x.sign);
    init_from_green(&mut m, x, xcc, n);
    m
}

/// Fill the leading row of the moving function from the full functions,
/// the same rule as `init_from_green`: the retarded blocks from `x`, the
/// lesser blocks from the negative adjoint partner `xcc` .
pub fn fill_row(xm: &mut MovingGreen, x: &ContourGreen, xcc: &ContourGreen) {
    let n = xm.tstp;
    let d = xm.ret.size1;
    for j in 0..=xm.tc.min(n) {
        let r = x.ret.raw_block_at(n, n - j);
        xm.ret.mblock_mut(0, j).copy_from_slice(r);
        let s = xcc.less.raw_block_at(n - j, n);
        let blk = xm.less.mblock_mut(0, j);
        for a in 0..d {
            for b in 0..d {
                blk[a * d + b] = -s[b * d + a].conj();
            }
        }
    }
}

/// `-block^dagger` of a flat row-major `d x d` block.
pub fn negative_adjoint(block: &[Complex], d: usize) -> Vec<Complex> {
    (0..d * d)
        .map(|k| -block[(k % d) * d + k / d].conj())
        .collect()
}

// ------------------------------------------------------------------
// moving-window row error
// ------------------------------------------------------------------

/// Row-wise (ret, less) max-error of a moving window vs the full green at
/// step `n` (shared by the dyson/vie2 moving tests, reference
/// `dm_rowerr`).
pub fn moving_row_error(gm: &MovingGreen, g: &ContourGreen, n: i64) -> (f64, f64) {
    let (mut er, mut el) = (0.0f64, 0.0f64);
    for j in 0..=gm.tc {
        if n - j < 0 {
            continue;
        }
        let gr = gm.ret_block(n, n - j);
        let fr = g.ret_block(n, n - j);
        for (x, y) in gr.iter().zip(fr.raw().iter()) {
            er = nan_max(er, (*x - *y).abs());
        }
        let gl = gm.less_block(n - j, n);
        let fl = g.less_block(n - j, n);
        for (x, y) in gl.iter().zip(fl.raw().iter()) {
            el = nan_max(el, (*x - *y).abs());
        }
    }
    (er, el)
}
