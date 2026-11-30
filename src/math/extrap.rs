//
// Project : SuDi (苏堤)
// File    : src/math/extrap.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : polynomial extrapolation of a time step
//

//!
//! *Remarks* : *Polynomial Extrapolation*
//!
//! Suppose that the contour function is known at the time steps ``t_{n-l}``
//! (``l = 0, \cdots, k``). The ``k``-th order polynomial approximant through
//! these points is evaluated at ``t_{n+1}``, which yields
//!
//! ```math
//! \begin{equation}
//! y_{n+1} \approx \sum^{k}_{l=0} p^{(k)}_l y_{n-l},
//! \end{equation}
//! ```
//!
//! with
//!
//! ```math
//! \begin{equation}
//! p^{(k)}_l = \sum^{k}_{a=0} (-1)^a P^{(k)}_{al} = (-1)^l \binom{k+1}{l+1}.
//! \end{equation}
//! ```
//!
//! Here ``P^{(k)}_{al}`` denotes the polynomial interpolation weights; the
//! second form evaluates the Lagrange basis of the nodes ``0, .., k`` at
//! ``-1``. The weights are small integers.
//!
//! For the retarded component, the extrapolation is done along the lines
//! of fixed relative time ``t - t'``. For the lesser component, it is done
//! along the stored lines of fixed right time. The hermitian conjugate
//! relations are used if the needed elements are not in the stored triangles.
//!
//! *Remarks* : *Moving-Window Extrapolation*
//!
//! The leading row (`delti = 0`) of a moving window is extrapolated from
//! the rows `1, ⋯, k + 1` with the extrapolation weights of order `k`,
//! usually after the window was moved one step forward; the history rows
//! are not changed. For `deltj < tc - k` the extrapolation runs along the
//! lines of fixed relative time,
//!
//! ```math
//! G(t, t - \\delta_j) = \\sum_{l=0}^{k} p_l\\
//!     G(t - l - 1, t - l - 1 - \\delta_j),
//! ```
//!
//! and for `deltj ≥ tc - k` along the lines of fixed second time,
//! ``G(t, t - \\delta_j) = \\sum_l p_l\\ G(t - l - 1, t - \\delta_j)``. The
//! relative index `deltj - l - 1` is read without a check; `tc ≥ 2k + 1`
//! is required so that every accessed block lies in the window.
//!

use crate::complex::Complex;
use crate::types::{ContourGreen, MovingGreen, TimeFunction};
use crate::weights::Integrator;

use crate::types::adjoint_block_into;

/// Reusable scratch of the moving-window extrapolation: the history
/// snapshot, the block accumulator, and the row-copy buffer, sized once
/// for `(k, tc, d)` and reused across the time-step loop.
///
/// The sizes are fixed at construction: the `_ws` functions panic when
/// the workspace was built for a different order `k`, window width `tc`,
/// or block size `d` than the call passes in. Build one workspace per
/// solver order and window geometry.
pub struct MovingStageWorkspace {
    /// Extrapolation order the scratch was sized for.
    k: i64,

    /// Window width the scratch was sized for.
    tc: i64,

    /// Block dimension the scratch was sized for.
    d: usize,

    /// Snapshot of the `k + 1` history rows, `(k + 1) * (tc + 1)` blocks.
    hist: Vec<Complex>,

    /// Block accumulator.
    gtmp: Vec<Complex>,

    /// Row-copy buffer of `tc + 1` blocks.
    buf: Vec<Complex>,
}

impl MovingStageWorkspace {
    /// Allocate the scratch for extrapolation order `k`, window width
    /// `tc` (the leading index of `MovingGreen`), and `d × d` blocks.
    pub fn new(k: i64, tc: i64, d: usize) -> MovingStageWorkspace {
        let tcl = (tc + 1) as usize;
        let b = d * d;
        MovingStageWorkspace {
            k,
            tc,
            d,
            hist: vec![Complex::ZERO; (k + 1) as usize * tcl * b],
            gtmp: vec![Complex::ZERO; b],
            buf: vec![Complex::ZERO; tcl * b],
        }
    }

    /// Extrapolation order the scratch was sized for.
    pub fn order(&self) -> i64 {
        self.k
    }

    /// Window width (`MovingGreen::tc`) the scratch was sized for.
    pub fn tc(&self) -> i64 {
        self.tc
    }

    /// Block dimension the scratch was sized for.
    pub fn d(&self) -> usize {
        self.d
    }
}

/// Zeroth order (copy) extrapolation of the ret/lmix/less rows to
/// `n + 1` (fixed relative time).
fn extrapolate_copy(n: i64, g: &mut ContourGreen) {
    assert!(n >= 0 && n < g.nt as i64, "extrapolate_copy: 0 <= n < nt");
    let n1 = n + 1;
    // lmix row
    let b = g.size1 * g.size2;
    let rowlen = (g.ntau + 1) * b;
    let off = n as usize * rowlen;
    g.lmix
        .raw_mut()
        .copy_within(off..off + rowlen, off + rowlen);
    // ret row: ret(n1, n1-j) = ret(n, n-j) for j = 0..n
    for j in 0..=n {
        let sb = g.ret.block(g.ret.idx(n, n - j)).to_vec();
        let dst = g.ret.idx(n1, n1 - j);
        g.ret.block_mut(dst).copy_from_slice(&sb);
    }
    // plus the first column: ret(n1, 0) = ret(n, 0)
    {
        let sb = g.ret.block(g.ret.idx(n, 0)).to_vec();
        let dst = g.ret.idx(n1, 0);
        g.ret.block_mut(dst).copy_from_slice(&sb);
    }
    // less rows: less(j, n1) = less(j-1, n) for j = 1..=n1,
    // plus the first row less(0, n1) = less(0, n)
    for j in 1..=n1 {
        let sb = g.less.block(g.less.idx(j - 1, n)).to_vec();
        let dst = g.less.idx(j, n1);
        g.less.block_mut(dst).copy_from_slice(&sb);
    }
    {
        let sb = g.less.block(g.less.idx(0, n)).to_vec();
        let dst = g.less.idx(0, n1);
        g.less.block_mut(dst).copy_from_slice(&sb);
    }
}

/// Extrapolation weights for the order `k` (0 = copy):
/// `p[l] = L_l(-1) = (-1)^l C(k + 1, l + 1)`, the Lagrange basis of the nodes
/// `0, .., k` evaluated at `-1`. The closed form keeps the integer weights
/// exact.
fn extrapolation_weights_order(k: i64) -> Vec<f64> {
    assert!(
        (0..=5).contains(&k),
        "extrapolation order 0 <= k <= 5, got {k}"
    );
    (0..=k)
        .map(|l| {
            // C(k + 1, l + 1) by the multiplicative formula
            let c = (1..=l + 1).fold(1i64, |acc, t| acc * (k + 2 - t) / t);
            if l % 2 == 0 { c as f64 } else { -(c as f64) }
        })
        .collect()
}

/// Polynomial extrapolation of the ret/lmix/less rows of `g` to the time step
/// `n + 1` (0-based `n`) with the order `k` of `integ`: the new row combines
/// the rows `n - k, ..., n` with the weights `p[l] = (-1)^l C(k + 1, l + 1)`,
/// along the lines of fixed relative time for ret and of fixed right time for
/// less. The innermost blocks of the ret and less rows are supplied by the
/// hermitian conjugate relations, which needs square blocks whenever `n <= 2k`;
/// there a non-square `g` is rejected (for `n > 2k` no such block is needed).
/// The order-0 copy has no such restriction.
/// The call reads the stored rows as they are. Repeating it on rows that were
/// themselves extrapolated recurses, and the round-off of such a chain grows
/// like `m^(k + 1)` in the number `m` of extrapolated steps.
pub fn extrapolate_timestep(n: i64, g: &mut ContourGreen, integ: &Integrator) {
    let k = integ.k;
    let n1 = n + 1;
    assert!(n >= k, "extrapolate_timestep: n {n} >= k {k}");
    assert!(n1 <= g.nt as i64, "extrapolate_timestep: n + 1 <= nt");
    // the first k + 1 columns of the ret row and the first k + 1 rows of
    // the less row take the adjoints of stored blocks as long as the rows
    // n - k, .., n reach the diagonal, i.e. for n <= 2 k
    assert!(
        g.size1 == g.size2 || n > 2 * k,
        "extrapolate_timestep: the innermost blocks of the new row are \
         reconstructed through the hermitian conjugate relations, which need \
         square blocks (got {} x {}; this needs n > {}, got n = {n})",
        g.size1,
        g.size2,
        2 * k
    );
    let p = extrapolation_weights_order(k);
    let (s1, s2) = (g.size1, g.size2);
    let b = s1 * s2;
    let mut gtmp = vec![Complex::ZERO; b];
    let mut adj = vec![Complex::ZERO; b];

    // lmix row, every imaginary time point
    for m in 0..=(g.ntau as i64) {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.lmix.idx(n - l, m);
            for (t, s) in gtmp.iter_mut().zip(g.lmix.block(src)) {
                *t += *s * p[l as usize];
            }
        }
        let dst = g.lmix.idx(n1, m);
        g.lmix.block_mut(dst).copy_from_slice(&gtmp);
    }

    // ret row, fixed relative time j = 0..=n - k
    for j in 0..=(n - k) {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.ret.idx(n - l, n - l - j);
            for (t, s) in gtmp.iter_mut().zip(g.ret.block(src)) {
                *t += *s * p[l as usize];
            }
        }
        let dst = g.ret.idx(n1, n1 - j);
        g.ret.block_mut(dst).copy_from_slice(&gtmp);
    }

    // ret row, the first k + 1 columns c = 0..=k
    for c in 0..=k {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            // the block ret(n - l, c) with n - l <= c lies outside the stored
            // triangle: take the adjoint of the stored block ret(c, n - l)
            if n + 1 - l <= c + 1 {
                // src = ret(c, n - l), subtract its adjoint
                let src = g.ret.idx(c, n - l);
                adjoint_block_into(g.ret.block(src), &mut adj, s1, s2);
                for (t, a) in gtmp.iter_mut().zip(&adj) {
                    *t -= *a * p[l as usize];
                }
            } else {
                let src = g.ret.idx(n - l, c);
                for (t, s) in gtmp.iter_mut().zip(g.ret.block(src)) {
                    *t += *s * p[l as usize];
                }
            }
        }
        let dst = g.ret.idx(n1, c);
        g.ret.block_mut(dst).copy_from_slice(&gtmp);
    }

    // less, the first k + 1 rows r = 0..=k
    for r in 0..=k {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            // the block less(n - l, r) with n - l < r lies outside the stored
            // triangle: take the adjoint of the stored block less(r, n - l)
            if n + 1 - l < r + 1 {
                // src = less(n - l, r), subtract its adjoint
                let src = g.less.idx(n - l, r);
                adjoint_block_into(g.less.block(src), &mut adj, s1, s2);
                for (t, a) in gtmp.iter_mut().zip(&adj) {
                    *t -= *a * p[l as usize];
                }
            } else {
                let src = g.less.idx(r, n - l);
                for (t, s) in gtmp.iter_mut().zip(g.less.block(src)) {
                    *t += *s * p[l as usize];
                }
            }
        }
        let dst = g.less.idx(r, n1);
        g.less.block_mut(dst).copy_from_slice(&gtmp);
    }

    // less, fixed relative time: rows r = k + 1..=n + 1, from the blocks
    // less(r - 1 - l, n - l)
    for r in (k + 1)..=n1 {
        gtmp.fill(Complex::ZERO);
        for l in 0..=k {
            let src = g.less.idx(r - 1 - l, n - l);
            for (t, s) in gtmp.iter_mut().zip(g.less.block(src)) {
                *t += *s * p[l as usize];
            }
        }
        let dst = g.less.idx(r, n1);
        g.less.block_mut(dst).copy_from_slice(&gtmp);
    }
}

/// Extrapolate a `TimeFunction` one step:
/// `f[n+1] = sum_l p[l] * f[n-l]` with `p[l] = (-1)^l C(k + 1, l + 1)`.
///
/// The call reads the rows `n - k, ⋯, n` as they are stored. Applying it
/// step after step to rows that were themselves extrapolated is a recursive
/// extrapolation: its round-off grows like `m^(k + 1)` in the number `m` of
/// extrapolated steps (order 5: of the order of `5e-8` after 80 steps and
/// `2e-4` after 320 steps), even for a polynomial that a single step
/// reproduces exactly. The equilibrium construction with
/// `fix_hamiltonian = false` uses the function this way.
pub fn extrapolate_timestep_cf(n: i64, f: &mut TimeFunction, k: i64) {
    let p = extrapolation_weights_order(k);
    assert!(n >= k, "extrapolate_timestep_cf: n >= k");
    assert!(n < f.nt as i64, "extrapolate_timestep_cf: n <= nt-1");
    let nel = f.size1 * f.size2;
    let mut acc = vec![Complex::ZERO; nel];
    for (l, pl) in p.iter().enumerate().take(k as usize + 1) {
        let src = f.block(n - l as i64);
        for (a, s) in acc.iter_mut().zip(src) {
            *a += *s * *pl;
        }
    }
    f.block_mut(n + 1).copy_from_slice(&acc);
}

/// Extrapolate the leading row (`delti = 0`) of the window from the
/// rows `1, .., k+1` with the polynomial extrapolation order `order`
/// (`0` copies the row 1 into the leading row). For `order >= 1` it
/// requires `tc >= 2k + 1` with `k = order`.
///
/// `sws` must have been built for the same `tc` and block size as `g`,
/// and — for `order >= 1` — the same order; a mismatch panics. The order
/// `0` row copy only uses the row buffer, so the workspace order does
/// not matter in that case.
pub fn extrapolate_timestep_moving(
    g: &mut MovingGreen,
    order: i64,
    sws: &mut MovingStageWorkspace,
) {
    assert!(
        (0..=5).contains(&order),
        "order must be in 0:5, got {order}"
    );
    assert!(g.is_initialized(), "the moving object is not initialized");
    let tc = g.tc;
    let d = g.ret.size1;
    if order == 0 {
        assert!(tc >= 1, "extrapolation requires tc >= 1");
        assert!(
            sws.tc() == tc && sws.d() == d,
            "the stage workspace was built for (tc, d) = ({}, {}), \
             the call uses ({tc}, {d})",
            sws.tc(),
            sws.d()
        );
        let b = d * d;
        let n = (tc + 1) as usize * b;
        sws.buf[..n].copy_from_slice(g.ret.mrow(1));
        g.ret.mrow_mut(0).copy_from_slice(&sws.buf[..n]);
        sws.buf[..n].copy_from_slice(g.less.mrow(1));
        g.less.mrow_mut(0).copy_from_slice(&sws.buf[..n]);
        return;
    }
    let k = order;
    assert!(
        sws.order() == k && sws.tc() == tc && sws.d() == d,
        "the stage workspace was built for (k, tc, d) = ({}, {}, {}), \
         the call uses ({k}, {tc}, {d})",
        sws.order(),
        sws.tc(),
        sws.d()
    );
    assert!(
        tc > 2 * k,
        "extrapolation of order {k} requires tc >= {}, got {tc}",
        2 * k + 1
    );
    let p = extrapolation_weights_order(k);
    let b = d * d;
    let tcl = (tc + 1) as usize;
    // the history snapshot and the block accumulator are reused by
    // both components; the vectors live in the workspace
    let hist = &mut sws.hist;
    let gtmp = &mut sws.gtmp;
    for comp in 0..2 {
        // snapshot the rows 1, .., k+1 (the leading row is written
        // while the history rows are read)
        for l in 0..=(k as usize) {
            let src = if comp == 0 {
                g.ret.mrow(l as i64 + 1)
            } else {
                g.less.mrow(l as i64 + 1)
            };
            hist[l * tcl * b..(l + 1) * tcl * b].copy_from_slice(src);
        }
        let lead = if comp == 0 {
            g.ret.mrow_mut(0)
        } else {
            g.less.mrow_mut(0)
        };
        for j in 0..=tc {
            // jj = j < tc - k ? j : j - l - 1 (per l)
            gtmp.iter_mut().for_each(|z| *z = Complex::ZERO);
            for l in 0..=(k as usize) {
                let j_l = if j < tc - k {
                    j as usize
                } else {
                    (j - l as i64 - 1) as usize
                };
                let w = Complex::new(p[l], 0.0);
                let blk = &hist[l * tcl * b + j_l * b..l * tcl * b + (j_l + 1) * b];
                for q in 0..b {
                    gtmp[q] += w * blk[q];
                }
            }
            lead[j as usize * b..(j as usize + 1) * b].copy_from_slice(gtmp);
        }
    }
}

/// Extrapolation of the row `n + 1` with the explicit extrapolation
/// order `order`; order 0 copies along the time-translation diagonals.
/// The copy of order 0 is free of the square-block restriction of the higher
/// orders.
///
/// `g` is the Green's function.
pub fn extrapolate_timestep_of_order(n: i64, g: &mut ContourGreen, order: i64) {
    assert!(
        (0..=5).contains(&order),
        "order must be in 0..=5, got {order}"
    );
    if order == 0 {
        extrapolate_copy(n, g);
    } else {
        extrapolate_timestep(n, g, &Integrator::new(order));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    use crate::types::MATSUBARA;

    use crate::math::{rand_block, rand_c64_scaled};

    /// Evaluate the polynomial with the matrix coefficients `ms` at `t`.
    fn poly_eval(ms: &[Vec<Complex>], t: f64) -> Vec<Complex> {
        let nel = ms[0].len();
        let mut out = vec![Complex::ZERO; nel];
        for (r, m) in ms.iter().enumerate() {
            let w = Complex::new(t.powi(r as i32), 0.0);
            for (o, c) in out.iter_mut().zip(m) {
                *o += *c * w;
            }
        }
        out
    }

    /// An empty fermionic 2 x 2 contour object with `nt` time intervals and 3
    /// imaginary time intervals.
    fn empty_green(nt: usize) -> ContourGreen {
        let c = Contour::new(nt as i64, 3, 2, 2, 1.0, 1.0);
        ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
    }

    /// Deterministic fill of a `2`-component window with pseudo-random
    /// ret/less blocks, so that two copies stay bit-identical.
    fn seeded_moving_green(tc: i64, d: usize) -> MovingGreen {
        let mut g = MovingGreen::new(tc, d, Sign::Fermi);
        g.set_initialized(true);
        g.tstp = tc;
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..=tc {
            for j in 0..=tc {
                let ret = g.ret.mblock_mut(i, j);
                let less = g.less.mblock_mut(i, j);
                for q in 0..d * d {
                    let z = rand_c64_scaled(&mut rng, 2.0);
                    ret[q] = z;
                    less[q] = Complex::new(-z.im, z.re);
                }
            }
        }
        g
    }

    /// The extrapolation weights reproduce linear functions at the next point.
    #[test]
    fn weights_extrapolate_linear_functions() {
        // For k = 1 the weights reproduce f(n+1): p[0] pairs with f(n),
        // p[1] with f(n-1)
        let w1 = extrapolation_weights_order(1);
        let t = 5.0f64;
        let got = w1[0] * t + w1[1] * (t - 1.0);
        assert!((got - (t + 1.0)).abs() < 1e-12, "got {got}");
    }

    /// The extrapolation weights are the exact signed binomial coefficients.
    #[test]
    fn weights_are_the_exact_binomials() {
        // p[l] = (-1)^l C(k + 1, l + 1): exact integers summing to 1, so a
        // constant is extrapolated exactly
        for k in 0..=5i64 {
            let p = extrapolation_weights_order(k);
            assert_eq!(p.len(), (k + 1) as usize, "k = {k}");
            let n = k + 1;
            let mut c = 1i64;
            for (l, pl) in p.iter().enumerate() {
                // C(n, l + 1) from C(n, l)
                c = c * (n - l as i64) / (l as i64 + 1);
                let want = if l.is_multiple_of(2) {
                    c as f64
                } else {
                    -(c as f64)
                };
                assert_eq!(*pl, want, "k = {k}, l = {l}");
            }
            assert_eq!(p.iter().sum::<f64>(), 1.0, "k = {k}");
        }
    }

    /// The zeroth-order extrapolation copies the rows along the
    /// time-translation diagonals.
    #[test]
    fn zeroth_order_copy_extrapolation() {
        let mut g = empty_green(4);
        for j in 0..=2 {
            g.set_ret(2, j, 0, 0, Complex::new(10.0 + j as f64, 0.0));
            g.set_less(j, 2, 0, 0, Complex::new(20.0 + j as f64, 0.0));
        }
        for m in 0..=3 {
            g.set_lmix(2, m, 0, 0, Complex::new(30.0 + m as f64, 0.0));
        }
        extrapolate_copy(2, &mut g);
        // ret row 3 shifts by one: ret(3, j+1) = ret(2, j), and the
        // first column copies ret(2, 0)
        for j in 0..=2 {
            assert_eq!(
                g.get_ret(3, j + 1, 0, 0),
                Complex::new(10.0 + j as f64, 0.0)
            );
        }
        assert_eq!(g.get_ret(3, 0, 0, 0), Complex::new(10.0, 0.0));
        // less rows shift: less(j, 3) = less(j-1, 2), first row copied
        assert_eq!(g.get_less(0, 3, 0, 0), Complex::new(20.0, 0.0));
        assert_eq!(g.get_less(1, 3, 0, 0), Complex::new(20.0, 0.0));
        assert_eq!(g.get_less(2, 3, 0, 0), Complex::new(21.0, 0.0));
        assert_eq!(g.get_less(3, 3, 0, 0), Complex::new(22.0, 0.0));
        for m in 0..=3 {
            assert_eq!(g.get_lmix(3, m, 0, 0), Complex::new(30.0 + m as f64, 0.0));
        }
    }

    /// Data linear in time are extrapolated exactly.
    #[test]
    fn linear_data_extrapolates_exactly() {
        // ret(i, j) = i - j: linear in both arguments, k >= 1 is exact
        let mut g = empty_green(6);
        for i in 0..=4 {
            for j in 0..=i {
                g.set_ret(i, j, 0, 0, Complex::new((i - j) as f64, 0.0));
            }
            for jj in i..=4 {
                g.set_less(i, jj, 0, 0, Complex::new(100.0 + (jj - i) as f64, 0.0));
            }
            for m in 0..=3 {
                g.set_lmix(
                    i,
                    m,
                    0,
                    0,
                    Complex::new(1000.0 + 10.0 * i as f64 + m as f64, 0.0),
                );
            }
        }
        let integ = Integrator::new(2);
        extrapolate_timestep(4, &mut g, &integ);
        for j in 0..=5 {
            assert_eq!(
                g.get_ret(5, j, 0, 0),
                Complex::new((5 - j) as f64, 0.0),
                "ret(5,{j})"
            );
        }
        for i in 0..=5 {
            assert_eq!(
                g.get_less(i, 5, 0, 0),
                Complex::new(105.0 - i as f64, 0.0),
                "less({i},5)"
            );
        }
        for m in 0..=3 {
            assert_eq!(g.get_lmix(5, m, 0, 0), Complex::new(1050.0 + m as f64, 0.0));
        }
    }

    /// A polynomial in time is reproduced exactly by the extrapolation of a
    /// time function, for the orders 1 to 5.
    #[test]
    fn extrapolate_cf_polynomial_exactness() {
        let h = 0.1;
        for k in 0..=5i64 {
            for nel in [1usize, 4] {
                let dims = if nel == 1 { (1, 1) } else { (2, 2) };
                let mut rng = 0x5EEDu64 + k as u64;
                let ms: Vec<Vec<Complex>> = (0..=k).map(|_| rand_block(&mut rng, nel)).collect();
                let ntime = (k + 4) as usize; // number of time intervals
                let mut f = TimeFunction::new(ntime, dims.0, dims.1, Complex::ZERO);
                for i in 0..=ntime as i64 {
                    f.block_mut(i)
                        .copy_from_slice(&poly_eval(&ms, i as f64 * h));
                }
                f.block_mut(MATSUBARA)
                    .copy_from_slice(&vec![Complex::new(7.0, 0.0); nel]);
                let mut g = f.clone();
                let n = ntime as i64 - 1; // last filled row
                g.block_mut(n + 1).fill(Complex::ZERO);
                extrapolate_timestep_cf(n, &mut g, k);
                for (a, b) in g.block(n + 1).iter().zip(f.block(n + 1)) {
                    assert!((*a - *b).abs() < 1e-13, "k={k} nel={nel}");
                }
                assert_eq!(g.block(MATSUBARA), f.block(MATSUBARA));
            }
        }
    }

    /// A matrix polynomial in both times is reproduced exactly by the
    /// extrapolation of a contour object.
    #[test]
    fn extrapolate_green_polynomial_exactness() {
        let (ntime, ntau, h) = (12i64, 7i64, 0.1);
        let c = Contour::new(ntime - 1, ntau - 1, 2, 2, (ntime - 1) as f64 * h, 2.0);
        let (nt, ntau_r) = (ntime - 1, ntau - 1);
        for k in 0..=5i64 {
            let mut rng = 0xBEEFu64 + k as u64;
            let kk = k as usize;
            let mut q = vec![vec![[Complex::ZERO; 4]; kk + 1]; kk + 1];
            let mut w = vec![vec![[Complex::ZERO; 4]; kk + 1]; kk + 1];
            for a in 0..=kk {
                for b in 0..=kk {
                    if a + b <= kk {
                        q[a][b] = {
                            let mut v = [Complex::ZERO; 4];
                            for z in v.iter_mut() {
                                *z = rand_c64_scaled(&mut rng, 2.0);
                            }
                            v
                        };
                        w[a][b] = {
                            let mut v = [Complex::ZERO; 4];
                            for z in v.iter_mut() {
                                *z = rand_c64_scaled(&mut rng, 2.0);
                            }
                            v
                        };
                    }
                }
            }
            let qf = |t: f64, s: f64| -> [Complex; 4] {
                let mut out = [Complex::ZERO; 4];
                for (a, qa) in q.iter().enumerate().take(kk + 1) {
                    for (b, qab) in qa.iter().enumerate().take(kk + 1) {
                        if a + b <= kk {
                            let wgt = t.powi(a as i32) * s.powi(b as i32);
                            for (o, cz) in out.iter_mut().zip(qab) {
                                *o += *cz * wgt;
                            }
                        }
                    }
                }
                out
            };
            let wf = |t: f64, s: f64| -> [Complex; 4] {
                let mut out = [Complex::ZERO; 4];
                for (a, wa) in w.iter().enumerate().take(kk + 1) {
                    for (b, wab) in wa.iter().enumerate().take(kk + 1) {
                        if a + b <= kk {
                            let wgt = t.powi(a as i32) * s.powi(b as i32);
                            for (o, cz) in out.iter_mut().zip(wab) {
                                *o += *cz * wgt;
                            }
                        }
                    }
                }
                out
            };
            let neg_t = |b: &[Complex]| -> [Complex; 4] {
                // -(block)^dagger for 2x2: conjugate + transpose
                [-b[0].conj(), -b[2].conj(), -b[1].conj(), -b[3].conj()]
            };
            let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            for i in 0..=nt {
                for j in 0..=i {
                    let r = qf(i as f64 * h, j as f64 * h);
                    let rs = qf(j as f64 * h, i as f64 * h);
                    let mut v = [Complex::ZERO; 4];
                    for (x, (y, z)) in v.iter_mut().zip(r.iter().zip(neg_t(&rs))) {
                        *x = *y + z;
                    }
                    g.ret_raw_block_mut(i, j).copy_from_slice(&v);
                }
                for j in i..=nt {
                    let l = wf(i as f64 * h, j as f64 * h);
                    let ls = wf(j as f64 * h, i as f64 * h);
                    let mut v = [Complex::ZERO; 4];
                    for (x, (y, z)) in v.iter_mut().zip(l.iter().zip(neg_t(&ls))) {
                        *x = *y + z;
                    }
                    g.less_raw_block_mut(i, j).copy_from_slice(&v);
                }
                for m in 0..=ntau_r {
                    g.lmix_raw_block_mut(i, m)
                        .copy_from_slice(&qf(i as f64 * h, 0.1 * (m + 1) as f64));
                }
            }
            for m in 0..=ntau_r {
                g.mat_raw_block_mut(m)
                    .copy_from_slice(&rand_block(&mut rng, 4));
            }
            let gref = g.clone();
            let n = nt - 1; // last filled 0-based row
            g.set_zero_at(n + 1);
            extrapolate_timestep(n, &mut g, &Integrator::new(k.max(1)));
            // order 0 has no Integrator; the copy case is covered by the
            // k >= 1 orders here plus the Cf testset
            let zero = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            let scale = gref.distance_at(&zero, n + 1);
            assert!(
                g.distance_at(&gref, n + 1) <= 1e-12 * scale.max(1.0),
                "k={k}"
            );
            assert!(g.mat.equal(&gref.mat));
            for t in 0..=n {
                assert_eq!(g.distance_at(&gref, t), 0.0);
            }
        }
    }

    /// An extrapolation below the first full window of `k + 1` rows is
    /// rejected.
    #[test]
    #[should_panic(expected = "extrapolate_timestep: n 2 >= k 3")]
    fn rejects_extrapolate_n_below_k() {
        let c = Contour::new(7, 4, 1, 1, 0.7, 1.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        extrapolate_timestep(2, &mut g, &Integrator::new(3));
    }

    /// An extrapolation beyond the last time step of the grid is rejected.
    #[test]
    #[should_panic(expected = "extrapolate_timestep: n + 1 <= nt")]
    fn rejects_extrapolate_beyond_nt() {
        let c = Contour::new(7, 4, 1, 1, 0.7, 1.0);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        extrapolate_timestep(7, &mut g, &Integrator::new(1));
    }

    /// The extrapolation of a time function is rejected below the first full
    /// window.
    #[test]
    #[should_panic(expected = "extrapolate_timestep_cf: n >= k")]
    fn rejects_extrapolate_cf_n_below_k() {
        let mut f = TimeFunction::new(7, 1, 1, Complex::ZERO);
        extrapolate_timestep_cf(1, &mut f, 2);
    }

    /// The extrapolation of a time function is rejected beyond the grid.
    #[test]
    #[should_panic(expected = "extrapolate_timestep_cf: n <= nt-1")]
    fn rejects_extrapolate_cf_beyond_nt() {
        let mut f = TimeFunction::new(7, 1, 1, Complex::ZERO);
        extrapolate_timestep_cf(7, &mut f, 0);
    }

    /// An extrapolation order above 5 is rejected for time functions.
    #[test]
    #[should_panic(expected = "extrapolation order 0 <= k <= 5, got 6")]
    fn rejects_extrapolate_cf_order_above_5() {
        let mut f = TimeFunction::new(7, 1, 1, Complex::ZERO);
        extrapolate_timestep_cf(4, &mut f, 6);
    }

    /// One workspace serves two calls on different data without leaking
    /// state: the second result equals the one of a fresh workspace.
    #[test]
    fn moving_workspace_reuse() {
        let (k, tc, d) = (3i64, 9i64, 2usize);
        let mut sws = MovingStageWorkspace::new(k, tc, d);
        let mut first = seeded_moving_green(tc, d);
        extrapolate_timestep_moving(&mut first, k, &mut sws);
        // different data of the same shape
        let mut second = seeded_moving_green(tc, d);
        for i in 0..=tc {
            for j in 0..=tc {
                for z in second
                    .ret
                    .mblock_mut(i, j)
                    .iter_mut()
                    .chain(second.less.mblock_mut(i, j))
                {
                    *z = *z * Complex::new(0.0, 2.0) + Complex::new(1.0, -0.5);
                }
            }
        }
        let mut reused = second.clone();
        extrapolate_timestep_moving(&mut reused, k, &mut sws);
        let mut fresh = second;
        extrapolate_timestep_moving(&mut fresh, k, &mut MovingStageWorkspace::new(k, tc, d));
        assert_eq!(reused.ret.raw(), fresh.ret.raw());
        assert_eq!(reused.less.raw(), fresh.less.raw());
    }

    /// A moving stage workspace of another order is rejected.
    #[test]
    #[should_panic(expected = "built for (k, tc, d) = (2, 9, 2)")]
    fn rejects_moving_ws_order_mismatch() {
        let mut g = seeded_moving_green(9, 2);
        let mut sws = MovingStageWorkspace::new(2, 9, 2);
        extrapolate_timestep_moving(&mut g, 3, &mut sws);
    }

    /// A moving stage workspace of another block size is rejected.
    #[test]
    #[should_panic(expected = "built for (k, tc, d) = (3, 9, 1)")]
    fn rejects_moving_ws_dim_mismatch() {
        let mut g = seeded_moving_green(9, 2);
        let mut sws = MovingStageWorkspace::new(3, 9, 1);
        extrapolate_timestep_moving(&mut g, 3, &mut sws);
    }

    /// A moving stage workspace of another window width is rejected.
    #[test]
    #[should_panic(expected = "built for (k, tc, d) = (3, 8, 2)")]
    fn rejects_moving_ws_tc_mismatch() {
        let mut g = seeded_moving_green(9, 2);
        let mut sws = MovingStageWorkspace::new(3, 8, 2);
        extrapolate_timestep_moving(&mut g, 3, &mut sws);
    }

    /// The moving row copy is rejected for a workspace of another block size.
    #[test]
    #[should_panic(expected = "built for (tc, d) = (9, 1), the call uses (9, 2)")]
    fn rejects_moving_copy_dim_mismatch() {
        // order 0 ignores the workspace order but not tc/d
        let mut g = seeded_moving_green(9, 2);
        let mut sws = MovingStageWorkspace::new(1, 9, 1);
        extrapolate_timestep_moving(&mut g, 0, &mut sws);
    }

    /// Two-time polynomial data in the window is extrapolated exactly: the
    /// new leading row carries `Q(t + h, t + h - delta_j)` for every block
    /// `j`, where `t` is the time of row 1, and the history rows stay as
    /// they were. Order 0 copies row 1 verbatim.
    #[test]
    fn extrapolate_moving_polynomial_exactness() {
        let (tc, d, h) = (9i64, 2usize, 0.1f64);
        let b = d * d;
        let t_row1 = 0.7;
        let t_new = t_row1 + h;
        for order in 0..=4i64 {
            let mut rng = 0xBEEFu64 + order as u64;
            // polynomial of total degree <= max(order, 1) in both arguments
            let deg = order.max(1) as usize;
            let mut coef: Vec<Vec<Vec<Complex>>> = Vec::new();
            for a in 0..=deg {
                let mut ca: Vec<Vec<Complex>> = Vec::new();
                for bb in 0..=deg {
                    ca.push(if a + bb <= deg {
                        rand_block(&mut rng, b)
                    } else {
                        vec![Complex::ZERO; b]
                    });
                }
                coef.push(ca);
            }
            let q = |t: f64, s: f64| -> Vec<Complex> {
                let mut out = vec![Complex::ZERO; b];
                for (a, ca) in coef.iter().enumerate() {
                    for (bb, cab) in ca.iter().enumerate() {
                        let w = t.powi(a as i32) * s.powi(bb as i32);
                        for (o, cz) in out.iter_mut().zip(cab) {
                            *o += *cz * w;
                        }
                    }
                }
                out
            };
            // less carries a different polynomial, so a ret/less mix-up shows
            let ql = |t: f64, s: f64| q(t + 0.3, s - 0.2);
            // every row i (time t_i) stores Q(t_i, t_i - j h): block j is
            // the fixed relative time j h
            let mut g = seeded_moving_green(tc, d);
            for i in 1..=tc {
                let t_i = t_row1 - (i - 1) as f64 * h;
                let row: Vec<Complex> = (0..=tc).flat_map(|j| q(t_i, t_i - j as f64 * h)).collect();
                g.ret.mrow_mut(i).copy_from_slice(&row);
                let row: Vec<Complex> =
                    (0..=tc).flat_map(|j| ql(t_i, t_i - j as f64 * h)).collect();
                g.less.mrow_mut(i).copy_from_slice(&row);
            }
            let sentinel = vec![Complex::new(7.0, -7.0); (tc + 1) as usize * b];
            g.ret.mrow_mut(0).copy_from_slice(&sentinel);
            g.less.mrow_mut(0).copy_from_slice(&sentinel);
            let before = g.clone();

            let mut sws = MovingStageWorkspace::new(order.max(1), tc, d);
            extrapolate_timestep_moving(&mut g, order, &mut sws);

            for (lead, old, less) in [
                (g.ret.mrow(0), before.ret.mrow(1), false),
                (g.less.mrow(0), before.less.mrow(1), true),
            ] {
                for j in 0..=tc {
                    let got = &lead[j as usize * b..(j as usize + 1) * b];
                    if order == 0 {
                        assert_eq!(got, &old[j as usize * b..(j as usize + 1) * b]);
                    } else {
                        let want = if less {
                            ql(t_new, t_new - j as f64 * h)
                        } else {
                            q(t_new, t_new - j as f64 * h)
                        };
                        for (x, y) in got.iter().zip(&want) {
                            assert!((*x - *y).abs() < 1e-10, "order {order} j {j}");
                        }
                    }
                }
            }
            for i in 1..=tc {
                assert_eq!(g.ret.mrow(i), before.ret.mrow(i));
                assert_eq!(g.less.mrow(i), before.less.mrow(i));
            }
        }
    }
}
