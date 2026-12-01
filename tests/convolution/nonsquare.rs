// Project : KadanoffBaym
// File    : tests/convolution/nonsquare.rs
// Purpose : regression tests of the non-square convolution: the inputs
//           of the square convolution padded with zero rows / columns
//           reproduce it in the top-left block, and every public entry
//           point agrees with the top-left block of the embedded square
//           problem
//

use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::{
    ConvWorkspace, FOp, conv_lmix_mat, convolution, convolution_timestep, incr_convolution,
    incr_convolution_mat, incr_convolution_step, incr_less_adv_buf, incr_lmix_rmix_buf,
};

use kadanoffbaym::linalg::{DenseMat, eigh};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::math::rand_c64_scaled;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, MATSUBARA, Sign, TimeFunction};

use super::tutil::nan_max;

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

/// Grid of the embedding identity.
const NS_NT: i64 = 6;

const NS_NTAU: i64 = 4;

const NS_BETA: f64 = 2.0;

const NS_H: f64 = 0.1;

// ------------------------------------------------------------------
// constants of the closed-form inputs
// ------------------------------------------------------------------

/// Inverse temperature and time step of the free Green's functions.
const CONV_BETA: f64 = 4.0;

const CONV_H: f64 = 0.05;

/// Chemical potential subtracted from the Hamiltonian.
const CONV_MU: f64 = 0.1;

const CONV_NT: i64 = 30;

const CONV_NTAU: i64 = 60;

// ------------------------------------------------------------------
// helpers: closed-form inputs of the square problem
// ------------------------------------------------------------------

/// Free fermionic Green's function `g` for `H(t) = H_0 + a(t) I` on the
/// grid `(CONV_NT, CONV_NTAU, CONV_BETA, CONV_H)` (closed form, nothing
/// read from a file).
fn conv_green(which: usize, size: usize) -> (Contour, ContourGreen) {
    let c = Contour::new(
        CONV_NT,
        CONV_NTAU,
        size as i64,
        size as i64,
        CONV_NT as f64 * CONV_H,
        CONV_BETA,
    );
    let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
    let ham = conv_hamiltonian(which);
    // epsilon = H0[0:size,0:size] - mu I
    let mut eps = DenseMat::zeros(size);
    for i in 0..size {
        for j in 0..size {
            eps.set(i, j, ham.get(i, j));
        }
        eps.set(i, i, eps.get(i, i) - Complex::new(CONV_MU, 0.0));
    }
    let (vals, v) = eigh(&eps);
    // Matsubara component
    for q in 0..=CONV_NTAU {
        let tau = q as f64 * CONV_BETA / CONV_NTAU as f64;
        let gv: Vec<Complex> = vals
            .iter()
            .map(|&l| {
                -Complex::new((-l * tau).exp(), 0.0)
                    / Complex::new(1.0 + (-CONV_BETA * l).exp(), 0.0)
            })
            .collect();
        let m = diagonal_transform(&v, &vals, &gv);
        for i in 0..size {
            for j in 0..size {
                g.set_mat(q, i, j, m.get(i, j));
            }
        }
    }
    // Evolution and density
    let mut us = Vec::new();
    for i in 0..=CONV_NT {
        let t = i as f64 * CONV_H;
        let gv: Vec<Complex> = vals
            .iter()
            .map(|&l| Complex::from_polar(1.0, -l * t))
            .collect();
        let mut u = diagonal_transform(&v, &vals, &gv);
        let ph = Complex::from_polar(1.0, -phase_factor(which, t));
        for q in 0..(size * size) {
            u.raw_mut()[q] = u.raw()[q] * ph;
        }
        us.push(u);
    }
    let rhov: Vec<Complex> = vals
        .iter()
        .map(|&l| Complex::new(1.0 / (1.0 + (CONV_BETA * l).exp()), 0.0))
        .collect();
    let rho = diagonal_transform(&v, &vals, &rhov);
    for i in 0..=CONV_NT {
        for j in 0..=i {
            let m = us[i as usize].mat_mul(&us[j as usize].adjoint());
            for a in 0..size {
                for b in 0..size {
                    g.set_ret(i, j, a, b, Complex::new(0.0, -1.0) * m.get(a, b));
                }
            }
        }
        for j in i..=CONV_NT {
            let m = us[i as usize]
                .mat_mul(&rho)
                .mat_mul(&us[j as usize].adjoint());
            for a in 0..size {
                for b in 0..size {
                    g.set_less(i, j, a, b, Complex::new(0.0, 1.0) * m.get(a, b));
                }
            }
        }
        for q in 0..=CONV_NTAU {
            let tau = q as f64 * CONV_BETA / CONV_NTAU as f64;
            let gv: Vec<Complex> = vals
                .iter()
                .map(|&l| {
                    Complex::new((l * tau).exp(), 0.0)
                        / Complex::new(1.0 + (CONV_BETA * l).exp(), 0.0)
                })
                .collect();
            let m = diagonal_transform(&v, &vals, &gv);
            let mm = us[i as usize].mat_mul(&m);
            for a in 0..size {
                for b in 0..size {
                    g.set_lmix(i, q, a, b, Complex::new(0.0, 1.0) * mm.get(a, b));
                }
            }
        }
    }
    (c, g)
}

fn conv_hamiltonian(which: usize) -> DenseMat {
    let mut m = DenseMat::zeros(2);
    if which == 0 {
        m.set(0, 0, Complex::new(-0.5, 0.0));
        m.set(0, 1, Complex::new(0.2, 0.1));
        m.set(1, 0, Complex::new(0.2, -0.1));
        m.set(1, 1, Complex::new(0.4, 0.0));
    } else {
        m.set(0, 0, Complex::new(0.3, 0.0));
        m.set(0, 1, Complex::new(0.25, -0.05));
        m.set(1, 0, Complex::new(0.25, 0.05));
        m.set(1, 1, Complex::new(-0.2, 0.0));
    }
    m
}

fn conv_middle(t: f64) -> DenseMat {
    let mut m = DenseMat::zeros(2);
    m.set(0, 0, Complex::new(1.0 + 0.2 * t, 0.0));
    m.set(0, 1, Complex::new(0.1, 0.3 * t));
    m.set(1, 0, Complex::new(-0.2, 0.05));
    m.set(1, 1, Complex::new(0.8, 0.0));
    m
}

fn conv_middle_function(size: usize) -> TimeFunction {
    let mut f = TimeFunction::new(CONV_NT as usize, size, size, Complex::ZERO);
    let m0 = conv_middle(0.0);
    for a in 0..size {
        for b in 0..size {
            f.set(MATSUBARA, a, b, m0.get(a, b));
        }
    }
    for i in 0..=CONV_NT {
        let m = conv_middle(i as f64 * CONV_H);
        for a in 0..size {
            for b in 0..size {
                f.set(i, a, b, m.get(a, b));
            }
        }
    }
    f
}

/// `V diag(g) V^dagger`
fn diagonal_transform(v: &DenseMat, vals: &[f64], g: &[Complex]) -> DenseMat {
    let n = vals.len();
    let mut d = DenseMat::zeros(n);
    for (i, gi) in g.iter().enumerate() {
        d.set(i, i, *gi);
    }
    v.mat_mul(&d).mat_mul(&v.adjoint())
}

fn phase_factor(which: usize, t: f64) -> f64 {
    if which == 0 {
        0.3 * (1.0 - t.cos())
    } else {
        0.1 * (1.0 - (2.0 * t).cos())
    }
}

// ------------------------------------------------------------------
// helpers: the square inputs padded into non-square objects
// ------------------------------------------------------------------

/// The `d x d` object `g` placed in the top-left block of a zero
/// `(rows x cols)` one on the same contour.
fn embed(g: &ContourGreen, rows: usize, cols: usize) -> ContourGreen {
    let d = g.size1;
    assert_eq!(g.size2, d);
    let contour = Contour::new(
        CONV_NT,
        CONV_NTAU,
        rows as i64,
        cols as i64,
        CONV_NT as f64 * CONV_H,
        CONV_BETA,
    );
    let mut o = ContourGreen::new(&contour, g.sign, Complex::ZERO);
    let place = |src: &[Complex], dst: &mut [Complex]| {
        for a in 0..d {
            for b in 0..d {
                dst[a * cols + b] = src[a * d + b];
            }
        }
    };
    for m in 0..=(CONV_NTAU as usize) {
        place(g.mat.block(m), o.mat.block_mut(m));
    }
    for p in 0..=CONV_NT {
        for q in 0..=p {
            place(
                g.ret.block(g.ret.idx(p, q)),
                o.ret.block_mut(o.ret.idx(p, q)),
            );
            place(
                g.less.block(g.less.idx(q, p)),
                o.less.block_mut(o.less.idx(q, p)),
            );
        }
        for tau in 0..=CONV_NTAU {
            place(
                g.lmix.block(g.lmix.idx(p, tau)),
                o.lmix.block_mut(o.lmix.idx(p, tau)),
            );
        }
    }
    o
}

/// The `d x d` middle function placed in the top-left block of a
/// `(rows x cols)` one. The other entries get `filler` and must not
/// influence the result.
fn embed_middle(f: &TimeFunction, rows: usize, cols: usize, filler: Complex) -> TimeFunction {
    let d = f.size1;
    let mut o = TimeFunction::new(CONV_NT as usize, rows, cols, filler);
    for t in MATSUBARA..=CONV_NT {
        let (src, dst) = (f.block(t), o.block_mut(t));
        for a in 0..d {
            for b in 0..d {
                dst[a * cols + b] = src[a * d + b];
            }
        }
    }
    o
}

/// the largest elementwise deviation of the top-left `d x d` block of a
/// padded block of width `cols` from the `d x d` block `want`, relative
/// to the larger scale of the two
fn top_left(got: &[Complex], cols: usize, want: &[Complex], d: usize) -> f64 {
    let scale = got
        .iter()
        .chain(want)
        .fold(0.0f64, |m, z| m.max(z.re.abs()).max(z.im.abs()))
        .max(1.0);
    let mut worst = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            worst = nan_max(worst, (got[i * cols + j] - want[i * d + j]).abs() / scale);
        }
    }
    worst
}

/// relative deviations (mat, ret, tv, les) of the top-left block of the
/// padded object from the square object. The Matsubara component is
/// skipped unless `with_mat` (the time-step driver leaves it alone).
fn padded_deviation(padded: &ContourGreen, square: &ContourGreen, with_mat: bool) -> [f64; 4] {
    let (d, cols) = (square.size1, padded.size2);
    let mut errs = [0.0f64; 4];
    if with_mat {
        for tau in 0..=square.ntau as i64 {
            errs[0] = nan_max(
                errs[0],
                top_left(
                    padded.mat.block(tau as usize),
                    cols,
                    square.mat.block(tau as usize),
                    d,
                ),
            );
        }
    }
    for i in 0..=square.nt as i64 {
        for tau in 0..=square.ntau as i64 {
            errs[2] = nan_max(
                errs[2],
                top_left(
                    padded.lmix.block(padded.lmix.idx(i, tau)),
                    cols,
                    square.lmix.block(square.lmix.idx(i, tau)),
                    d,
                ),
            );
        }
        for j in 0..=i {
            errs[1] = nan_max(
                errs[1],
                top_left(
                    padded.ret.block(padded.ret.idx(i, j)),
                    cols,
                    square.ret.block(square.ret.idx(i, j)),
                    d,
                ),
            );
            errs[3] = nan_max(
                errs[3],
                top_left(
                    padded.less.block(padded.less.idx(j, i)),
                    cols,
                    square.less.block(square.less.idx(j, i)),
                    d,
                ),
            );
        }
    }
    errs
}

/// relative deviations (mat, ret, tv, les) of the rows of the time-step
/// object `s` of width `cols` from the rows of the square object: the
/// Matsubara rows at `MATSUBARA`, else the rows of time step `t`
fn step_deviation(s: &GreenTimeStep, t: i64, square: &ContourGreen) -> [f64; 4] {
    let (d, cols) = (square.size1, s.size2);
    let mut errs = [0.0f64; 4];
    if t == MATSUBARA {
        for tau in 0..=square.ntau as i64 {
            errs[0] = nan_max(
                errs[0],
                top_left(
                    s.mat.block(tau as usize),
                    cols,
                    square.mat.block(tau as usize),
                    d,
                ),
            );
        }
        return errs;
    }
    for tau in 0..=square.ntau as i64 {
        errs[2] = nan_max(
            errs[2],
            top_left(
                s.lmix.block(s.lmix.idx(0, tau)),
                cols,
                square.lmix.block(square.lmix.idx(t, tau)),
                d,
            ),
        );
    }
    for j in 0..=t {
        errs[1] = nan_max(
            errs[1],
            top_left(
                s.ret.block(s.ret.idx(t, j)),
                cols,
                square.ret.block(square.ret.idx(t, j)),
                d,
            ),
        );
        errs[3] = nan_max(
            errs[3],
            top_left(
                s.less.block(s.less.idx(j, t)),
                cols,
                square.less.block(square.less.idx(j, t)),
                d,
            ),
        );
    }
    errs
}

// ------------------------------------------------------------------
// helpers: the embedded-square identity
// ------------------------------------------------------------------

fn contour(rows: usize, cols: usize) -> Contour {
    Contour::new(
        NS_NT,
        NS_NTAU,
        rows as i64,
        cols as i64,
        NS_NT as f64 * NS_H,
        NS_BETA,
    )
}

/// Pseudo-random source of an object with `(rows x cols)` blocks: every
/// block of every component and of both time triangles, so that the
/// adjoint partner objects are built from independent data.
struct Source {
    rows: usize,
    cols: usize,
    mat: Vec<Vec<Complex>>,
    ret: Vec<Vec<Complex>>,
    less: Vec<Vec<Complex>>,
    lmix: Vec<Vec<Complex>>,
}

fn source(rows: usize, cols: usize, state: &mut u64) -> Source {
    let (n, ntau) = ((NS_NT + 1) as usize, (NS_NTAU + 1) as usize);
    let blocks = |count: usize, state: &mut u64| -> Vec<Vec<Complex>> {
        (0..count)
            .map(|_| {
                (0..rows * cols)
                    .map(|_| rand_c64_scaled(state, 1.0))
                    .collect()
            })
            .collect()
    };
    Source {
        rows,
        cols,
        mat: blocks(ntau, state),
        ret: blocks(n * n, state),
        less: blocks(n * n, state),
        lmix: blocks(n * ntau, state),
    }
}

/// Pseudo-random middle function with `(rows x cols)` blocks: one block
/// for the Matsubara slot and one for every time step.
struct Middle {
    rows: usize,
    cols: usize,
    blocks: Vec<Vec<Complex>>,
}

fn middle(rows: usize, cols: usize, state: &mut u64) -> Middle {
    Middle {
        rows,
        cols,
        blocks: (0..(NS_NT + 2) as usize)
            .map(|_| {
                (0..rows * cols)
                    .map(|_| rand_c64_scaled(state, 1.0))
                    .collect()
            })
            .collect(),
    }
}

/// the block `(p, q)` of `n` blocks per row
fn at(blocks: &[Vec<Complex>], n: usize, p: usize, q: usize) -> &[Complex] {
    &blocks[p * n + q]
}

/// The `(rows x cols)` source block placed in the top-left corner of a
/// zero `(s1 x s2)` one.
fn place(block: &[Complex], rows: usize, cols: usize, s1: usize, s2: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; s1 * s2];
    for i in 0..rows.min(s1) {
        for j in 0..cols.min(s2) {
            out[i * s2 + j] = block[i * cols + j];
        }
    }
    out
}

/// the adjoint of an `(s1 x s2)` block
fn adjoint(block: &[Complex], s1: usize, s2: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; s1 * s2];
    for i in 0..s1 {
        for j in 0..s2 {
            out[j * s1 + i] = block[i * s2 + j].conj();
        }
    }
    out
}

/// The object of shape `(s1 x s2)` carrying the source (in its top-left
/// block) and its adjoint partner object of shape `(s2 x s1)`: the
/// partner holds the adjoints of the other time triangles of the source.
fn pair(src: &Source, s1: usize, s2: usize) -> (ContourGreen, ContourGreen) {
    let (rows, cols) = (src.rows, src.cols);
    let n = (NS_NT + 1) as usize;
    let mut g = ContourGreen::new(&contour(s1, s2), Sign::Fermi, Complex::ZERO);
    let mut gc = ContourGreen::new(&contour(s2, s1), Sign::Fermi, Complex::ZERO);
    for tau in 0..=NS_NTAU {
        let blk = at(&src.mat, 1, 0, tau as usize);
        g.mat
            .block_mut(tau as usize)
            .copy_from_slice(&place(blk, rows, cols, s1, s2));
    }
    for p in 0..=NS_NT {
        for tau in 0..=NS_NTAU {
            let blk = at(&src.lmix, (NS_NTAU + 1) as usize, p as usize, tau as usize);
            let placed = place(blk, rows, cols, s1, s2);
            g.lmix
                .block_mut(g.lmix.idx(p, tau))
                .copy_from_slice(&placed);
            gc.lmix
                .block_mut(gc.lmix.idx(p, tau))
                .copy_from_slice(&adjoint(&placed, s1, s2));
        }
        for q in 0..=NS_NT {
            if p >= q {
                let blk = at(&src.ret, n, p as usize, q as usize);
                g.ret
                    .block_mut(g.ret.idx(p, q))
                    .copy_from_slice(&place(blk, rows, cols, s1, s2));
            }
            if p <= q {
                let blk = at(&src.less, n, p as usize, q as usize);
                g.less
                    .block_mut(g.less.idx(p, q))
                    .copy_from_slice(&place(blk, rows, cols, s1, s2));
            }
            if q <= p {
                // the partner blocks: adjoints of the other triangles
                let blk = at(&src.ret, n, q as usize, p as usize);
                gc.ret.block_mut(gc.ret.idx(p, q)).copy_from_slice(&adjoint(
                    &place(blk, rows, cols, s1, s2),
                    s1,
                    s2,
                ));
                let blk = at(&src.less, n, p as usize, q as usize);
                gc.less
                    .block_mut(gc.less.idx(q, p))
                    .copy_from_slice(&adjoint(&place(blk, rows, cols, s1, s2), s1, s2));
            }
        }
    }
    (g, gc)
}

/// the middle function source placed in a `(s1 x s2)` container
fn place_middle(src: &Middle, s1: usize, s2: usize) -> TimeFunction {
    let mut f = TimeFunction::new(NS_NT as usize, s1, s2, Complex::ZERO);
    for t in MATSUBARA..=NS_NT {
        f.block_mut(t).copy_from_slice(&place(
            &src.blocks[(t + 1) as usize],
            src.rows,
            src.cols,
            s1,
            s2,
        ));
    }
    f
}

type Block = (&'static str, i64, i64, Vec<Complex>);

type Blocks = Vec<Block>;

/// one entry point of the convolution, as a list of output blocks
type Entry = (&'static str, Box<dyn Fn(&Case) -> Blocks>);

/// every stored block of a full object, in a fixed order
fn blocks(g: &ContourGreen) -> Blocks {
    let mut out = Vec::new();
    for tau in 0..=g.ntau as i64 {
        out.push(("mat", tau, 0, g.mat.block(tau as usize).to_vec()));
    }
    for t in 0..=g.nt as i64 {
        for tau in 0..=g.ntau as i64 {
            out.push(("lmix", t, tau, g.lmix.block(g.lmix.idx(t, tau)).to_vec()));
        }
        for j in 0..=t {
            out.push(("ret", t, j, g.ret.block(g.ret.idx(t, j)).to_vec()));
            out.push(("less", j, t, g.less.block(g.less.idx(j, t)).to_vec()));
        }
    }
    out
}

/// the blocks of one time-step row (the Matsubara blocks at `MATSUBARA`)
fn step_blocks(s: &GreenTimeStep, t: i64) -> Blocks {
    if t == MATSUBARA {
        return (0..=s.ntau as i64)
            .map(|tau| ("mat", tau, 0, s.mat.block(tau as usize).to_vec()))
            .collect();
    }
    let mut out = Vec::new();
    for tau in 0..=s.ntau as i64 {
        out.push(("lmix", t, tau, s.lmix.block(s.lmix.idx(0, tau)).to_vec()));
    }
    for j in 0..=t {
        out.push(("ret", t, j, s.ret.block(s.ret.idx(t, j)).to_vec()));
        out.push(("less", j, t, s.less.block(s.less.idx(j, t)).to_vec()));
    }
    out
}

/// the largest elementwise deviation of the non-square blocks from the
/// top-left `(r x c)` part of the `(n x n)` square ones, relative to the
/// scale of the block
fn deviation(square: &[Block], non_square: &[Block], n: usize, r: usize, c: usize) -> f64 {
    assert_eq!(square.len(), non_square.len(), "the block counts differ");
    let mut worst = 0.0f64;
    for ((na, ta, ja, xb), (nb, tb, jb, yb)) in square.iter().zip(non_square) {
        assert_eq!((na, ta, ja), (nb, tb, jb), "the block order differs");
        assert_eq!(xb.len() % (n * n), 0);
        assert_eq!(yb.len() % (r * c), 0);
        assert_eq!(
            xb.len() / (n * n),
            yb.len() / (r * c),
            "the block counts differ"
        );
        for (x, y) in xb.chunks(n * n).zip(yb.chunks(r * c)) {
            let scale = x
                .iter()
                .chain(y)
                .fold(0.0f64, |m, z| m.max(z.re.abs()).max(z.im.abs()))
                .max(1.0);
            for i in 0..r {
                for j in 0..c {
                    worst = nan_max(worst, (y[i * c + j] - x[i * n + j]).abs() / scale);
                }
            }
        }
    }
    worst
}

/// the operands of one problem: `C = A * f * B`
struct Case {
    contour: Contour,
    a: ContourGreen,
    acc: ContourGreen,
    f: Option<TimeFunction>,
    b: ContourGreen,
    bcc: ContourGreen,
    integ: Integrator,
}

/// every public entry point of the non-square convolution, as a list of
/// output blocks
fn entries() -> Vec<Entry> {
    vec![
        (
            "convolution",
            Box::new(|cs: &Case| {
                let mut c = ContourGreen::new(&cs.contour, Sign::Fermi, Complex::ZERO);
                convolution(
                    &mut c,
                    &cs.a,
                    &cs.acc,
                    cs.f.as_ref(),
                    &cs.b,
                    &cs.bcc,
                    &cs.integ,
                    NS_BETA,
                    NS_H,
                );
                blocks(&c)
            }),
        ),
        (
            "convolution_timestep",
            Box::new(|cs: &Case| {
                let mut c = ContourGreen::new(&cs.contour, Sign::Fermi, Complex::ZERO);
                for t in 0..=NS_NT {
                    convolution_timestep(
                        t,
                        &mut c,
                        &cs.a,
                        &cs.acc,
                        cs.f.as_ref(),
                        &cs.b,
                        &cs.bcc,
                        &cs.integ,
                        NS_BETA,
                        NS_H,
                        None,
                    );
                }
                blocks(&c)
            }),
        ),
        (
            "incr_convolution",
            Box::new(|cs: &Case| {
                let mut c = ContourGreen::new(&cs.contour, Sign::Fermi, Complex::ZERO);
                for t in MATSUBARA..=NS_NT {
                    incr_convolution(
                        t,
                        &mut c,
                        &cs.a,
                        &cs.acc,
                        cs.f.as_ref(),
                        &cs.b,
                        &cs.bcc,
                        &cs.integ,
                        NS_BETA,
                        NS_H,
                        Complex::ONE,
                    );
                }
                blocks(&c)
            }),
        ),
        (
            "incr_convolution_step",
            Box::new(|cs: &Case| {
                let mut out = Vec::new();
                for t in MATSUBARA..=NS_NT {
                    let mut s =
                        GreenTimeStep::new(&cs.contour, t.max(0), Sign::Fermi, Complex::ZERO);
                    incr_convolution_step(
                        t,
                        &mut s,
                        &cs.a,
                        &cs.acc,
                        cs.f.as_ref(),
                        &cs.b,
                        &cs.bcc,
                        &cs.integ,
                        NS_BETA,
                        NS_H,
                        Complex::ONE,
                    );
                    out.extend(step_blocks(&s, t));
                }
                out
            }),
        ),
        (
            "incr_convolution_mat",
            Box::new(|cs: &Case| {
                let mut c = ContourGreen::new(&cs.contour, Sign::Fermi, Complex::ZERO);
                incr_convolution_mat(
                    &mut c,
                    &cs.a,
                    cs.f.as_ref(),
                    &cs.b,
                    &cs.integ,
                    NS_BETA,
                    Complex::ONE,
                );
                blocks(&c)
            }),
        ),
        (
            "conv_lmix_mat",
            Box::new(|cs: &Case| {
                // the kernel without a middle function
                if cs.f.is_some() {
                    return Vec::new();
                }
                let mut c = ContourGreen::new(&cs.contour, Sign::Fermi, Complex::ZERO);
                for t in 0..=NS_NT {
                    conv_lmix_mat(
                        t,
                        &mut c.lmix,
                        &cs.a.lmix,
                        &cs.b.mat,
                        &cs.integ,
                        NS_BETA,
                        Sign::Fermi,
                    );
                }
                blocks(&c)
            }),
        ),
        (
            "incr_lmix_rmix_buf",
            Box::new(|cs: &Case| {
                let mut out = Vec::new();
                let f0 = cs.f.as_ref().map(|f| f.block(MATSUBARA));
                for t in 0..=NS_NT {
                    let mut buf =
                        vec![vec![Complex::ZERO; cs.a.size1 * cs.bcc.size1]; (t + 1) as usize];
                    incr_lmix_rmix_buf(
                        &mut buf,
                        t,
                        &cs.a,
                        f0,
                        &cs.bcc,
                        &cs.integ,
                        Sign::Fermi,
                        NS_BETA,
                        Complex::ONE,
                    );
                    for (m, blk) in buf.iter().enumerate() {
                        out.push(("lmix", t, m as i64, blk.clone()));
                    }
                }
                out
            }),
        ),
        (
            "incr_less_adv_buf",
            Box::new(|cs: &Case| {
                let mut out = Vec::new();
                let fop = match cs.f.as_ref() {
                    Some(f) => FOp::Cf(f),
                    None => FOp::None,
                };
                for diagcc in [true, false] {
                    let mut ws = ConvWorkspace::new(cs.a.size1, cs.a.size2, cs.b.size1, cs.b.size2);
                    for t in 0..=NS_NT {
                        let mut buf =
                            vec![vec![Complex::ZERO; cs.a.size1 * cs.bcc.size1]; (t + 1) as usize];
                        incr_less_adv_buf(
                            &mut buf,
                            t,
                            &cs.a,
                            &cs.acc,
                            &fop,
                            &cs.b,
                            &cs.bcc,
                            &cs.integ,
                            NS_BETA,
                            NS_H,
                            Complex::ONE,
                            &mut ws,
                            diagcc,
                        );
                        for (m, blk) in buf.iter().enumerate() {
                            out.push(("less", m as i64, t, blk.clone()));
                        }
                    }
                }
                out
            }),
        ),
    ]
}

/// the embedded-square identity of every entry point for one problem
/// `A (r x m) * f (m x nf) * B (nf x c)`
fn check(
    sa: &Source,
    sb: &Source,
    sf: Option<&Middle>,
    shape: (usize, usize, usize, usize),
    checked: &mut usize,
) {
    let (r, m, nf, c) = shape;
    let n = r.max(m).max(nf).max(c);
    let build = |embed: bool, k: i64| -> Case {
        // the embedded objects are `n x n`, the others have their own shapes
        let (ar, am, bfr, bfc) = if embed { (n, n, n, n) } else { (r, m, nf, c) };
        let (a, acc) = pair(sa, ar, am);
        let (b, bcc) = pair(sb, bfr, bfc);
        let f = sf.map(|src| {
            let (s1, s2) = if embed { (n, n) } else { (m, nf) };
            place_middle(src, s1, s2)
        });
        Case {
            contour: contour(a.size1, b.size2),
            a,
            acc,
            f,
            b,
            bcc,
            integ: Integrator::new(k),
        }
    };
    for k in [2i64, 4] {
        let (sq, ns) = (build(true, k), build(false, k));
        for (name, op) in entries() {
            let dev = deviation(&op(&sq), &op(&ns), n, r, c);
            assert!(
                dev < 1e-12,
                "A {r}x{m}, f {m}x{nf}, B {nf}x{c}, k {k}, {name}: deviation {dev:.2e}"
            );
            *checked += 1;
        }
    }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// The inputs of the square convolution padded with zero rows / columns
/// into non-square objects: the padded problem has exactly the square
/// convolution in its top-left block, at every order and for the full,
/// the time-step and the incremental drivers, and the filler of the
/// middle function does not leak into it.
#[test]
fn convolution_nonsquare_padded_matches_square() {
    let (square_contour, a) = conv_green(0, 2);
    let (_, b) = conv_green(1, 2);
    let middle = conv_middle_function(2);
    // (rows of A, columns of A = rows of f, columns of f = rows of B,
    // columns of B)
    let shapes = [
        (2usize, 3usize, 3usize, 2usize),
        (3, 2, 2, 3),
        (4, 3, 3, 5),
        (2, 3, 5, 2),
        (5, 2, 4, 3),
        (2, 2, 3, 2),
    ];
    let filler = Complex::new(7.0, -3.0);
    for &(ra, inner, fc, cb) in &shapes {
        // the partner of a padded object is the padded partner
        let (pa, pb) = (embed(&a, ra, inner), embed(&b, fc, cb));
        let (pacc, pbcc) = (embed(&a, inner, ra), embed(&b, cb, fc));
        let contour = Contour::new(
            CONV_NT,
            CONV_NTAU,
            ra as i64,
            cb as i64,
            CONV_NT as f64 * CONV_H,
            CONV_BETA,
        );
        for typ in [1i64, 2] {
            // without `f` the inner sizes must agree
            if typ == 1 && inner != fc {
                continue;
            }
            for k in 1..=5i64 {
                let tag = format!(
                    "Type-{typ}, k {k}, padded to A {ra}x{inner}, f {inner}x{fc}, B {fc}x{cb}"
                );
                let integ = Integrator::new(k);
                let f = (typ == 2).then(|| conv_middle_function(2));
                let fe = (typ == 2).then(|| embed_middle(&middle, inner, fc, filler));
                // the square problem
                let mut square = ContourGreen::new(&square_contour, Sign::Fermi, Complex::ZERO);
                convolution(
                    &mut square,
                    &a,
                    &a,
                    f.as_ref(),
                    &b,
                    &b,
                    &integ,
                    CONV_BETA,
                    CONV_H,
                );
                // the full driver, at every order
                let mut c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
                convolution(
                    &mut c,
                    &pa,
                    &pacc,
                    fe.as_ref(),
                    &pb,
                    &pbcc,
                    &integ,
                    CONV_BETA,
                    CONV_H,
                );
                let full = padded_deviation(&c, &square, true);
                // the time-step driver and the incremental step kernels (they
                // share the step kernels), at two orders
                let (mut step, mut incr) = ([0.0f64; 4], [0.0f64; 4]);
                if k == 2 || k == 5 {
                    let mut c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
                    for t in 0..=CONV_NT {
                        convolution_timestep(
                            t,
                            &mut c,
                            &pa,
                            &pacc,
                            fe.as_ref(),
                            &pb,
                            &pbcc,
                            &integ,
                            CONV_BETA,
                            CONV_H,
                            None,
                        );
                    }
                    // the Matsubara component is left alone
                    step = padded_deviation(&c, &square, false);
                    for t in MATSUBARA..=CONV_NT {
                        let mut s =
                            GreenTimeStep::new(&contour, t.max(0), Sign::Fermi, Complex::ZERO);
                        incr_convolution_step(
                            t,
                            &mut s,
                            &pa,
                            &pacc,
                            fe.as_ref(),
                            &pb,
                            &pbcc,
                            &integ,
                            CONV_BETA,
                            CONV_H,
                            Complex::ONE,
                        );
                        let e = step_deviation(&s, t, &square);
                        for q in 0..4 {
                            incr[q] = nan_max(incr[q], e[q]);
                        }
                    }
                }
                for (driver, errs) in [("full", full), ("time step", step), ("incremental", incr)] {
                    for (slot, e) in errs.iter().enumerate() {
                        assert!(
                            *e < 1e-12,
                            "{tag}, {driver} driver: component {slot} relative error {e:.3e}"
                        );
                    }
                }
            }
        }
    }
}

/// Every public entry point of the non-square convolution agrees with
/// the top-left block of the convolution of the embedded squares, for
/// every shape with block sizes in `1..=3`.
#[test]
fn convolution_nonsquare_matches_embedded_squares() {
    let mut state = 0x5eed_1234_abcd_0001u64;
    let sizes = [1usize, 2, 3];
    let mut checked = 0usize;
    // a square middle function: `A (r x m) * f (m x m) * B (m x c)`,
    // with and without `f`
    for &r in &sizes {
        for &m in &sizes {
            for &c in &sizes {
                if r == m && m == c {
                    continue;
                }
                for with_f in [false, true] {
                    let (sa, sb) = (source(r, m, &mut state), source(m, c, &mut state));
                    let sf = with_f.then(|| middle(m, m, &mut state));
                    check(&sa, &sb, sf.as_ref(), (r, m, m, c), &mut checked);
                }
            }
        }
    }
    // a non-square middle function: `A (r x m) * f (m x nf) * B (nf x c)`
    for &r in &sizes {
        for &m in &sizes {
            for &nf in &sizes {
                for &c in &sizes {
                    if nf == m {
                        continue;
                    }
                    let (sa, sb, sf) = (
                        source(r, m, &mut state),
                        source(nf, c, &mut state),
                        middle(m, nf, &mut state),
                    );
                    check(&sa, &sb, Some(&sf), (r, m, nf, c), &mut checked);
                }
            }
        }
    }
    assert!(checked > 0);
}
