// Project : KadanoffBaym
// File    : tests/convolution/exactness.rs
// Purpose : polynomial exactness of the convolution on every row
//
// The quadrature rules behind the discrete convolution integrate
// polynomial integrands exactly up to a degree that depends on the order
// `k`: 1 for `k = 1`, 3 for `k = 2, 3` and 5 for `k = 4, 5`. This holds
// on the start-up rows as well, provided the operands are the stored
// restrictions of single analytic functions, because the kernels extend
// the stored triangles by the continuation identities of the contour.
// The operands here are built from matrix polynomials,
//
// * `R(t, s) = -i Q(t - s)`,    `<(t, s) = i n Q(t - s)`,
// * `ceil(t, tau) = i Q(t) m(tau)`,
// * `M(tau) = MM(tau - beta / 2)`, extended by `M(tau + beta) = xi M(tau)`,
//
// with `Q(-x)^dagger = Q(x)` and the occupation number `n`; the middle
// function is the matrix polynomial `F(t)`. Every entry of every component of `A * f * B` is
// compared with the analytic integral, which the small polynomial algebra
// below evaluates exactly.
//

use kadanoffbaym::weights::Integrator;

use kadanoffbaym::convolution::{convolution, convolution_ab};

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

// ------------------------------------------------------------------
// constants
// ------------------------------------------------------------------

const EX_NT: i64 = 13;

const EX_NTAU: i64 = 16;

const EX_BETA: f64 = 4.0;

const EX_H: f64 = 0.05;

/// relative tolerance of an exactly integrated entry: the round-off of
/// the cases below stays below 3e-13, the smallest error of an inexact
/// case is above 7e-8
const EX_TOL: f64 = 1e-11;

// ------------------------------------------------------------------
// polynomials
// ------------------------------------------------------------------

/// polynomial with matrix coefficients, `p(x) = sum_p c[p] x^p`
#[derive(Clone)]
struct MPoly {
    c: Vec<DenseMat>,
}

/// polynomial with complex scalar coefficients
#[derive(Clone)]
struct CPoly {
    c: Vec<Complex>,
}

/// `out += a`
fn add_into(out: &mut DenseMat, a: &DenseMat) {
    for i in 0..a.nrows() {
        for j in 0..a.nrows() {
            let v = out.get(i, j) + a.get(i, j);
            out.set(i, j, v);
        }
    }
}

/// `z a`
fn scaled(a: &DenseMat, z: Complex) -> DenseMat {
    let mut o = DenseMat::zeros(a.nrows());
    for i in 0..a.nrows() {
        for j in 0..a.nrows() {
            o.set(i, j, a.get(i, j) * z);
        }
    }
    o
}

/// `a + b`
fn added(a: &DenseMat, b: &DenseMat) -> DenseMat {
    let mut o = DenseMat::zeros(a.nrows());
    add_into(&mut o, a);
    add_into(&mut o, b);
    o
}

/// `c - x`
fn c_minus_x(c: f64) -> CPoly {
    CPoly {
        c: vec![Complex::new(c, 0.0), Complex::new(-1.0, 0.0)],
    }
}

/// `x - c`
fn x_minus_c(c: f64) -> CPoly {
    CPoly {
        c: vec![Complex::new(-c, 0.0), Complex::ONE],
    }
}

/// the exact integral of `x^n` over `[a, b]`
fn moment(n: usize, a: f64, b: f64) -> f64 {
    (b.powi(n as i32 + 1) - a.powi(n as i32 + 1)) / (n as f64 + 1.0)
}

impl MPoly {
    fn zeros(d: usize, deg: usize) -> MPoly {
        MPoly {
            c: (0..=deg).map(|_| DenseMat::zeros(d)).collect(),
        }
    }

    fn identity(d: usize) -> MPoly {
        MPoly {
            c: vec![DenseMat::identity(d)],
        }
    }

    fn dim(&self) -> usize {
        self.c[0].nrows()
    }

    fn scale(&self, z: Complex) -> MPoly {
        MPoly {
            c: self.c.iter().map(|m| scaled(m, z)).collect(),
        }
    }

    /// matrix product `self * o`
    fn mul(&self, o: &MPoly) -> MPoly {
        let mut out = MPoly::zeros(self.dim(), self.c.len() + o.c.len() - 2);
        for (p, a) in self.c.iter().enumerate() {
            for (q, b) in o.c.iter().enumerate() {
                add_into(&mut out.c[p + q], &a.mat_mul(b));
            }
        }
        out
    }

    /// product with the scalar polynomial `o`
    fn mul_scalar(&self, o: &CPoly) -> MPoly {
        let mut out = MPoly::zeros(self.dim(), self.c.len() + o.c.len() - 2);
        for (p, a) in self.c.iter().enumerate() {
            for (q, b) in o.c.iter().enumerate() {
                add_into(&mut out.c[p + q], &scaled(a, *b));
            }
        }
        out
    }

    /// exact integral over `[a, b]`
    fn integral(&self, a: f64, b: f64) -> DenseMat {
        let mut out = DenseMat::zeros(self.dim());
        for (p, m) in self.c.iter().enumerate() {
            add_into(&mut out, &scaled(m, Complex::new(moment(p, a, b), 0.0)));
        }
        out
    }

    /// exact integral of `self * o` over `[a, b]`
    fn integral_of_product(&self, o: &MPoly, a: f64, b: f64) -> DenseMat {
        let mut out = DenseMat::zeros(self.dim());
        for (p, x) in self.c.iter().enumerate() {
            for (q, y) in o.c.iter().enumerate() {
                let w = Complex::new(moment(p + q, a, b), 0.0);
                add_into(&mut out, &scaled(&x.mat_mul(y), w));
            }
        }
        out
    }

    fn eval(&self, x: f64) -> DenseMat {
        let mut out = DenseMat::zeros(self.dim());
        let mut xp = 1.0;
        for m in &self.c {
            add_into(&mut out, &scaled(m, Complex::new(xp, 0.0)));
            xp *= x;
        }
        out
    }

    /// `self(arg(x))`, by Horner's rule
    fn compose(&self, arg: &CPoly) -> MPoly {
        let mut out = MPoly {
            c: vec![self.c[self.c.len() - 1].clone()],
        };
        for m in self.c[..self.c.len() - 1].iter().rev() {
            out = out.mul_scalar(arg);
            add_into(&mut out.c[0], m);
        }
        out
    }

    /// coefficient-wise adjoint (for a real argument)
    fn adjoint(&self) -> MPoly {
        MPoly {
            c: self.c.iter().map(|m| m.adjoint()).collect(),
        }
    }
}

impl CPoly {
    /// `self(c - x)`
    fn of_c_minus_x(&self, c: f64) -> CPoly {
        let mut out = CPoly {
            c: vec![Complex::ZERO; self.c.len()],
        };
        for z in self.c.iter().rev() {
            // Horner's rule in `c - x`: out = out (c - x) + z
            let mut next = vec![Complex::ZERO; self.c.len()];
            for (r, o) in out.c.iter().enumerate() {
                next[r] += *o * Complex::new(c, 0.0);
                if r + 1 < self.c.len() {
                    next[r + 1] -= *o;
                }
            }
            next[0] += *z;
            out.c = next;
        }
        out
    }

    /// coefficient-wise conjugate (for a real argument)
    fn conj(&self) -> CPoly {
        CPoly {
            c: self.c.iter().map(|z| z.conj()).collect(),
        }
    }

    /// exact integral of `self * o` over `[a, b]`
    fn integral_of_product(&self, o: &CPoly, a: f64, b: f64) -> Complex {
        let mut acc = Complex::ZERO;
        for (p, x) in self.c.iter().enumerate() {
            for (q, y) in o.c.iter().enumerate() {
                acc += (*x * *y).scale(moment(p + q, a, b));
            }
        }
        acc
    }

    fn eval(&self, x: f64) -> Complex {
        let mut acc = Complex::ZERO;
        let mut xp = 1.0;
        for c in &self.c {
            acc += c.scale(xp);
            xp *= x;
        }
        acc
    }
}

// ------------------------------------------------------------------
// the operands
// ------------------------------------------------------------------

/// one consistent operand (see the file header)
#[derive(Clone)]
struct Object {
    q: MPoly,
    occ: f64,
    m: CPoly,
    mm: MPoly,
    sign: Sign,
}

/// `d x d` matrix polynomial of degree `deg` with `Q(-x)^dagger = Q(x)`:
/// Hermitian even coefficients, anti-Hermitian odd ones. The entries
/// depend on `seed`, so two operands differ.
fn hermitian_poly(d: usize, deg: usize, seed: f64) -> MPoly {
    let mut out = MPoly::zeros(d, deg);
    for (p, m) in out.c.iter_mut().enumerate() {
        for a in 0..d {
            for b in 0..d {
                let (re, im) = if a == b {
                    (0.3 + 0.17 * seed * (a as f64 + 1.0) * (p as f64 + 1.0), 0.0)
                } else {
                    (
                        0.05 * (a as f64 + 1.0) * (b as f64 + 1.0) + 0.02 * p as f64,
                        0.03 * seed * (a as f64 - b as f64) * (p as f64 + 1.0),
                    )
                };
                let z = if p % 2 == 1 {
                    Complex::new(0.0, 1.0)
                } else {
                    Complex::ONE
                };
                m.set(a, b, z * Complex::new(re, im));
            }
        }
    }
    out
}

/// a general `d x d` matrix polynomial of degree `deg`
fn general_poly(d: usize, deg: usize, seed: f64) -> MPoly {
    let mut out = MPoly::zeros(d, deg);
    for (p, m) in out.c.iter_mut().enumerate() {
        for a in 0..d {
            for b in 0..d {
                m.set(
                    a,
                    b,
                    Complex::new(
                        0.21 * seed * (a as f64 + 1.3) * (b as f64 + 0.7) * (p as f64 + 1.1),
                        0.13 * seed * (a as f64 - 0.5) * (b as f64 + 2.0) * (p as f64 + 0.9),
                    ),
                );
            }
        }
    }
    out
}

/// a complex scalar polynomial of degree `deg`
fn scalar_poly(deg: usize, seed: f64) -> CPoly {
    CPoly {
        c: (0..=deg)
            .map(|p| {
                Complex::new(
                    0.5 * seed + 0.3 * p as f64,
                    -0.2 * seed + 0.1 * (p as f64 + 1.0),
                )
            })
            .collect(),
    }
}

/// the object `o` on the contour
fn fill(contour: &Contour, o: &Object) -> ContourGreen {
    let (nt, ntau) = (contour.nt, contour.ntau);
    let beta = contour.beta;
    let d = o.q.dim();
    let h = contour.dt();
    let dtau = beta / ntau as f64;
    let mut g = ContourGreen::new(contour, o.sign, Complex::ZERO);
    for q in 0..=ntau {
        let v = o.mm.eval(q as f64 * dtau - beta / 2.0);
        g.mat.block_mut(q as usize).copy_from_slice(v.raw());
    }
    for i in 0..=nt {
        let qi = o.q.eval(i as f64 * h);
        for j in 0..=i {
            let m = o.q.eval((i - j) as f64 * h);
            for a in 0..d {
                for b in 0..d {
                    g.set_ret(i, j, a, b, Complex::new(0.0, -1.0) * m.get(a, b));
                }
            }
        }
        for j in i..=nt {
            let m = o.q.eval((i - j) as f64 * h);
            for a in 0..d {
                for b in 0..d {
                    g.set_less(i, j, a, b, Complex::new(0.0, o.occ) * m.get(a, b));
                }
            }
        }
        for q in 0..=ntau {
            let mv = o.m.eval(q as f64 * dtau);
            for a in 0..d {
                for b in 0..d {
                    g.set_lmix(i, q, a, b, Complex::new(0.0, 1.0) * qi.get(a, b) * mv);
                }
            }
        }
    }
    g
}

// ------------------------------------------------------------------
// the analytic convolution
// ------------------------------------------------------------------

/// the analytic convolution `C = A * f * B` of two consistent objects,
/// with the factors of its integrands prepared once
struct Analytic {
    beta: f64,

    h: f64,

    dtau: f64,

    /// `A^R(t_m, s) f(s)` and `A^<(t_m, s) f(s)`, by `m`, as polynomials in `s`
    a_rf: Vec<MPoly>,
    a_lf: Vec<MPoly>,

    /// `B^R(s, t_n)`, `B^<(s, t_n)` and `B^A(s, t_n)`, by `n`, as polynomials in `s`
    b_ret: Vec<MPoly>,
    b_less: Vec<MPoly>,
    b_adv: Vec<MPoly>,

    /// `Q_A(t_m) f(0)` by `m` and `Q_B(t_n)^dagger` by `n`
    qa_f0: Vec<DenseMat>,
    qb_dag: Vec<DenseMat>,

    /// `i xi int_0^beta m_A(tau) conj(m_B(beta - tau)) dtau`
    less_mix: Complex,

    /// `int_0^{t_m} A^R(t_m,s) f(s) i Q_B(s) ds`, by `m`
    lmix_real: Vec<DenseMat>,

    /// `m_B(tau_q)` and `i [xi int_0^tau m_A B^M dtau' + int_tau^beta m_A B^M dtau']`
    /// at `tau_q`, by `q`
    m_b: Vec<Complex>,
    lmix_imag: Vec<DenseMat>,

    /// `A^M(tau - tau') f(0)` and `xi A^M(beta + tau - tau') f(0)` at `tau_q`, as polynomials in `tau'`
    a_mat: Vec<MPoly>,
    a_mat_cc: Vec<MPoly>,

    /// `B^M(tau')`, a polynomial in `tau'`
    b_mat: MPoly,
}

impl Analytic {
    fn new(a: &Object, b: &Object, f: Option<&MPoly>, contour: &Contour) -> Analytic {
        let (nt, ntau, beta, h) = (contour.nt, contour.ntau, contour.beta, contour.dt());
        let dtau = beta / ntau as f64;
        let d = a.q.dim();
        let xi = a.sign.as_i64() as f64;
        let fp = f.cloned().unwrap_or_else(|| MPoly::identity(d));
        let f0 = match f {
            Some(fp) => fp.eval(0.0),
            None => DenseMat::identity(d),
        };
        let i = Complex::new(0.0, 1.0);
        let (mut a_rf, mut a_lf, mut qa_f0, mut lmix_real) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut b_ret, mut b_less, mut b_adv, mut qb_dag) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let b_q = b.q.clone();
        for n in 0..=nt {
            let t = n as f64 * h;
            // A^R(t_n, s) = -i Q_A(t_n - s),  A^<(t_n, s) = i n Q_A(t_n - s)
            let qa = a.q.compose(&c_minus_x(t));
            let qa_rf = qa.scale(i.scale(-1.0)).mul(&fp);
            lmix_real.push(qa_rf.integral_of_product(&b_q, 0.0, t));
            a_rf.push(qa_rf);
            a_lf.push(qa.scale(i.scale(a.occ)).mul(&fp));
            qa_f0.push(a.q.eval(t).mat_mul(&f0));
            // B^R(s, t_n) = -i Q_B(s - t_n),  B^<(s, t_n) = i n Q_B(s - t_n)
            b_ret.push(b.q.compose(&x_minus_c(t)).scale(i.scale(-1.0)));
            b_less.push(b.q.compose(&x_minus_c(t)).scale(i.scale(b.occ)));
            // B^A(s, t_n) = [B^R(t_n, s)]^dagger = i Q_B(t_n - s)^dagger
            b_adv.push(b.q.compose(&c_minus_x(t)).adjoint().scale(i));
            qb_dag.push(b.q.eval(t).adjoint());
        }
        // the third term of the lesser component,
        // -i int A^ceil(t_m,tau) f(0) B^floor(tau,t_n) dtau with
        // B^floor(tau,t) = -xi [B^ceil(t,beta-tau)]^dagger
        let mb = b.m.of_c_minus_x(beta).conj();
        let less_mix = i.scale(xi) * a.m.integral_of_product(&mb, 0.0, beta);
        // the imaginary-time integrals of the left-mixing component:
        // B^M(tau' - tau) = xi B^M(tau' - tau + beta) for tau' < tau
        let f0_poly = MPoly {
            c: vec![f0.clone()],
        };
        let (mut m_b, mut lmix_imag, mut a_mat, mut a_mat_cc) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for q in 0..=ntau {
            let tau = q as f64 * dtau;
            let below = b.mm.compose(&x_minus_c(tau - beta / 2.0)).mul_scalar(&a.m);
            let above = b.mm.compose(&x_minus_c(tau + beta / 2.0)).mul_scalar(&a.m);
            let part = added(
                &scaled(&below.integral(0.0, tau), Complex::new(xi, 0.0)),
                &above.integral(tau, beta),
            );
            m_b.push(b.m.eval(tau));
            lmix_imag.push(scaled(&part, i));
            // A^M(tau - tau') = MM_A(tau - beta/2 - tau'),
            // A^M(beta + tau - tau') = MM_A(beta/2 + tau - tau')
            a_mat.push(a.mm.compose(&c_minus_x(tau - beta / 2.0)).mul(&f0_poly));
            a_mat_cc.push(
                a.mm.compose(&c_minus_x(beta / 2.0 + tau))
                    .scale(Complex::new(xi, 0.0))
                    .mul(&f0_poly),
            );
        }
        let b_mat = b.mm.compose(&x_minus_c(beta / 2.0));
        Analytic {
            beta,
            h,
            dtau,
            a_rf,
            a_lf,
            b_ret,
            b_less,
            b_adv,
            qa_f0,
            qb_dag,
            less_mix,
            lmix_real,
            m_b,
            lmix_imag,
            a_mat,
            a_mat_cc,
            b_mat,
        }
    }

    /// `C^R(t_m, t_n) = int_{t_n}^{t_m} A^R(t_m,s) f(s) B^R(s,t_n) ds`
    fn ret(&self, m: usize, n: usize) -> DenseMat {
        self.a_rf[m].integral_of_product(&self.b_ret[n], n as f64 * self.h, m as f64 * self.h)
    }

    /// `C^<(t_m, t_n)` for `m <= n`
    fn less(&self, m: usize, n: usize) -> DenseMat {
        // C1 = int_0^{t_m} A^R(t_m,s) f(s) B^<(s,t_n) ds
        // C2 = int_0^{t_n} A^<(t_m,s) f(s) B^A(s,t_n) ds
        let c1 = self.a_rf[m].integral_of_product(&self.b_less[n], 0.0, m as f64 * self.h);
        let c2 = self.a_lf[m].integral_of_product(&self.b_adv[n], 0.0, n as f64 * self.h);
        // C3 = i xi Q_A(t_m) f(0) Q_B(t_n)^dagger int m_A(tau) conj(m_B(beta - tau)) dtau
        let c3 = scaled(&self.qa_f0[m].mat_mul(&self.qb_dag[n]), self.less_mix);
        added(&added(&c1, &c2), &c3)
    }

    /// `C^ceil(t_m, tau_q)`
    fn lmix(&self, m: usize, q: usize) -> DenseMat {
        // C1 = int_0^{t_m} A^R f B^ceil(s,tau) ds,  B^ceil(s,tau) = i Q_B(s) m_B(tau)
        let c1 = scaled(&self.lmix_real[m], Complex::new(0.0, 1.0) * self.m_b[q]);
        // C2 + C3 = i Q_A(t_m) f(0) [xi int_0^tau m_A B^M + int_tau^beta m_A B^M]
        added(&c1, &self.qa_f0[m].mat_mul(&self.lmix_imag[q]))
    }

    /// `C^M(tau_q)`
    fn mat(&self, q: usize) -> DenseMat {
        let tau = q as f64 * self.dtau;
        let c1 = self.a_mat[q].integral_of_product(&self.b_mat, 0.0, tau);
        let c2 = self.a_mat_cc[q].integral_of_product(&self.b_mat, tau, self.beta);
        added(&c1, &c2)
    }
}

// ------------------------------------------------------------------
// comparison
// ------------------------------------------------------------------

/// `|got - want| / max(1, |want|)`, the largest over the entries
fn block_deviation(got: &[Complex], want: &DenseMat) -> f64 {
    let mut e = 0.0f64;
    for (x, y) in got.iter().zip(want.raw()) {
        e = f64::max(e, (*x - *y).abs() / y.abs().max(1.0));
    }
    e
}

/// the largest deviation of every component (mat, ret, lmix, less)
fn deviation(c: &ContourGreen, ex: &Analytic) -> [f64; 4] {
    let (nt, ntau) = (c.nt as i64, c.ntau as i64);
    let mut errs = [0.0f64; 4];
    for q in 0..=ntau {
        errs[0] = f64::max(
            errs[0],
            block_deviation(c.mat.block(q as usize), &ex.mat(q as usize)),
        );
    }
    for i in 0..=nt {
        for j in 0..=i {
            let (iu, ju) = (i as usize, j as usize);
            errs[1] = f64::max(
                errs[1],
                block_deviation(c.ret.block(c.ret.idx(i, j)), &ex.ret(iu, ju)),
            );
        }
        for j in i..=nt {
            let (iu, ju) = (i as usize, j as usize);
            errs[3] = f64::max(
                errs[3],
                block_deviation(c.less.block(c.less.idx(i, j)), &ex.less(iu, ju)),
            );
        }
        for q in 0..=ntau {
            errs[2] = f64::max(
                errs[2],
                block_deviation(
                    c.lmix.block(c.lmix.idx(i, q)),
                    &ex.lmix(i as usize, q as usize),
                ),
            );
        }
    }
    errs
}

// ------------------------------------------------------------------
// the cases
// ------------------------------------------------------------------

/// polynomial degrees of one case
#[derive(Clone, Copy, Debug)]
struct Degrees {
    /// degree of `Q`
    q: usize,

    /// degree of the middle function `F` (none for Type-1)
    f: Option<usize>,

    /// degree of `m` and `MM`
    tau: usize,
}

/// the largest degrees that every row integrates exactly at order `k`
fn exact_degrees(k: i64, typ: i64) -> Degrees {
    // the integrands of the real-time rows contain Q_A Q_B (Type-1) or
    // Q_A F Q_B (Type-2), those of the imaginary-time rows m_A m_B or
    // MM_A MM_B. At `k = 2` the start-up rows of the Type-2 convolution
    // are exact for a linear `F` only if `Q` is constant.
    match (k, typ) {
        (1, _) => Degrees {
            q: 0,
            f: (typ == 2).then_some(0),
            tau: 0,
        },
        (2 | 3, 1) => Degrees {
            q: 1,
            f: None,
            tau: 1,
        },
        (2, 2) => Degrees {
            q: 0,
            f: Some(1),
            tau: 1,
        },
        (3 | 4, 2) => Degrees {
            q: 1,
            f: Some(1),
            tau: if k == 3 { 1 } else { 2 },
        },
        (_, 1) => Degrees {
            q: 2,
            f: None,
            tau: 2,
        },
        _ => Degrees {
            q: 2,
            f: Some(1),
            tau: 2,
        },
    }
}

/// the deviations (mat, ret, lmix, less) of `A * f * B` for one case
fn run(sign: Sign, k: i64, d: usize, deg: Degrees) -> [f64; 4] {
    let contour = Contour::new(
        EX_NT,
        EX_NTAU,
        d as i64,
        d as i64,
        EX_NT as f64 * EX_H,
        EX_BETA,
    );
    let a = Object {
        q: hermitian_poly(d, deg.q, 1.0),
        occ: 0.7,
        m: scalar_poly(deg.tau, 1.0),
        mm: general_poly(d, deg.tau, 0.8),
        sign,
    };
    let b = Object {
        q: hermitian_poly(d, deg.q, -1.7),
        occ: 0.4,
        m: scalar_poly(deg.tau, -0.6),
        mm: general_poly(d, deg.tau, -0.3),
        sign,
    };
    let (ga, gb) = (fill(&contour, &a), fill(&contour, &b));
    let f = deg.f.map(|fd| general_poly(d, fd, 0.9));
    let mut c = ContourGreen::new(&contour, sign, Complex::ZERO);
    let integ = Integrator::new(k);
    match &f {
        Some(fp) => {
            let mut tf = TimeFunction::new(EX_NT as usize, d, d, Complex::ZERO);
            for t in -1..=EX_NT {
                let v = fp.eval(t.max(0) as f64 * EX_H);
                tf.block_mut(t).copy_from_slice(v.raw());
            }
            convolution(&mut c, &ga, &ga, Some(&tf), &gb, &gb, &integ, EX_BETA, EX_H);
        }
        None => convolution_ab(&mut c, &ga, &gb, &integ, EX_BETA, EX_H),
    }
    let ex = Analytic::new(&a, &b, f.as_ref(), &contour);
    deviation(&c, &ex)
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

/// At every order, for both statistics, Type-1 and Type-2, and the block
/// sizes 1, 2, 3 and 4, all rows of all components are the analytic
/// integrals whenever the integrands do not exceed the exactness degree
/// of the order.
#[test]
fn polynomial_exactness_every_row() {
    for sign in [Sign::Fermi, Sign::Bose] {
        for k in 1..=5i64 {
            for typ in [1i64, 2] {
                for d in [1usize, 2, 3, 4] {
                    let deg = exact_degrees(k, typ);
                    let errs = run(sign, k, d, deg);
                    for (slot, e) in errs.iter().enumerate() {
                        assert!(
                            *e < EX_TOL,
                            "{sign:?}, k {k}, Type-{typ}, d {d}, degrees {deg:?}: component {slot} deviation {e:.3e}"
                        );
                    }
                }
            }
        }
    }
}

/// One degree of `Q` beyond the exactness of the order the rows are no
/// longer exact: the comparison of `polynomial_exactness_every_row` does
/// see the quadrature.
#[test]
fn polynomial_exactness_is_tight() {
    for sign in [Sign::Fermi, Sign::Bose] {
        for k in 1..=5i64 {
            for typ in [1i64, 2] {
                let mut deg = exact_degrees(k, typ);
                deg.q += 1;
                let errs = run(sign, k, 2, deg);
                assert!(
                    errs[1] > 100.0 * EX_TOL,
                    "{sign:?}, k {k}, Type-{typ}, Q of degree {}: retarded deviation {:.3e}",
                    deg.q,
                    errs[1]
                );
            }
        }
    }
    // the same for the imaginary-time polynomials at order 1
    let deg = Degrees {
        q: 0,
        f: None,
        tau: 1,
    };
    let errs = run(Sign::Fermi, 1, 1, deg);
    assert!(
        errs[0] > 100.0 * EX_TOL,
        "Matsubara deviation {:.3e}",
        errs[0]
    );
    assert!(
        errs[2] > 100.0 * EX_TOL,
        "left-mixing deviation {:.3e}",
        errs[2]
    );
    assert!(errs[3] > 100.0 * EX_TOL, "lesser deviation {:.3e}", errs[3]);
}
