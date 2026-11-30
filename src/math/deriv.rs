//
// Project : SuDi (苏堤)
// File    : src/math/deriv.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : left/right derivatives of a contour Green's function
//

//!
//! *Remarks* : *Differentiation of Contour-Ordered Green's Functions*
//!
//! The left and right derivatives of a two-time contour function are
//! defined as
//!
//! ```math
//! \begin{equation}
//! [\partial_1 A](t,t') = +i \partial_t A(t,t'),
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! [\partial_2 A](t,t') = -i \partial_{t'} A(t,t').
//! \end{equation}
//! ```
//!
//! For the Matsubara component, which is translationally invariant, the
//! two derivatives are identical,
//!
//! ```math
//! \begin{equation}
//! [\partial_1 A]^{M}(\tau) = [\partial_2 A]^{M}(\tau)
//!     = -\partial_\tau A^{M}(\tau).
//! \end{equation}
//! ```
//!
//! At the real time axis, the derivative at the time step ``n`` is
//! evaluated by the ``k``-th order polynomial differentiation weights
//! ``D^{(k)}_{nl}`` if ``n \le k`` (the values at ``0, \cdots, k`` are
//! needed), and by the backward differentiation formula of order ``k + 1``
//! otherwise. For the mixing component, the derivative with respect to the
//! imaginary time argument is evaluated in the same way, and it carries no
//! factor ``i``.
//!
//! The elements outside the stored triangles of the `ret` and `less`
//! components are reconstructed from `Acc` via the hermitian conjugate
//! relations, ``A^{R}(t,t') = -[A_{cc}^{R}(t',t)]^{\dagger}`` and
//! ``A^{<}(t,t') = -[A_{cc}^{<}(t',t)]^{\dagger}``. If `A` is hermitian,
//! simply provide `Acc = A`.
//!

use std::ptr;

use crate::complex::Complex;
use crate::types::ContourGreen;
use crate::weights::Integrator;

use crate::types::adjoint_block_into;

/// Imaginary-time derivative of the Matsubara component.
///
/// Calculate the derivative ``-\\partial_\\tau A^{M}(\\tau)`` and store it in
/// the Matsubara component of `da`. Forward (backward) differentiation is
/// used near ``\\tau = 0`` (``\\tau = \\beta``), and backward differentiation
/// is used for the remaining points. `da` and `a` must share the grid and the
/// block shape, and the grid needs `ntau >= 2k + 1`.
///
/// `integ` is the integrator.
pub fn deriv1_matsubara(da: &mut ContourGreen, a: &ContourGreen, integ: &Integrator, beta: f64) {
    let k = integ.k;
    let k1 = k + 1;
    let n = a.ntau as i64; // last tau index (0-based)
    assert!(beta > 0.0);
    assert!(da.ntau == a.ntau && da.equaldims(a));
    assert!(a.ntau as i64 > 2 * k, "deriv1_matsubara: ntau >= 2k+1");
    let hv = beta / n as f64;
    let b = a.size1 * a.size2;
    let mut c = vec![Complex::ZERO; b];

    // both boundaries
    for t in 0..=k {
        // c = -sum_l BDW[l] * mat[t + l]
        c.fill(Complex::ZERO);
        for l in 0..=k1 {
            let blk = a.mat.block((t + l) as usize);
            for (cc, s) in c.iter_mut().zip(blk) {
                *cc -= *s * integ.bdw.at(l as usize);
            }
        }
        let d = da.mat.block_mut(t as usize);
        for (d, cc) in d.iter_mut().zip(&c) {
            *d = *cc / (-hv);
        }
        // c = sum_l BDW[l] * mat[n - t - l] -> dA.mat[n - t]
        c.fill(Complex::ZERO);
        for l in 0..=k1 {
            let blk = a.mat.block((n - t - l) as usize);
            for (cc, s) in c.iter_mut().zip(blk) {
                *cc += *s * integ.bdw.at(l as usize);
            }
        }
        let d = da.mat.block_mut((n - t) as usize);
        for (d, cc) in d.iter_mut().zip(&c) {
            *d = *cc / (-hv);
        }
    }
    // interior: BDF
    for t in k1..=(n - k1) {
        c.fill(Complex::ZERO);
        for l in 0..=k1 {
            let blk = a.mat.block((t - l) as usize);
            for (cc, s) in c.iter_mut().zip(blk) {
                *cc += *s * integ.bdw.at(l as usize);
            }
        }
        let d = da.mat.block_mut(t as usize);
        for (d, cc) in d.iter_mut().zip(&c) {
            *d = *cc / (-hv);
        }
    }
}

/// Whether the left derivative of the element `(i, j)` takes a block of the
/// Hermitian conjugate partner.
fn deriv1_reads_partner(i: i64, j: i64, k: i64) -> bool {
    let k1 = k + 1;
    (j <= i && ((i < k1 && j > 0) || (i >= k1 && i - k1 < j))) || (j >= i && i < k1 && j < k)
}

/// Whether the right derivative of the element `(i, j)` takes a block of the
/// Hermitian conjugate partner.
fn deriv2_reads_partner(i: i64, j: i64, k: i64) -> bool {
    let k1 = k + 1;
    (j <= i && j < k1 && i < k) || (j >= i && ((j < k1 && i > 0) || (j >= k1 && i > j - k1)))
}

/// Left derivative `i d/dt_1 A(t_i, t_j)` of one element.
///
/// Calculate the left derivative ``i \\partial_t A(t_i,t_j)``. If `j ≤ i`,
/// the `ret` component of `da` at `(i,j)` is set. If `j ≥ i`, the `less`
/// component of `da` at `(i,j)` is set. If `i ≤ k`, `a` must be known at
/// the time steps `0, ..., k`.
///
/// `acc` is the Hermitian conjugate partner of `a`, with the transposed
/// blocks (`a.size2 x a.size1`). `None` passes `a` itself, which serves the
/// elements whose derivative needs no block of the partner; for any other
/// element `a` must be square. `da` gets the block shape of `a`; `h` is the
/// time step.
///
/// `integ` is the integrator.
pub fn deriv1_element(
    i: i64,
    j: i64,
    da: &mut ContourGreen,
    a: &ContourGreen,
    acc: Option<&ContourGreen>,
    integ: &Integrator,
    h: f64,
) {
    let k = integ.k;
    let k1 = k + 1;
    let nt = a.nt as i64;
    assert!(h > 0.0);
    assert!((0..=nt).contains(&i) && (0..=nt).contains(&j));
    assert!(nt >= k1);
    assert!(
        acc.is_some() || a.size1 == a.size2 || !deriv1_reads_partner(i, j, k),
        "deriv1_element: the derivative of the element ({i}, {j}) takes a block of the \
         Hermitian conjugate partner; without `acc` this needs square blocks (got {} x {})",
        a.size1,
        a.size2
    );
    assert!(!ptr::eq(da, a), "output must differ from input A");
    if let Some(x) = acc {
        assert!(
            x.size1 == a.size2 && x.size2 == a.size1,
            "deriv1_element: `acc` must be the Hermitian conjugate partner of `a` with the \
             transposed shape {}x{}, got {}x{}",
            a.size2,
            a.size1,
            x.size1,
            x.size2
        );
        assert!(!ptr::eq(da, x), "output must differ from input Acc");
    }
    assert!(
        da.size1 == a.size1 && da.size2 == a.size2,
        "deriv1_element: `da` must have the block shape of `a` ({} x {}), got {} x {}",
        a.size1,
        a.size2,
        da.size1,
        da.size2
    );
    let b = a.size1 * a.size2;
    let mut c = vec![Complex::ZERO; b];
    let mut adj = vec![Complex::ZERO; b];
    let herm = acc.unwrap_or(a);
    if j <= i {
        c.fill(Complex::ZERO);
        if i < k1 {
            // startup: polynomial differentiation weights
            for l in 0..=k {
                let w = integ.pdw.at(i as usize, l as usize);
                if l < j {
                    // ret(j, l) with l < j: outside the stored triangle
                    adjoint_block_into(herm.ret_raw_block(j, l), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.ret_raw_block(l, j);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                if i - l < j {
                    adjoint_block_into(herm.ret_raw_block(j, i - l), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.ret_raw_block(i - l, j);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        }
        let dst = da.ret_raw_block_mut(i, j);
        let f = Complex::new(0.0, 1.0 / h);
        for (d, cc) in dst.iter_mut().zip(&c) {
            *d = *cc * f;
        }
    }
    if j >= i {
        c.fill(Complex::ZERO);
        if i < k1 {
            for l in 0..=k {
                let w = integ.pdw.at(i as usize, l as usize);
                if l > j {
                    // less(l, j) with l > j: outside the stored triangle
                    adjoint_block_into(herm.less_raw_block(j, l), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.less_raw_block(l, j);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                let blk = a.less_raw_block(i - l, j);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        }
        let dst = da.less_raw_block_mut(i, j);
        let f = Complex::new(0.0, 1.0 / h);
        for (d, cc) in dst.iter_mut().zip(&c) {
            *d = *cc * f;
        }
    }
}

/// Right derivative `-i d/dt_2 A(t_i, t_j)` of one element.
///
/// Calculate the right derivative ``-i \\partial_{t'} A(t_i,t_j)``. If
/// `j ≤ i`, the `ret` component of `da` at `(i,j)` is set. If `j ≥ i`, the
/// `less` component of `da` at `(i,j)` is set. If `j ≤ k`, `a` must be
/// known at the time steps `0, ..., k`.
///
/// `acc` is the Hermitian conjugate partner of `a`, with the transposed
/// blocks (`a.size2 x a.size1`). `None` passes `a` itself, which serves the
/// elements whose derivative needs no block of the partner; for any other
/// element `a` must be square. `da` gets the block shape of `a`; `h` is the
/// time step.
///
/// `integ` is the integrator.
pub fn deriv2_element(
    i: i64,
    j: i64,
    da: &mut ContourGreen,
    a: &ContourGreen,
    acc: Option<&ContourGreen>,
    integ: &Integrator,
    h: f64,
) {
    let k = integ.k;
    let k1 = k + 1;
    let nt = a.nt as i64;
    assert!(h > 0.0);
    assert!((0..=nt).contains(&i) && (0..=nt).contains(&j));
    assert!(
        acc.is_some() || a.size1 == a.size2 || !deriv2_reads_partner(i, j, k),
        "deriv2_element: the derivative of the element ({i}, {j}) takes a block of the \
         Hermitian conjugate partner; without `acc` this needs square blocks (got {} x {})",
        a.size1,
        a.size2
    );
    if let Some(x) = acc {
        assert!(
            x.size1 == a.size2 && x.size2 == a.size1,
            "deriv2_element: `acc` must be the Hermitian conjugate partner of `a` with the \
             transposed shape {}x{}, got {}x{}",
            a.size2,
            a.size1,
            x.size1,
            x.size2
        );
    }
    assert!(
        da.size1 == a.size1 && da.size2 == a.size2,
        "deriv2_element: `da` must have the block shape of `a` ({} x {}), got {} x {}",
        a.size1,
        a.size2,
        da.size1,
        da.size2
    );
    let b = a.size1 * a.size2;
    let mut c = vec![Complex::ZERO; b];
    let mut adj = vec![Complex::ZERO; b];
    let herm = acc.unwrap_or(a);
    if j <= i {
        c.fill(Complex::ZERO);
        if j < k1 {
            for l in 0..=k {
                let w = integ.pdw.at(j as usize, l as usize);
                if i < l {
                    // ret(l, i) with i < l: outside the stored triangle
                    adjoint_block_into(herm.ret_raw_block(l, i), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.ret_raw_block(i, l);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                let blk = a.ret_raw_block(i, j - l);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        }
        let dst = da.ret_raw_block_mut(i, j);
        let f = Complex::new(0.0, -1.0 / h);
        for (d, cc) in dst.iter_mut().zip(&c) {
            *d = *cc * f;
        }
    }
    if j >= i {
        c.fill(Complex::ZERO);
        if j < k1 {
            for l in 0..=k {
                let w = integ.pdw.at(j as usize, l as usize);
                if i > l {
                    // less(l, i) with i > l: outside the stored triangle
                    adjoint_block_into(herm.less_raw_block(l, i), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.less_raw_block(i, l);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                if i > j - l {
                    adjoint_block_into(herm.less_raw_block(j - l, i), &mut adj, a.size1, a.size2);
                    for (cc, aa) in c.iter_mut().zip(&adj) {
                        *cc -= *aa * w;
                    }
                } else {
                    let blk = a.less_raw_block(i, j - l);
                    for (cc, s) in c.iter_mut().zip(blk) {
                        *cc += *s * w;
                    }
                }
            }
        }
        let dst = da.less_raw_block_mut(i, j);
        let f = Complex::new(0.0, -1.0 / h);
        for (d, cc) in dst.iter_mut().zip(&c) {
            *d = *cc * f;
        }
    }
}

/// Common checks of the derivatives of one left-mixing row: `tstp` inside
/// the grid of `a`, the time steps `0, ..., k` and the imaginary time
/// points `0, ..., k` of `a` available, `da` distinct from `a` and equal
/// to it in grid and block shape.
fn check_lmix_row(name: &str, tstp: i64, da: &ContourGreen, a: &ContourGreen, k: i64) {
    let nt = a.nt as i64;
    assert!(
        (0..=nt).contains(&tstp),
        "{name}: 0 <= tstp <= nt, got tstp {tstp} and nt {nt}"
    );
    assert!(
        nt > k && a.ntau as i64 >= k,
        "{name}: `a` needs the time steps 0..=k and the imaginary time points 0..=k, got nt {nt}, \
         ntau {} and k {k}",
        a.ntau
    );
    assert!(!ptr::eq(da, a), "output must differ from input A");
    assert!(
        da.is_compatible(a),
        "{name}: `da` must have the grid and the block shape of `a` (nt {}, ntau {}, {} x {}), got \
         (nt {}, ntau {}, {} x {})",
        a.nt,
        a.ntau,
        a.size1,
        a.size2,
        da.nt,
        da.ntau,
        da.size1,
        da.size2
    );
}

/// Left derivative `i d/dt A^rangle(t, tau)` of one left-mixing row.
///
/// Calculate the left derivative ``i \\partial_t A^{\\rangle}(t,\\tau)`` of
/// the left-mixing component in the row `tstp`: the blocks `(tstp, m)` of
/// the `lmix` component of `da` are set for every imaginary time point
/// `m`. The time derivative uses the ``k``-th order polynomial
/// differentiation weights if `tstp ≤ k`, and the backward differentiation
/// formula of order ``k + 1`` otherwise. The component is stored for
/// every `(t, tau)`, so no partner is needed and the blocks of `a` may be
/// non-square. `a` must hold the time steps `0, ..., k` and the imaginary
/// time points `0, ..., k`; `da` must have the grid and the block shape of
/// `a`; `h` is the time step.
///
/// `integ` is the integrator.
pub fn deriv1_lmix(tstp: i64, da: &mut ContourGreen, a: &ContourGreen, integ: &Integrator, h: f64) {
    let k = integ.k;
    let k1 = k + 1;
    let ntau = a.ntau as i64;
    assert!(h > 0.0);
    check_lmix_row("deriv1_lmix", tstp, da, a, k);
    let b = a.size1 * a.size2;
    let mut c = vec![Complex::ZERO; b];
    let f = Complex::new(0.0, 1.0 / h);
    for m in 0..=ntau {
        c.fill(Complex::ZERO);
        if tstp < k1 {
            // startup: polynomial differentiation weights
            for l in 0..=k {
                let w = integ.pdw.at(tstp as usize, l as usize);
                let blk = a.lmix_raw_block(l, m);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                let blk = a.lmix_raw_block(tstp - l, m);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        }
        for (d, cc) in da.lmix_raw_block_mut(tstp, m).iter_mut().zip(&c) {
            *d = *cc * f;
        }
    }
}

/// Right derivative `d/dtau A^rangle(t, tau)` of one left-mixing row.
///
/// Calculate the derivative ``\\partial_\\tau A^{\\rangle}(t,\\tau)`` of the
/// left-mixing component with respect to its imaginary time argument in
/// the row `tstp`: the blocks `(tstp, m)` of the `lmix` component of `da`
/// are set for every imaginary time point `m`. The imaginary time
/// derivative uses the ``k``-th order polynomial differentiation weights
/// if `m ≤ k`, and the backward differentiation formula of order
/// ``k + 1`` otherwise; it carries no factor ``i``. The component is
/// stored for every `(t, tau)`, so no partner is needed and the blocks of
/// `a` may be non-square. `a` must hold the time steps `0, ..., k` and the
/// imaginary time points `0, ..., k`; `da` must have the grid and the block
/// shape of `a`. `beta` is the inverse temperature; the imaginary time step
/// is `beta / ntau`.
///
/// `integ` is the integrator.
pub fn deriv2_lmix(
    tstp: i64,
    da: &mut ContourGreen,
    a: &ContourGreen,
    integ: &Integrator,
    beta: f64,
) {
    let k = integ.k;
    let k1 = k + 1;
    let ntau = a.ntau as i64;
    assert!(beta > 0.0);
    check_lmix_row("deriv2_lmix", tstp, da, a, k);
    let hv = beta / ntau as f64;
    let b = a.size1 * a.size2;
    let mut c = vec![Complex::ZERO; b];
    for m in 0..=ntau {
        c.fill(Complex::ZERO);
        if m < k1 {
            // startup: polynomial differentiation weights
            for l in 0..=k {
                let w = integ.pdw.at(m as usize, l as usize);
                let blk = a.lmix_raw_block(tstp, l);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        } else {
            for l in 0..=k1 {
                let w = integ.bdw.at(l as usize);
                let blk = a.lmix_raw_block(tstp, m - l);
                for (cc, s) in c.iter_mut().zip(blk) {
                    *cc += *s * w;
                }
            }
        }
        for (d, cc) in da.lmix_raw_block_mut(tstp, m).iter_mut().zip(&c) {
            *d = *cc / hv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::DenseMat;
    use crate::types::{Contour, Sign};

    use crate::equilibrium::from_ham;
    use crate::math::rand_c64_scaled;

    /// Two-variable matrix polynomial of degree `deg` with `a + b <= deg`
    /// terms.
    struct Poly2 {
        /// Total degree of the polynomial.
        deg: usize,

        /// Number of elements of one block.
        nel: usize,

        /// Coefficient blocks `c[a][b]` for `a + b <= deg`.
        c: Vec<Vec<Vec<Complex>>>, // c[a][b] = block
    }

    impl Poly2 {
        /// A polynomial with random coefficient blocks from the stream seeded
        /// with `seed`.
        fn new(deg: usize, nel: usize, seed: u64) -> Self {
            let mut rng = seed;
            let mut c = vec![vec![vec![Complex::ZERO; nel]; deg + 1]; deg + 1];
            for (a, ca) in c.iter_mut().enumerate() {
                for (b, cab) in ca.iter_mut().enumerate() {
                    if a + b <= deg {
                        for z in cab.iter_mut() {
                            *z = rand_c64_scaled(&mut rng, 2.0);
                        }
                    }
                }
            }
            Self { deg, nel, c }
        }

        /// Evaluate the polynomial at `(t, s)`.
        fn eval(&self, t: f64, s: f64) -> Vec<Complex> {
            let mut out = vec![Complex::ZERO; self.nel];
            for a in 0..=self.deg {
                for b in 0..=self.deg {
                    if a + b <= self.deg {
                        let w = Complex::new(t.powi(a as i32) * s.powi(b as i32), 0.0);
                        for (o, cz) in out.iter_mut().zip(&self.c[a][b]) {
                            *o += *cz * w;
                        }
                    }
                }
            }
            out
        }

        /// d/dt.
        fn deriv_t(&self, t: f64, s: f64) -> Vec<Complex> {
            let mut out = vec![Complex::ZERO; self.nel];
            for a in 1..=self.deg {
                for b in 0..=self.deg {
                    if a + b <= self.deg {
                        let w =
                            Complex::new((a as f64) * t.powi(a as i32 - 1) * s.powi(b as i32), 0.0);
                        for (o, cz) in out.iter_mut().zip(&self.c[a][b]) {
                            *o += *cz * w;
                        }
                    }
                }
            }
            out
        }

        /// d/ds.
        fn deriv_s(&self, t: f64, s: f64) -> Vec<Complex> {
            let mut out = vec![Complex::ZERO; self.nel];
            for a in 0..=self.deg {
                for b in 1..=self.deg {
                    if a + b <= self.deg {
                        let w =
                            Complex::new((b as f64) * t.powi(a as i32) * s.powi(b as i32 - 1), 0.0);
                        for (o, cz) in out.iter_mut().zip(&self.c[a][b]) {
                            *o += *cz * w;
                        }
                    }
                }
            }
            out
        }
    }

    /// `f64::max` that lets a NaN operand win (an error made of NaN fails).
    fn nan_max(a: f64, b: f64) -> f64 {
        if b.is_nan() || b > a { b } else { a }
    }

    /// Fill the retarded, lesser and Matsubara components of `a`, and of its
    /// partner `acc`, from the polynomials `fr`, `fl` and `fx` on the grid.
    fn fill_from_polynomials(
        a: &mut ContourGreen,
        acc: &mut ContourGreen,
        h: f64,
        fr: &Poly2,
        fl: &Poly2,
        fx: &Poly2,
        hv: f64,
    ) {
        let (nt, ntau) = (a.nt as i64, a.ntau as i64);
        for i in 0..=nt {
            for j in 0..=i {
                a.ret_raw_block_mut(i, j)
                    .copy_from_slice(&fr.eval(i as f64 * h, j as f64 * h));
                acc.ret_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&fr.eval(j as f64 * h, i as f64 * h)));
            }
        }
        for j in 0..=nt {
            for i in 0..=j {
                a.less_raw_block_mut(i, j)
                    .copy_from_slice(&fl.eval(i as f64 * h, j as f64 * h));
                acc.less_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&fl.eval(j as f64 * h, i as f64 * h)));
            }
        }
        for m in 0..=ntau {
            let v = fx.eval(m as f64 * hv, 0.0);
            a.mat_raw_block_mut(m).copy_from_slice(&v);
        }
    }

    /// Fill the left-mixing component of `a` with the polynomial `fm` in
    /// `(t, tau)` on the grid.
    fn fill_lmix_from_polynomial(a: &mut ContourGreen, h: f64, fm: &Poly2, hv: f64) {
        let (nt, ntau) = (a.nt as i64, a.ntau as i64);
        for i in 0..=nt {
            for m in 0..=ntau {
                let v = fm.eval(i as f64 * h, m as f64 * hv);
                a.lmix_raw_block_mut(i, m).copy_from_slice(&v);
            }
        }
    }

    /// ret(i, j) = i e^{-i eps (t_i - t_j)}: anti-hermitian (matches the
    /// tilde-G^R continuation G(t,t') = -G(t',t)^dagger) and solves
    /// i d/dt_1 G = eps G. Scalar size 1.
    fn oscillating_green(nt: usize, ntau: usize, eps: f64, dt: f64, beta: f64) -> ContourGreen {
        let c = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * dt, beta);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        for i in 0..=nt {
            for j in 0..=i {
                let v =
                    Complex::from_polar(1.0, -eps * (i - j) as f64 * dt) * Complex::new(0.0, 1.0);
                g.set_ret(i as i64, j as i64, 0, 0, v);
            }
            for jj in i..=nt {
                let v =
                    Complex::from_polar(1.0, -eps * (jj - i) as f64 * dt) * Complex::new(0.0, -1.0);
                g.set_less(i as i64, jj as i64, 0, 0, v);
            }
        }
        g
    }

    /// -(block)† for square blocks.
    fn negative_adjoint(blk: &[Complex]) -> Vec<Complex> {
        let n = (blk.len() as f64).sqrt() as usize;
        let mut out = vec![Complex::ZERO; blk.len()];
        for a in 0..n {
            for b in 0..n {
                out[b * n + a] = -blk[a * n + b].conj();
            }
        }
        out
    }

    /// The element of the flat index `q` of the matrix `m`.
    fn flat_element(m: &DenseMat, q: usize) -> Complex {
        m.get(q / m.ncols(), q % m.ncols())
    }

    /// The largest elementwise error between `got` and `want`, starting from
    /// `err`.
    fn max_block_error(err: f64, got: &[Complex], want: &[Complex]) -> f64 {
        got.iter()
            .zip(want)
            .fold(err, |e, (g, w)| nan_max(e, (*g - *w).abs()))
    }

    /// The imaginary-time derivative of an exponential is exact in the interior
    /// of the Matsubara axis.
    #[test]
    fn deriv1_matsubara_of_exponential() {
        // A.mat(n) = e^{eps tau_n}: dA = c / (-hv) patterns of the BDF;
        // check the interior consistency: d/dtau e^{eps tau} = eps e^{eps tau}
        let (ntau, eps, beta) = (40usize, 0.3, 8.0);
        let dtau = beta / ntau as f64;
        let c = Contour::new(4, ntau as i64, 1, 1, 1.0, beta);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        for n in 0..=(ntau as i64) {
            a.set_mat(n, 0, 0, Complex::new((eps * n as f64 * dtau).exp(), 0.0));
        }
        let integ = Integrator::new(2);
        deriv1_matsubara(&mut da, &a, &integ, beta);
        // the formula divides by -hv (contour orientation): the result
        // is -(d/dtau) of the stored values
        for n in 5..=(ntau as i64 - 5) {
            let want = a.get_mat(n, 0, 0).scale(-eps);
            let got = da.get_mat(n, 0, 0);
            assert!((got - want).abs() < 2e-4, "n={n}: {got} vs {want}");
        }
    }

    /// The left derivative of an oscillating retarded function equals `eps`
    /// times the function, in every column of an interior row.
    #[test]
    fn deriv1_element_ret_of_oscillation() {
        // ret(i, j) = e^{-i eps (t_i - t_j)}: i d/dt_1 A = eps A
        let (nt, eps, dt) = (30usize, 0.5, 0.1);
        let a = oscillating_green(nt, 8, eps, dt, 4.0);
        let mut da = a.clone();
        let integ = Integrator::new(3);
        // every column of an interior row: with i >= k + 1 the start-up
        // weights are not used, and the columns next to the diagonal read
        // the hermitian-conjugate partner (here `a` itself)
        let i = 20i64;
        for j in 0..=i {
            deriv1_element(i, j, &mut da, &a, None, &integ, dt);
        }
        for j in 0..=i {
            let want = a.get_ret(i, j, 0, 0).scale(eps);
            let got = da.get_ret(i, j, 0, 0);
            assert!((got - want).abs() < 5e-5, "j={j}: {got} vs {want}");
        }
    }

    /// Left and right derivatives of matrix polynomials are exact for the
    /// orders 1 to 5, with and without the explicit partner.
    #[test]
    fn polynomial_exactness() {
        let ic = Complex::new(0.0, 1.0);
        for k in 1..=5i64 {
            for nel in [1usize, 4] {
                let dims = if nel == 1 { (1, 1) } else { (2, 2) };
                // grid: nt = 2k+4 and ntau = 2k+3 intervals
                let (nt, ntau) = (2 * k + 4, 2 * k + 3);
                let (h, beta) = (0.1f64, 0.7f64);
                let hv = beta / ntau as f64;
                let c = Contour::new(nt, ntau, dims.0, dims.1, nt as f64 * h, beta);
                let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                let mut acc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                let fr = Poly2::new(k as usize, nel, 0x1234 + k as u64);
                let fl = Poly2::new(k as usize, nel, 0x2345 + k as u64);
                let fx = Poly2::new(k as usize + 1, nel, 0x4567 + k as u64);
                fill_from_polynomials(&mut a, &mut acc, h, &fr, &fl, &fx, hv);

                // left derivative of every ret/less element and of the
                // Matsubara component
                let integ = Integrator::new(k);
                let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                for i in 0..=nt {
                    for j in 0..=nt {
                        deriv1_element(i, j, &mut da, &a, Some(&acc), &integ, h);
                    }
                }
                deriv1_matsubara(&mut da, &a, &integ, beta);
                let mut err = 0.0f64;
                for i in 0..=nt {
                    for j in 0..=i {
                        let want = fr
                            .deriv_t(i as f64 * h, j as f64 * h)
                            .iter()
                            .map(|z| ic * *z)
                            .collect::<Vec<_>>();
                        err = max_block_error(err, da.ret_raw_block(i, j), &want);
                    }
                    for j in i..=nt {
                        let want = fl
                            .deriv_t(i as f64 * h, j as f64 * h)
                            .iter()
                            .map(|z| ic * *z)
                            .collect::<Vec<_>>();
                        err = max_block_error(err, da.less_raw_block(i, j), &want);
                    }
                }
                for m in 0..=ntau {
                    // identity: dA.mat + Dx1 == 0  =>  dA.mat = -Dx1
                    let want: Vec<Complex> =
                        fx.deriv_t(m as f64 * hv, 0.0).iter().map(|z| -*z).collect();
                    err = max_block_error(err, da.mat_raw_block(m), &want);
                }
                assert!(err <= 1e-10, "k={k} nel={nel} left err={err}");

                // right derivative of every ret/less element
                let mut db = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                for i in 0..=nt {
                    for j in 0..=nt {
                        deriv2_element(i, j, &mut db, &a, Some(&acc), &integ, h);
                    }
                }
                let mut err = 0.0f64;
                for i in 0..=nt {
                    for j in 0..=i {
                        let want = fr
                            .deriv_s(i as f64 * h, j as f64 * h)
                            .iter()
                            .map(|z| -(ic * *z))
                            .collect::<Vec<_>>();
                        err = max_block_error(err, db.ret_raw_block(i, j), &want);
                    }
                    for j in i..=nt {
                        let want = fl
                            .deriv_s(i as f64 * h, j as f64 * h)
                            .iter()
                            .map(|z| -(ic * *z))
                            .collect::<Vec<_>>();
                        err = max_block_error(err, db.less_raw_block(i, j), &want);
                    }
                }
                assert!(err <= 1e-10, "k={k} nel={nel} right err={err}");
            }
        }
    }

    /// For a free Green's function the left derivative is `(H - mu) G` and the
    /// right derivative `G (H - mu)`, for fermions and bosons.
    #[test]
    fn hermitian_gf_left_and_right_derivatives() {
        // grid: nt = 39 and ntau = 29 intervals
        let (nt, ntau) = (39i64, 29i64);
        let (beta, h, mu) = (2.0f64, 0.01f64, 0.1f64);
        let mut hm = DenseMat::zeros(2);
        hm.set(0, 0, Complex::new(-0.4, 0.0));
        hm.set(1, 1, Complex::new(0.6, 0.0));
        hm.set(0, 1, Complex::new(0.0, 0.3));
        hm.set(1, 0, Complex::new(0.0, -0.3));
        let ident = DenseMat::identity(2);
        for sign in [Sign::Fermi, Sign::Bose] {
            let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, beta);
            let mut g = ContourGreen::new(&c, sign, Complex::ZERO);
            // H + 2I for bosons
            let mut h_use = hm.clone();
            if sign == Sign::Bose {
                h_use.axpy(2.0, &ident);
            }
            from_ham(&mut g, mu, &h_use, beta, h);
            // Hs = H - mu I (+ 2I for bosons)
            let mut hs = hm.clone();
            if sign == Sign::Bose {
                hs.axpy(2.0, &ident);
            }
            let mut hs2 = hs.clone();
            hs2.axpy(-mu, &ident);
            let k = 5;
            let integ = Integrator::new(k);
            let mut da = ContourGreen::new(&c, sign, Complex::ZERO);
            let mut db = ContourGreen::new(&c, sign, Complex::ZERO);
            for i in 0..=nt {
                for j in 0..=nt {
                    deriv1_element(i, j, &mut da, &g, None, &integ, h);
                    deriv2_element(i, j, &mut db, &g, None, &integ, h);
                }
            }
            let mut err = 0.0f64;
            for i in 0..=nt {
                for j in 0..=i {
                    let gr = DenseMat::from_vec(2, 2, g.ret_raw_block(i, j).to_vec());
                    let want_l = hs2.mat_mul(&gr);
                    let want_r = gr.mat_mul(&hs2);
                    let dr = DenseMat::from_vec(2, 2, da.ret_raw_block(i, j).to_vec());
                    let drr = DenseMat::from_vec(2, 2, db.ret_raw_block(i, j).to_vec());
                    for q in 0..4 {
                        err = nan_max(err, (flat_element(&dr, q) - flat_element(&want_l, q)).abs());
                        err = nan_max(
                            err,
                            (flat_element(&drr, q) - flat_element(&want_r, q)).abs(),
                        );
                    }
                }
                for j in i..=nt {
                    let gl = DenseMat::from_vec(2, 2, g.less_raw_block(i, j).to_vec());
                    let want_ll = hs2.mat_mul(&gl);
                    let want_lr = gl.mat_mul(&hs2);
                    let dl = DenseMat::from_vec(2, 2, da.less_raw_block(i, j).to_vec());
                    let dlr = DenseMat::from_vec(2, 2, db.less_raw_block(i, j).to_vec());
                    for q in 0..4 {
                        err = nan_max(
                            err,
                            (flat_element(&dl, q) - flat_element(&want_ll, q)).abs(),
                        );
                        err = nan_max(
                            err,
                            (flat_element(&dlr, q) - flat_element(&want_lr, q)).abs(),
                        );
                    }
                }
            }
            assert!(err <= 1e-8, "sign={:?} err={err}", sign);
        }
    }

    /// For a free Green's function the left derivative of the left-mixing
    /// component is `(H - mu) G` and its imaginary time derivative
    /// `G (H - mu)`, for fermions and bosons.
    #[test]
    fn hermitian_gf_lmix_derivatives() {
        // grid: nt = 39 and ntau = 200 intervals; the imaginary time step
        // resolves the fast-growing bosonic component
        let (nt, ntau) = (39i64, 200i64);
        let (beta, h, mu) = (2.0f64, 0.005f64, 0.1f64);
        let mut hm = DenseMat::zeros(2);
        hm.set(0, 0, Complex::new(-0.4, 0.0));
        hm.set(1, 1, Complex::new(0.6, 0.0));
        hm.set(0, 1, Complex::new(0.0, 0.3));
        hm.set(1, 0, Complex::new(0.0, -0.3));
        let ident = DenseMat::identity(2);
        for sign in [Sign::Fermi, Sign::Bose] {
            let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, beta);
            let mut g = ContourGreen::new(&c, sign, Complex::ZERO);
            // H + 2I for bosons
            let mut h_use = hm.clone();
            if sign == Sign::Bose {
                h_use.axpy(2.0, &ident);
            }
            from_ham(&mut g, mu, &h_use, beta, h);
            // Hs = H - mu I (+ 2I for bosons)
            let mut hs2 = h_use.clone();
            hs2.axpy(-mu, &ident);
            let integ = Integrator::new(5);
            let mut da = ContourGreen::new(&c, sign, Complex::ZERO);
            let mut db = ContourGreen::new(&c, sign, Complex::ZERO);
            let mut err = 0.0f64;
            for i in 0..=nt {
                deriv1_lmix(i, &mut da, &g, &integ, h);
                deriv2_lmix(i, &mut db, &g, &integ, beta);
                for m in 0..=ntau {
                    let gl = DenseMat::from_vec(2, 2, g.lmix_raw_block(i, m).to_vec());
                    let want_l = hs2.mat_mul(&gl);
                    let want_r = gl.mat_mul(&hs2);
                    let dl = DenseMat::from_vec(2, 2, da.lmix_raw_block(i, m).to_vec());
                    let dr = DenseMat::from_vec(2, 2, db.lmix_raw_block(i, m).to_vec());
                    for q in 0..4 {
                        err = nan_max(err, (flat_element(&dl, q) - flat_element(&want_l, q)).abs());
                        err = nan_max(err, (flat_element(&dr, q) - flat_element(&want_r, q)).abs());
                    }
                }
            }
            assert!(err <= 1e-8, "sign={:?} err={err}", sign);
        }
    }

    /// `deriv1_element`/`deriv2_element` write only the ret row and the
    /// less column of their time step `i`: every other block keeps the
    /// sentinel value.
    #[test]
    fn deriv_writes_only_its_row() {
        let (nt, ntau) = (9i64, 8i64);
        let h = 0.1f64;
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, 1.0);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut acc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // a degree-4 polynomial with tau = 0.1 * (m + 1)
        let fm = Poly2::new(4, 4, 0x9999);
        let fr = Poly2::new(4, 4, 0xAAAA);
        let fl = Poly2::new(4, 4, 0xBBBB);
        for i in 0..=nt {
            for j in 0..=i {
                a.ret_raw_block_mut(i, j)
                    .copy_from_slice(&fr.eval(i as f64 * h, j as f64 * h));
                acc.ret_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&fr.eval(j as f64 * h, i as f64 * h)));
            }
            for j in i..=nt {
                a.less_raw_block_mut(i, j)
                    .copy_from_slice(&fl.eval(i as f64 * h, j as f64 * h));
                acc.less_raw_block_mut(i, j)
                    .copy_from_slice(&negative_adjoint(&fl.eval(j as f64 * h, i as f64 * h)));
            }
        }
        for i in 0..=nt {
            for m in 0..=ntau {
                let v = fm.eval(i as f64 * h, 0.1 * (m + 1) as f64);
                a.lmix_raw_block_mut(i, m).copy_from_slice(&v);
                acc.lmix_raw_block_mut(i, m).copy_from_slice(&v);
            }
        }
        for m in 0..=ntau {
            let v = fm.eval(0.1 * (m + 1) as f64, 0.0);
            a.mat_raw_block_mut(m).copy_from_slice(&v);
            acc.mat_raw_block_mut(m).copy_from_slice(&v);
        }

        let integ = Integrator::new(3);
        let sentinel = Complex::new(3.0, -1.0);
        for tstp in [1i64, 3, 6] {
            let mut da = ContourGreen::new(&c, Sign::Fermi, sentinel);
            let mut db = ContourGreen::new(&c, Sign::Fermi, sentinel);
            for j in 0..=nt {
                deriv1_element(tstp, j, &mut da, &a, Some(&acc), &integ, h);
                deriv2_element(tstp, j, &mut db, &a, Some(&acc), &integ, h);
            }
            // every block of the target row and column was written
            for d in [&da, &db] {
                for j in 0..=tstp {
                    assert!(
                        d.ret_raw_block(tstp, j).iter().all(|z| *z != sentinel),
                        "ret ({tstp}, {j})"
                    );
                }
                for j in tstp..=nt {
                    assert!(
                        d.less_raw_block(tstp, j).iter().all(|z| *z != sentinel),
                        "less ({tstp}, {j})"
                    );
                }
            }
            // everything else keeps the sentinel
            for d in [&da, &db] {
                for i in 0..=nt {
                    if i != tstp {
                        for j in 0..=i {
                            assert!(d.ret_raw_block(i, j).iter().all(|z| *z == sentinel));
                        }
                        for j in i..=nt {
                            assert!(d.less_raw_block(i, j).iter().all(|z| *z == sentinel));
                        }
                    }
                    for m in 0..=ntau {
                        assert!(d.lmix_raw_block(i, m).iter().all(|z| *z == sentinel));
                    }
                }
                assert!(d.mat.raw().iter().all(|z| *z == sentinel));
            }
        }
    }

    /// `deriv1_lmix`/`deriv2_lmix` write only the left-mixing row `tstp`:
    /// every other block keeps the sentinel value.
    #[test]
    fn deriv_lmix_writes_only_its_row() {
        let (nt, ntau) = (9i64, 8i64);
        let h = 0.1f64;
        let (beta, hv) = (0.8f64, 0.1f64);
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, beta);
        let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let fm = Poly2::new(4, 4, 0xCCCC);
        fill_lmix_from_polynomial(&mut a, h, &fm, hv);

        let integ = Integrator::new(3);
        let sentinel = Complex::new(3.0, -1.0);
        for tstp in [0i64, 1, 3, 6] {
            let mut da = ContourGreen::new(&c, Sign::Fermi, sentinel);
            let mut db = ContourGreen::new(&c, Sign::Fermi, sentinel);
            deriv1_lmix(tstp, &mut da, &a, &integ, h);
            deriv2_lmix(tstp, &mut db, &a, &integ, beta);
            // every block of the target row was written
            for d in [&da, &db] {
                for m in 0..=ntau {
                    assert!(
                        d.lmix_raw_block(tstp, m).iter().all(|z| *z != sentinel),
                        "lmix ({tstp}, {m})"
                    );
                }
            }
            // everything else keeps the sentinel
            for d in [&da, &db] {
                for i in 0..=nt {
                    if i != tstp {
                        for m in 0..=ntau {
                            assert!(d.lmix_raw_block(i, m).iter().all(|z| *z == sentinel));
                        }
                    }
                    for j in 0..=i {
                        assert!(d.ret_raw_block(i, j).iter().all(|z| *z == sentinel));
                    }
                    for j in i..=nt {
                        assert!(d.less_raw_block(i, j).iter().all(|z| *z == sentinel));
                    }
                }
                assert!(d.mat.raw().iter().all(|z| *z == sentinel));
            }
        }
    }

    /// A Matsubara grid shorter than `2k + 1` intervals is rejected.
    #[test]
    #[should_panic(expected = "ntau >= 2k+1")]
    fn rejects_matsubara_grid_below_2k_plus_1() {
        // ntau = 2k: one interval short of the minimum 2k+1
        let k = 3i64;
        let integ = Integrator::new(k);
        let c = Contour::new(k + 1, 2 * k, 1, 1, 1.0, 1.0);
        let a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv1_matsubara(&mut da, &a, &integ, 1.0);
    }

    /// A negative time step is rejected.
    #[test]
    #[should_panic(expected = "contains(&i)")]
    fn rejects_negative_tstp() {
        let c = Contour::new(5, 5, 1, 1, 1.0, 1.0);
        let a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let acc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut o = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv1_element(-1, 0, &mut o, &a, Some(&acc), &Integrator::new(2), 0.1);
    }

    /// A grid without the time steps `0, ..., k` is rejected.
    #[test]
    #[should_panic(expected = "needs the time steps 0..=k")]
    fn rejects_lmix_grid_below_k() {
        // nt = k: one time step short of the minimum k + 1
        let k = 3i64;
        let c = Contour::new(k, 2 * k, 1, 1, 1.0, 1.0);
        let a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut o = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv1_lmix(k, &mut o, &a, &Integrator::new(k), 0.1);
    }

    /// A negative time step is rejected by the left-mixing derivatives.
    #[test]
    #[should_panic(expected = "deriv2_lmix: 0 <= tstp <= nt")]
    fn rejects_negative_tstp_lmix() {
        let c = Contour::new(5, 5, 1, 1, 1.0, 1.0);
        let a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut o = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        deriv2_lmix(-1, &mut o, &a, &Integrator::new(2), 1.0);
    }

    /// The imaginary-time derivative is exact on the smallest allowed Matsubara
    /// grid, `ntau = 2k + 1`.
    #[test]
    fn matsubara_grid_lower_bound() {
        for k in 1..=5i64 {
            let integ = Integrator::new(k);
            // minimal valid grid: ntau = 2k+1 intervals (2k+2 points)
            let c = Contour::new(k + 1, 2 * k + 1, 1, 1, 1.0, 1.0);
            let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            for m in 0..=c.ntau {
                a.set_mat(m, 0, 0, Complex::new((m + 1) as f64 * (m + 1) as f64, 0.0));
            }
            let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            deriv1_matsubara(&mut da, &a, &integ, 1.0);
            // -d/dtau of (m + 1)^2 on the grid tau_m = m / (2k + 1)
            for m in 0..=c.ntau {
                let want = Complex::new(-2.0 * (m + 1) as f64 * (2 * k + 1) as f64, 0.0);
                assert!(
                    (da.get_mat(m, 0, 0) - want).abs() < 1e-9,
                    "k={k} m={m}: {} vs {want}",
                    da.get_mat(m, 0, 0)
                );
            }
        }
    }

    /// Left and right derivatives of the left-mixing component are exact
    /// on matrix polynomials for the orders 1 to 5, for square and
    /// non-square blocks.
    #[test]
    fn lmix_polynomial_exactness() {
        let ic = Complex::new(0.0, 1.0);
        for k in 1..=5i64 {
            for nel in [1usize, 4, 2] {
                let dims = match nel {
                    1 => (1, 1),
                    4 => (2, 2),
                    _ => (1, 2),
                };
                // grid: nt = 2k+4 and ntau = 2k+3 intervals
                let (nt, ntau) = (2 * k + 4, 2 * k + 3);
                let (h, beta) = (0.1f64, 0.7f64);
                let hv = beta / ntau as f64;
                let c = Contour::new(nt, ntau, dims.0, dims.1, nt as f64 * h, beta);
                let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                let fm = Poly2::new(k as usize, nel, 0x5678 + k as u64);
                fill_lmix_from_polynomial(&mut a, h, &fm, hv);

                let integ = Integrator::new(k);
                let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                let mut db = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
                for i in 0..=nt {
                    deriv1_lmix(i, &mut da, &a, &integ, h);
                    deriv2_lmix(i, &mut db, &a, &integ, beta);
                }
                let mut err = 0.0f64;
                for i in 0..=nt {
                    for m in 0..=ntau {
                        let want = fm
                            .deriv_t(i as f64 * h, m as f64 * hv)
                            .iter()
                            .map(|z| ic * *z)
                            .collect::<Vec<_>>();
                        err = max_block_error(err, da.lmix_raw_block(i, m), &want);
                        let want = fm.deriv_s(i as f64 * h, m as f64 * hv);
                        err = max_block_error(err, db.lmix_raw_block(i, m), &want);
                    }
                }
                assert!(err <= 1e-10, "k={k} nel={nel} lmix err={err}");
            }
        }
    }

    /// The derivatives are exact on the smallest allowed grid,
    /// `nt = k + 1` and `ntau = k`.
    #[test]
    fn lmix_grid_lower_bound() {
        for k in 1..=5i64 {
            let integ = Integrator::new(k);
            let c = Contour::new(k + 1, k, 1, 1, 1.0, 1.0);
            let mut a = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            let fm = Poly2::new(k as usize, 1, 0x7777 + k as u64);
            fill_lmix_from_polynomial(&mut a, 0.1, &fm, 1.0 / k as f64);
            let mut da = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            let mut db = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            deriv1_lmix(k + 1, &mut da, &a, &integ, 0.1);
            deriv2_lmix(k + 1, &mut db, &a, &integ, 1.0);
            let (t, s) = ((k + 1) as f64 * 0.1, 1.0);
            let want = Complex::new(0.0, 1.0) * fm.deriv_t(t, s)[0];
            assert!((da.get_lmix(k + 1, k, 0, 0) - want).abs() < 1e-10);
            assert!((db.get_lmix(k + 1, k, 0, 0) - fm.deriv_s(t, s)[0]).abs() < 1e-10);
        }
    }
}
