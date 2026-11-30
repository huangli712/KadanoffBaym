//
// Project : SuDi (苏堤)
// File    : src/convolution/response.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : response convolution
//

//!
//! *Remarks* : *Response Convolution*
//!
//! The response of an observable to a perturbation `f(t)` reads
//!
//! ```math
//! \begin{equation}
//! c(t) = \int_{\mathcal{C}} d\bar{t}~W(t,\bar{t}) f(\bar{t}),
//! \end{equation}
//! ```
//!
//! where `W` is a hermitian response function. Only the selected matrix
//! elements ``W_{a_1 a_2}`` and ``f_{b_1 b_2}`` enter the integral, so that
//! the result is a scalar. At the real time axis (time step ``n``), it is
//! evaluated by
//!
//! ```math
//! \begin{equation}
//! c_n = h \sum_{j} \Omega^{(k)}_{n-1,j-1} W^{R}(t_n,t_j) f(t_j)
//!     - i \delta\tau \sum_{m} \Omega^{(k)}_{N_{\tau},m-1}
//!       W^{\rceil}(t_n,\tau_m) f(0^-).
//! \end{equation}
//! ```
//!
//! At the Matsubara axis, it is
//!
//! ```math
//! \begin{equation}
//! c_0 = \delta\tau \sum_{m} \Omega^{(k)}_{N_{\tau},m-1} W^{M}(\tau_m) f(0^-).
//! \end{equation}
//! ```
//!
//! Here ``\Omega^{(k)}`` are the Gregory weights, and ``N_{\tau} + 1`` is the
//! number of imaginary time points. If ``n - 1 < k``, the Gregory weights
//! need the values at the time steps ``1, \cdots, k + 1``. The missing
//! elements ``W^{R}(t_n,t_j)`` (``j > n``) are reconstructed by the hermitian
//! relation ``W^{R}(t_n,t_j) = -[W^{R}(t_j,t_n)]^{\dagger}``. Thus, the `𝒻`
//! version is restricted to `n = 0` or `n - 1 ≥ k`.
//!

use crate::complex::Complex;
use crate::types::{ContourGreen, TimeFunction};
use crate::weights::Integrator;

use crate::types::MATSUBARA;

use crate::convolution::check::check_response;

/// Evaluate `sum_i Omega_{n0, i} g(i)`, the integral of `g` from 0 to
/// `n0` in units of the grid spacing.
fn response_integrate(n0: i64, integ: &Integrator, g: impl Fn(i64) -> Complex) -> Complex {
    let mut res = Complex::ZERO;
    if n0 > 0 {
        let n1 = n0.max(integ.k);
        for i in 0..=n1 {
            res += Complex::new(integ.giw.at(n0 as usize, i as usize), 0.0) * g(i);
        }
    }
    res
}

/// Calculate the response `c(t) = Int_C W(t,t') f(t')` at time step
/// `tstp` for the matrix elements `W[a1,a2]` and `f[b1,b2]`. Indices are
/// 0-based.
///
/// `w` is the response function `W`, `integ` the integrator (its order `k` is
/// the quadrature order), `beta` the inverse temperature and `h` the real time
/// step.
#[allow(clippy::too_many_arguments)]
pub fn response_convolution(
    tstp: i64,
    w: &ContourGreen,
    a1: usize,
    a2: usize,
    f: &TimeFunction,
    b1: usize,
    b2: usize,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> Complex {
    check_response(
        w,
        a1 as i64 + 1,
        a2 as i64 + 1,
        f,
        b1 as i64 + 1,
        b2 as i64 + 1,
        integ,
    );
    assert!((MATSUBARA..=(w.nt as i64)).contains(&tstp));
    assert!(f.nt as i64 >= tstp);
    if 1 <= tstp && tstp <= integ.k {
        assert!(w.nt as i64 > integ.k);
        assert!(f.nt as i64 > integ.k);
    }
    assert!(beta > 0.0);
    assert!(h > 0.0);
    let ntau = w.ntau as i64;
    let dtau = beta / ntau as f64;
    let f0 = f.get(MATSUBARA, b1, b2);
    if tstp == MATSUBARA {
        let res = response_integrate(ntau, integ, |i| w.mat.block(i as usize)[a1 * w.size2 + a2]);
        return res * f0 * Complex::new(dtau, 0.0);
    }
    let res = response_integrate(ntau, integ, |i| {
        w.lmix.raw_block_at(tstp, i)[a1 * w.size2 + a2]
    });
    let mut c = res * f0 * Complex::new(0.0, -dtau);
    let g = |i: i64| -> Complex {
        if i <= tstp {
            let wv = w.ret.raw_block_at(tstp, i)[a1 * w.size2 + a2];
            wv * f.get(i, b1, b2)
        } else {
            assert!(i <= w.nt as i64);
            let wv = w.ret.raw_block_at(i, tstp)[a2 * w.size2 + a1];
            -wv.conj() * f.get(i, b1, b2)
        }
    };
    c += response_integrate(tstp, integ, g) * Complex::new(h, 0.0);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::{Contour, Sign};

    /// The response to a constant perturbation matches the exact value.
    #[test]
    fn constant_response_exact() {
        // W = 1 (all components), f = 1: c(t_n) = t_n + (-i)(beta) and
        // c_0 = beta
        let nt = 6;
        let ntau = 20;
        let (beta, h) = (2.0, 0.1);
        let c = Contour::new(nt, ntau, 1, 1, 1.0, beta);
        let mut w = ContourGreen::new(&c, Sign::Bose, Complex::ZERO);
        for m in 0..=ntau {
            w.set_mat(m, 0, 0, Complex::ONE);
            for n in 0..=nt {
                w.set_lmix(n, m, 0, 0, Complex::ONE);
            }
        }
        for n in 0..=nt {
            for j in 0..=n {
                w.set_ret(n, j, 0, 0, Complex::ONE);
            }
        }
        let mut f = TimeFunction::new(nt as usize, 1, 1, Complex::ZERO);
        for t in -1..=nt {
            f.set(t, 0, 0, Complex::ONE);
        }
        let integ = Integrator::new(3);
        // Matsubara branch: beta
        let c0 = response_convolution(MATSUBARA, &w, 0, 0, &f, 0, 0, &integ, beta, h);
        assert!((c0 - Complex::new(beta, 0.0)).abs() < 1e-12, "{c0}");
        // real branch (n > k): t_n - i beta
        let cr = response_convolution(5, &w, 0, 0, &f, 0, 0, &integ, beta, h);
        let want = Complex::new(5.0 * h, -beta);
        assert!((cr - want).abs() < 1e-12, "{cr} vs {want}");

        // start-up rows n <= k: W^R = i is consistent with the hermitian
        // reconstruction W(t_n, t_j) = -[W(t_j, t_n)]^dagger of the
        // missing elements, so the closed form i (t_n - beta) holds
        // for every n
        let mut w2 = ContourGreen::new(&c, Sign::Bose, Complex::ZERO);
        for m in 0..=ntau {
            w2.set_mat(m, 0, 0, Complex::ONE);
            for n in 0..=nt {
                w2.set_lmix(n, m, 0, 0, Complex::ONE);
            }
        }
        for n in 0..=nt {
            for j in 0..=n {
                w2.set_ret(n, j, 0, 0, Complex::I);
            }
        }
        for n in 1..=nt {
            let cn = response_convolution(n, &w2, 0, 0, &f, 0, 0, &integ, beta, h);
            let want = Complex::new(0.0, n as f64 * h - beta);
            assert!((cn - want).abs() < 1e-12, "n={n}: {cn} vs {want}");
        }
    }
}
