//
// Project : SuDi (苏堤)
// File    : src/vie2/full.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Volterra integral equation of the second kind: the drivers
//           (the full contour and the single time step)
//

//!
//! The VIE2 reads `[1 + F] * G = Q` with the hermitian conjugate
//! partner `Fcc` of the kernel. The (unrepresentable) alias checks are
//! omitted; Rust ownership makes them impossible.
//!
//! *Remarks* : *Volterra Integral Equation*
//!
//! The Volterra integral equation of the second kind (VIE2) reads
//!
//! ```math
//! \begin{equation}
//! [1 + F] * G = Q, \quad F^{cc}(t,t') = F(t',t)^{\dagger},
//! \end{equation}
//! ```
//!
//! where `*` denotes the convolution along the Kadanoff-Baym contour. The
//! functions `G` and `Q` are hermitian, so the equation is equivalent to
//! ``G + G * F^{cc} = Q``. Note that ``F^{cc}`` is the hermitian conjugate
//! partner of ``F``, not its element-wise complex conjugate. The equation
//! is solved in three steps:
//!
//! 1. Matsubara component, `vie2_mat`.
//!
//! 2. Start-up of the real time components at the first `k + 1` time steps,
//!    `vie2_start`.
//!
//! 3. Time stepping of the real time components, `vie2_timestep`.
//!
//! **Matsubara component**: Two methods are supported.
//!
//! * `MatsubaraMethod::Fixpoint`: start from the frequency-domain solution
//!   (`pcf = 5`), then apply the preconditioned residual corrections
//!   ``R = F*G + G - Q``, ``G \to G - P^{-1}R`` for `nfixpoint` (default 6)
//!   times.
//!
//! * `MatsubaraMethod::Cg`: start from the frequency-domain solution
//!   (`pcf = 3`), then apply the Fletcher-Reeves conjugate gradient method
//!   to the hermitian operator ``A(X) = X + [F*X + X*F^{cc}]/2``. The inner
//!   product is ``\langle X,Y \rangle = \sum_r w_r \sum_{ab}``
//!   ``\mathrm{Re}[(X^{\dagger}_r Y_r)_{ab}]``, where ``w_r`` are the Gregory
//!   end weights.
//!
//! The method `MatsubaraMethod::Fourier` solves the equation in the frequency
//! domain with `pcf = 20` oversampling copies, `Fcc` is not used.
//!
//! **Real time components**: In the following, the time indices `n`, `j`,
//! `l`, `m` are 0-based, i.e., ``t_n = nh`` with `n = 0, 1, ⋯`. Let
//! ``I_{jnl}`` be the polynomial integration weights, ``\Omega_{nl}`` the
//! Gregory weights, and ``\omega_l`` the Gregory end weights.
//!
//! **Retarded component**: In the start-up procedure, for each
//!   `j = 0, ⋯, k - 1`, the unknowns ``G^{R}(n,j)`` with `n = j + 1, ⋯, k`
//!   satisfy
//!
//! ```math
//! \begin{equation}
//! G^{R}(n,j) + h\sum^{k}_{l=0} I_{jnl} F^{R}(n,l) G^{R}(l,j) = Q^{R}(n,j).
//! \end{equation}
//! ```
//!
//! In the time stepping procedure, the right action equation
//! ``G^{R} + G^{R} * F^{cc,R} = Q^{R}`` is solved by marching backward
//! in ``t'``. Hence the kernel of the retarded component is ``F^{cc}``.
//!
//! **Left-mixing component**: For each ``\tau``,
//!
//! ```math
//! \begin{equation}
//! G^{\rceil}(n,\tau) + h\sum_{j} \Omega_{nj} F^{R}(n,j) G^{\rceil}(j,\tau)
//!     = Q^{\rceil}(n,\tau) - [F^{\rceil} \star G^{M}](n,\tau).
//! \end{equation}
//! ```
//!
//! **Lesser component**: The source term is
//! ``-[F^{\rceil} \star G^{\lceil} + F^{<} * G^{A}](j,n)``, while the term
//! ``F^{R} * G^{<}`` belongs to the linear system, which is solved by
//! marching forward in `j`.
//!
//! The order of the components is fixed: retarded, left-mixing, and then
//! lesser.
//!

use crate::base::MatsubaraMethod;
use crate::types::ContourGreen;
use crate::weights::Integrator;

use crate::types::MATSUBARA;

use crate::vie2::workspace::Vie2Workspace;

use crate::vie2::check::{check_vie2, check_vie2_order};
use crate::vie2::start::vie2_bootstrap;
use crate::vie2::timestep::{vie2_timestep_less_ws, vie2_timestep_lmix_ws, vie2_timestep_ret_ws};
use crate::vie2::{vie2_mat, vie2_start};

/// Solve the VIE2 `[1 + F] * G = Q` for all the components of `g`:
/// Matsubara, start-up, and then all the remaining real time steps.
///
/// `f` is the kernel `F`, `fcc` the hermitian conjugate partner of `f`, `q` the
/// source term `Q`, `integ` the integrator (its order `k` is the solver order),
/// `beta` the inverse temperature, `h` the real time step and `method` the
/// Matsubara solver.
#[allow(clippy::too_many_arguments)]
pub fn vie2(
    g: &mut ContourGreen,
    f: &ContourGreen,
    fcc: &ContourGreen,
    q: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
    method: MatsubaraMethod,
) {
    let k = integ.k;
    vie2_mat(g, f, fcc, q, beta, integ, method, 6, 40, 1e-12);
    vie2_start(g, f, fcc, q, k, beta, h);
    let mut vws = Vie2Workspace::new(k, g.size1, g.ntau);
    for tstp in (k + 1)..=(g.nt as i64) {
        vie2_timestep_ws(tstp, g, f, fcc, q, integ, beta, h, &mut vws);
    }
}

/// Solve the VIE2 at the time step `tstp`:
///
/// * `MATSUBARA` -> the Matsubara component (`vie2_mat`)
/// * `0` -> the zeroth order start-up at `t = 0`
/// * `1 <= tstp <= k` -> the start-up of order `tstp`, i.e. the time
///   steps `0, .., tstp` are (re)calculated
/// * `tstp >= k + 1` -> the time stepping; the previous time steps must
///   be known
///
/// `g` is the Green's function solved for, `f` the kernel `F`, `fcc` the
/// hermitian conjugate partner of `f`, `q` the source term `Q`, `integ` the
/// integrator (its order `k` is the solver order), `beta` the inverse
/// temperature, `h` the real time step and `method` the Matsubara solver.
#[allow(clippy::too_many_arguments)]
pub fn vie2_timestep(
    tstp: i64,
    g: &mut ContourGreen,
    f: &ContourGreen,
    fcc: &ContourGreen,
    q: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
    method: MatsubaraMethod,
) {
    check_vie2(g, f, fcc, q);
    check_vie2_order(integ);
    assert!(
        MATSUBARA <= tstp && tstp <= g.nt as i64,
        "time step {tstp} out of range"
    );
    assert!(beta > 0.0, "beta must be positive");
    assert!(h > 0.0, "h must be positive");
    let k = integ.k;

    if tstp == MATSUBARA {
        vie2_mat(g, f, fcc, q, beta, integ, method, 6, 40, 1e-12);
    } else if tstp == 0 {
        vie2_bootstrap(g, f, q, beta);
    } else if tstp <= k {
        vie2_start(g, f, fcc, q, tstp, beta, h);
    } else {
        let mut ws = Vie2Workspace::new(integ.k, g.size1, g.ntau);
        vie2_timestep_ws(tstp, g, f, fcc, q, integ, beta, h, &mut ws);
    }
}

/// Workspace-reusing VIE2 time stepping (the `tstp > k` branch of
/// `vie2_timestep`): pass one `Vie2Workspace` built before the
/// time-step loop. Reuse is valid while the kernel `f`/`fcc` pair is
/// unchanged (the lesser-path convolution cache assumes it).
///
/// `g` is the Green's function solved for, `q` the source term `Q`, `integ` the
/// integrator (its order `k` is the solver order), `beta` the inverse
/// temperature, `h` the real time step and `ws` the workspace.
#[allow(clippy::too_many_arguments)]
pub fn vie2_timestep_ws(
    tstp: i64,
    g: &mut ContourGreen,
    f: &ContourGreen,
    fcc: &ContourGreen,
    q: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
    ws: &mut Vie2Workspace,
) {
    // the retarded component is solved from the right action equation,
    // so F and Fcc are exchanged
    vie2_timestep_ret_ws(tstp, g, fcc, f, q, h, integ, ws);
    vie2_timestep_lmix_ws(tstp, g, f, fcc, q, beta, h, integ, ws);
    vie2_timestep_less_ws(tstp, g, f, fcc, q, beta, h, integ, ws);
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::complex::Complex;
    use crate::linalg::DenseMat;
    use crate::types::{Contour, Sign, TimeFunction};
    use crate::weights::Integrator;

    use crate::convolution::convolution_ab;
    use crate::dyson::dyson;
    use crate::equilibrium::from_ham;

    use crate::vie2::Vie2SingularWorkspace;

    use crate::vie2::vie2_timestep_singular;
    use crate::vie2::{vie2_timestep_less, vie2_timestep_lmix, vie2_timestep_ret};

    /// `f64::max` that lets a NaN operand win (an error made of NaN fails).
    fn nan_max(a: f64, b: f64) -> f64 {
        if b.is_nan() || b > a { b } else { a }
    }

    /// A contour with 2 x 2 blocks, a constant Hamiltonian as a time function
    /// and as a matrix, and a self-energy.
    fn contour_hamiltonian_sigma(
        nt: usize,
        ntau: usize,
    ) -> (Contour, TimeFunction, DenseMat, ContourGreen) {
        let (beta, hstep, _mu) = (4.0f64, 0.05, 0.0);
        let c = Contour::new(nt as i64, ntau as i64, 2, 2, hstep * nt as f64, beta);
        let mut h = TimeFunction::new(nt, 2, 2, Complex::ZERO);
        let h0 = DenseMat::from_rows(&[
            vec![Complex::new(-0.4, 0.0), Complex::new(0.0, 0.1)],
            vec![Complex::new(0.0, -0.1), Complex::new(0.6, 0.0)],
        ]);
        for t in -1..=(nt as i64) {
            for i in 0..2 {
                for j in 0..2 {
                    h.set(t, i, j, h0.get(i, j));
                }
            }
        }
        // a smooth self-energy profile on the Matsubara axis
        let mut sigma = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        for m in 0..=(ntau as i64) {
            let tau = m as f64 * beta / ntau as f64;
            let f = (-(tau * 0.8)).exp();
            sigma.set_mat(m, 0, 0, Complex::new(0.3 * f, 0.0));
            sigma.set_mat(m, 1, 1, Complex::new(0.21 * f, 0.0));
            sigma.set_mat(m, 0, 1, Complex::new(0.0, -0.15 * f));
            sigma.set_mat(m, 1, 0, Complex::new(0.0, 0.15 * f));
        }
        (c, h, h0, sigma)
    }

    /// F = 0: the VIE2 reduces to G = Q in all components.
    #[test]
    fn zero_kernel_returns_source() {
        let (nt, ntau, beta, hstep, k) = (15usize, 100, 4.0f64, 0.05, 5i64);
        let (c, _h, h0, _sigma) = contour_hamiltonian_sigma(nt, ntau);
        let f = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let fcc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // a physical source: the free propagator of the same Hamiltonian
        let mut q = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut q, 0.0, &h0, beta, hstep);

        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let integ = Integrator::new(k);
        vie2(
            &mut g,
            &f,
            &fcc,
            &q,
            &integ,
            beta,
            hstep,
            MatsubaraMethod::Fixpoint,
        );

        let mut e_mat = 0.0f64;
        for kk in 0..q.mat.raw().len() {
            e_mat = nan_max(e_mat, (g.mat.raw()[kk] - q.mat.raw()[kk]).abs());
        }
        assert!(e_mat < 1e-7, "mat {e_mat}");
        let mut e = 0.0f64;
        for i in 0..=(nt as i64) {
            for j in 0..=i {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g.ret.raw_block_at(i, j)[kk] - q.ret.raw_block_at(i, j)[kk]).abs(),
                    );
                    e = nan_max(
                        e,
                        (g.less.raw_block_at(j, i)[kk] - q.less.raw_block_at(j, i)[kk]).abs(),
                    );
                }
            }
            for m in 0..=(ntau as i64) {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g.lmix.raw_block_at(i, m)[kk] - q.lmix.raw_block_at(i, m)[kk]).abs(),
                    );
                }
            }
        }
        assert!(e < 1e-8, "components {e}");
    }

    /// A vanishing singular part reduces `vie2_timestep_singular` to the
    /// ordinary VIE2.
    #[test]
    fn zero_singular_reduces_to_plain() {
        let (nt, ntau, beta, hstep, k) = (15usize, 100, 4.0f64, 0.05, 5i64);
        let (c, _h, h0, sigma) = contour_hamiltonian_sigma(nt, ntau);
        let mut g0 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g0, 0.0, &h0, beta, hstep);
        let integ = Integrator::new(k);
        let mut ff = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut ff, &g0, &sigma, &integ, beta, hstep);
        ff.smul(-Complex::ONE);
        let mut fcc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut fcc, &sigma, &g0, &integ, beta, hstep);
        fcc.smul(-Complex::ONE);

        // plain reference
        let mut g1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        vie2(
            &mut g1,
            &ff,
            &fcc,
            &g0,
            &integ,
            beta,
            hstep,
            MatsubaraMethod::Fixpoint,
        );

        // stepwise sin version with zero singular parts
        let zero_tf = TimeFunction::new(nt, 2, 2, Complex::ZERO);
        let mut gsing = TimeFunction::new(nt, 2, 2, Complex::ZERO);
        let mut g2 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut ws = Vie2SingularWorkspace::new(&g2);
        for tstp in -1..=(nt as i64) {
            vie2_timestep_singular(
                tstp,
                &mut g2,
                &mut gsing,
                &ff,
                &fcc,
                &zero_tf,
                &g0,
                &zero_tf,
                &integ,
                beta,
                hstep,
                MatsubaraMethod::Fixpoint,
                &mut ws,
            );
        }

        let mut e = 0.0f64;
        for kk in 0..g1.mat.raw().len() {
            e = nan_max(e, (g1.mat.raw()[kk] - g2.mat.raw()[kk]).abs());
        }
        for i in 0..=(nt as i64) {
            for j in 0..=i {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g1.ret.raw_block_at(i, j)[kk] - g2.ret.raw_block_at(i, j)[kk]).abs(),
                    );
                    e = nan_max(
                        e,
                        (g1.less.raw_block_at(j, i)[kk] - g2.less.raw_block_at(j, i)[kk]).abs(),
                    );
                }
            }
            for m in 0..=(ntau as i64) {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g1.lmix.raw_block_at(i, m)[kk] - g2.lmix.raw_block_at(i, m)[kk]).abs(),
                    );
                }
            }
        }
        assert!(e < 1e-9, "zero singular parts vs plain differ by {e}");
        // the singular part of the solution stays zero
        for t in -1..=(nt as i64) {
            assert!(
                gsing.block(t).iter().all(|z| z.abs() < 1e-14),
                "gsing at {t}"
            );
        }
    }

    /// The Dyson equation is a VIE2 with `F = -G0 * Sigma`,
    /// `Fcc = -Sigma * G0`, and `Q = G0`: both solvers must agree.
    #[test]
    fn vie2_matches_dyson() {
        let (nt, ntau, beta, hstep, mu, k) = (15usize, 100, 4.0f64, 0.05, 0.0, 5i64);
        let (c, h, _h0, sigma) = contour_hamiltonian_sigma(nt, ntau);

        // dyson reference
        let mut g1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        dyson(
            &mut g1,
            mu,
            &h,
            &sigma,
            beta,
            hstep,
            k,
            MatsubaraMethod::Fixpoint,
            true,
        );

        // the equivalent VIE2
        let mut g0 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g0, mu, &_h0, beta, hstep);
        let integ = Integrator::new(k);
        let mut ff = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut ff, &g0, &sigma, &integ, beta, hstep);
        ff.smul(-Complex::ONE);
        let mut fcc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        convolution_ab(&mut fcc, &sigma, &g0, &integ, beta, hstep);
        fcc.smul(-Complex::ONE);

        let mut g2 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        vie2(
            &mut g2,
            &ff,
            &fcc,
            &g0,
            &integ,
            beta,
            hstep,
            MatsubaraMethod::Fixpoint,
        );

        let mut e = 0.0f64;
        for kk in 0..g1.mat.raw().len() {
            e = nan_max(e, (g1.mat.raw()[kk] - g2.mat.raw()[kk]).abs());
        }
        for i in 0..=(nt as i64) {
            for j in 0..=i {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g1.ret.raw_block_at(i, j)[kk] - g2.ret.raw_block_at(i, j)[kk]).abs(),
                    );
                    e = nan_max(
                        e,
                        (g1.less.raw_block_at(j, i)[kk] - g2.less.raw_block_at(j, i)[kk]).abs(),
                    );
                }
            }
            for m in 0..=(ntau as i64) {
                for kk in 0..4 {
                    e = nan_max(
                        e,
                        (g1.lmix.raw_block_at(i, m)[kk] - g2.lmix.raw_block_at(i, m)[kk]).abs(),
                    );
                }
            }
        }
        assert!(e < 5e-6, "dyson vs vie2 differ by {e}");
    }

    /// The workspace-reusing time step equals the one with a fresh workspace on
    /// every call.
    #[test]
    fn vie2_timestep_ws_matches_fresh_workspace() {
        // one shared workspace across the loop == fresh convenience
        // wrappers per step (this path passes no cached `f_0 * F^M`
        // blocks, so the reused scratch buffers must not change the numbers)
        let (nt, ntau, beta, hstep, k) = (15usize, 100, 4.0f64, 0.05, 5i64);
        let (c, _h, h0, sigma) = contour_hamiltonian_sigma(nt, ntau);
        let mut q = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut q, 0.0, &h0, beta, hstep);
        let f = sigma.clone();
        let fcc = sigma.clone();
        let integ = Integrator::new(k);
        let mut g1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let mut g2 = g1.clone();
        let mut vws = Vie2Workspace::new(k, 2, ntau);
        for tstp in (k + 1)..=(nt as i64) {
            vie2_timestep_ret(tstp, &mut g1, &fcc, &f, &q, hstep, &integ);
            vie2_timestep_lmix(tstp, &mut g1, &f, &fcc, &q, beta, hstep, &integ);
            vie2_timestep_less(tstp, &mut g1, &f, &fcc, &q, beta, hstep, &integ);
            vie2_timestep_ws(tstp, &mut g2, &f, &fcc, &q, &integ, beta, hstep, &mut vws);
        }
        assert!(g1.equal(&g2));
    }
}
