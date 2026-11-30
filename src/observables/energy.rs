//
// Project : SuDi (苏堤)
// File    : src/observables/energy.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : energy observables: kinetic and correlation energies of
//           the standard and truncated (moving) containers
//

use crate::complex::Complex;
use crate::linalg::DenseMat;
use crate::types::{ContourGreen, MovingGreen};
use crate::weights::Integrator;

use crate::base::check_moving_solver;
use crate::convolution::convolution_density_matrix_herm;

/// Correlation energy at the time step `tstp`, `E_corr = 1/2 Re Tr[rho]`, where
/// `rho` is the equal-time density matrix of the convolution of the self-energy
/// `sigma` with the Green's function `g`. `beta` is the inverse temperature and
/// `h` the time step.
///
/// `integ` is the integrator.
pub fn correlation_energy(
    tstp: i64,
    g: &ContourGreen,
    sigma: &ContourGreen,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> f64 {
    assert!(beta > 0.0);
    assert!(h > 0.0);
    let rho = convolution_density_matrix_herm(tstp, sigma, None, g, integ, beta, h);
    let mut tr = Complex::ZERO;
    for i in 0..rho.nrows() {
        tr += rho.get(i, i);
    }
    0.5 * tr.re
}

/// Truncated kinetic (or correlation) energy at the leading time step `tstp` of
/// the moving objects `g` and `dmat`, over the window of `tc + 1` time steps:
///
/// ```math
/// E = \mathrm{Im}\,\mathrm{Tr}\, h\sum_{l=0}^{t_c} w_l
/// \left[G^{R}(t,t-l)^{\dagger} D^{<}(t,t-l)
/// - G^{<}(t,t-l)^{\dagger} D^{R}(t,t-l)\right],
/// ```
///
/// with the Gregory end weights at both ends of the window and the weight 1 in
/// between; `h` is the time step. The solve order `k` of `integ` must fulfill
/// `tc >= 2k + 2`.
pub fn kinetic_energy_trunc(
    tstp: i64,
    g: &MovingGreen,
    dmat: &MovingGreen,
    integ: &Integrator,
    h: f64,
) -> f64 {
    let k = integ.k;
    check_moving_solver(tstp, k, &[g, dmat]);
    let tc = g.tc;
    let dd = g.ret.size1;
    let mut s = DenseMat::zeros(dd);
    for l in 0..=tc {
        let w = if l <= k {
            integ.giw.omega[l as usize]
        } else if l >= tc - k {
            integ.giw.omega[(tc - l) as usize]
        } else {
            1.0
        };
        let gr = DenseMat::from_slice(dd, dd, g.ret.mblock(0, l)).adjoint();
        let dl = DenseMat::from_slice(dd, dd, dmat.less.mblock(0, l));
        let p1 = gr.mat_mul(&dl);
        let gl = DenseMat::from_slice(dd, dd, g.less.mblock(0, l)).adjoint();
        let dr = DenseMat::from_slice(dd, dd, dmat.ret.mblock(0, l));
        let p2 = gl.mat_mul(&dr);
        let cw = Complex::new(h * w, 0.0);
        for q in 0..(dd * dd) {
            let v = cw * (p1.raw()[q] - p2.raw()[q]);
            s.raw_mut()[q] += v;
        }
    }
    let mut tr = Complex::ZERO;
    for a in 0..dd {
        tr += s.get(a, a);
    }
    tr.im
}
