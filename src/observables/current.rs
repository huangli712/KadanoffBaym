//
// Project : SuDi (苏堤)
// File    : src/observables/current.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : current observables
//

use crate::complex::Complex;
use crate::linalg::DenseMat;

/// Discrete k sum of the current `J = sum_k w_k Re Tr[v_k rho_k]`. The
/// matrices `v_k` and `rho_k` must be square.
///
/// `v` holds the velocity matrices `v_k`, `rho` the density matrices
/// `rho_k` and `w` the weights `w_k`.
pub fn current(v: &[DenseMat], rho: &[DenseMat], w: &[f64]) -> f64 {
    assert_eq!(v.len(), rho.len());
    assert_eq!(v.len(), w.len());
    let mut j = 0.0;
    for k in 0..v.len() {
        assert!(
            v[k].nrows() == v[k].ncols() && rho[k].nrows() == rho[k].ncols(),
            "current: v[{k}] and rho[{k}] must be square, got {}x{} and {}x{}",
            v[k].nrows(),
            v[k].ncols(),
            rho[k].nrows(),
            rho[k].ncols()
        );
        let p = v[k].mat_mul(&rho[k]);
        let mut tr = Complex::ZERO;
        for i in 0..v[k].nrows() {
            tr += p.get(i, i);
        }
        j += w[k] * tr.re;
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A diagonal density matrix gives a vanishing current for an off-diagonal
    /// velocity matrix.
    #[test]
    fn current_diagonal_trace() {
        let rho = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(0.4, 0.0),
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(0.6, 0.0),
            ],
        );
        let mut v = DenseMat::zeros(2);
        v.set(0, 1, Complex::ONE);
        let j = current(&[v.clone()], &[rho], &[2.0]);
        assert!(j.abs() < 1e-14); // tr(v rho) = 0 for the diagonal rho
    }

    /// Two `k` points with weights 2 and 0.5; only the real part of the trace
    /// enters.
    #[test]
    fn current_offdiagonal_trace() {
        // tr(sigma_x rho) = rho[1,0] + rho[0,1]; two k points with the
        // weights 2 and 0.5
        let rho = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(0.4, 0.0),
                Complex::new(0.1, 0.0),
                Complex::new(0.1, 0.0),
                Complex::new(0.6, 0.0),
            ],
        );
        let mut v = DenseMat::zeros(2);
        v.set(0, 1, Complex::ONE);
        v.set(1, 0, Complex::ONE);
        let j = current(&[v.clone(), v], &[rho.clone(), rho], &[2.0, 0.5]);
        assert!((j - 0.5).abs() < 1e-14, "j = {j}");
        // only the real part of the trace enters
        let rho = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(0.4, 0.0),
                Complex::ZERO,
                Complex::new(0.1, 0.3),
                Complex::new(0.6, 0.0),
            ],
        );
        let mut v = DenseMat::zeros(2);
        v.set(0, 1, Complex::ONE);
        let j = current(&[v], &[rho], &[2.0]);
        assert!((j - 0.2).abs() < 1e-14, "j = {j}");
    }
}
