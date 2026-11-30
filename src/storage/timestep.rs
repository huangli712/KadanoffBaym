//
// Project : SuDi (苏堤)
// File    : src/storage/timestep.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : extraction of a single time step of a contour object, and its
//           write-back
//

use crate::complex::Complex;
use crate::types::{Contour, ContourGreen, GreenTimeStep};

/// Extract an owned single-time-step object from `g` at the time step `tstp`:
/// the Matsubara component is copied, the retarded and lesser components hold
/// the triangles up to `tstp`, and the left-mixing component the row `tstp`.
pub fn timestep_at(g: &ContourGreen, tstp: i64) -> GreenTimeStep {
    assert!(
        (0..=g.nt as i64).contains(&tstp),
        "timestep_at: tstp {tstp} out of range 0..={}",
        g.nt
    );
    let mut f = GreenTimeStep::new(
        // only the shape fields are consumed; nt is clamped to >= 1
        // because Contour rejects a degenerate single-point grid
        &Contour::new(
            tstp.max(1),
            g.ntau as i64,
            g.size1 as i64,
            g.size2 as i64,
            1.0,
            1.0,
        ),
        tstp,
        g.sign,
        Complex::ZERO,
    );
    f.mat.memcpy_from(&g.mat);
    let b = g.size1 * g.size2;
    // the ret/less triangles of the timestep are exactly the parent's
    // triangle PREFIX through tstp (contiguous in both layouts)
    let n_blocks = (tstp as usize + 1) * (tstp as usize + 2) / 2;
    f.ret.raw_mut()[..n_blocks * b].copy_from_slice(&g.ret.raw()[..n_blocks * b]);
    f.less.raw_mut()[..n_blocks * b].copy_from_slice(&g.less.raw()[..n_blocks * b]);
    for m in 0..=(g.ntau as i64) {
        // the timestep lmix component stores a SINGLE row: block index m
        f.lmix.raw_mut()[m as usize * b..(m as usize + 1) * b]
            .copy_from_slice(g.lmix_raw_block(tstp, m));
    }
    f
}

/// Write the time-step object `f` back into `g`: the Matsubara component, the
/// retarded and lesser triangles up to `f.tstp`, and the left-mixing row
/// `f.tstp` are overwritten. `f` and `g` must share `ntau` and the block shape.
pub fn set_timestep_at(g: &mut ContourGreen, f: &GreenTimeStep) {
    let tstp = f.tstp as i64;
    assert!(
        (0..=g.nt as i64).contains(&tstp),
        "set_timestep_at: tstp {tstp} out of range 0..={}",
        g.nt
    );
    assert!(
        f.ntau == g.ntau && f.size1 == g.size1 && f.size2 == g.size2,
        "set_timestep_at: incompatible shapes"
    );
    g.mat.memcpy_from(&f.mat);
    let b = g.size1 * g.size2;
    let n_blocks = (tstp as usize + 1) * (tstp as usize + 2) / 2;
    g.ret.raw_mut()[..n_blocks * b].copy_from_slice(&f.ret.raw()[..n_blocks * b]);
    g.less.raw_mut()[..n_blocks * b].copy_from_slice(&f.less.raw()[..n_blocks * b]);
    let rowlen = (g.ntau + 1) * b;
    let off = tstp as usize * rowlen;
    g.lmix.raw_mut()[off..off + rowlen].copy_from_slice(f.lmix.raw());
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::DenseMat;
    use crate::types::Sign;

    use crate::types::MATSUBARA;

    use crate::equilibrium::from_ham;

    /// Free Green's function of a non-commuting two-level Hamiltonian on
    /// its contour.
    fn free_green(nt: i64, ntau: i64, h: f64, beta: f64) -> (Contour, ContourGreen) {
        let mut h0 = DenseMat::zeros(2);
        h0.set(0, 0, Complex::new(-0.4, 0.0));
        h0.set(1, 1, Complex::new(0.6, 0.0));
        h0.set(0, 1, Complex::new(0.0, 0.1));
        h0.set(1, 0, Complex::new(0.0, -0.1));
        let c = Contour::new(nt, ntau, 2, 2, nt as f64 * h, beta);
        let mut g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        from_ham(&mut g, 0.0, &h0, beta, h);
        (c, g)
    }

    /// Set/get round trip of a timestep object at every time step; every
    /// row still matches once all the later rows are written.
    #[test]
    fn timestep_round_trip() {
        let nt = 50i64;
        let (c, g1) = free_green(nt, 50, 0.01, 10.0);
        let mut g2 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        for tstp in -1..=nt {
            let a = timestep_at(&g1, if tstp == MATSUBARA { 0 } else { tstp });
            set_timestep_at(&mut g2, &a);
        }
        let mut err = 0.0;
        for tstp in -1..=nt {
            err += g1.distance_at(&g2, tstp);
        }
        assert!(err < 1e-6, "err {err}");
        assert!(g1.mat.equal(&g2.mat));
    }

    /// A time-step slice written into an all-zero object reproduces the
    /// source at its own step (and the ret/less triangle before it); the
    /// later steps stay zero.
    #[test]
    fn timestep_slice_round_trip() {
        let nt = 8i64;
        let (c, g1) = free_green(nt, 16, 0.05, 5.0);
        for tstp in 0..=nt {
            let a = timestep_at(&g1, tstp);
            let mut into = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            set_timestep_at(&mut into, &a);
            assert_eq!(g1.distance_at(&into, tstp), 0.0, "tstp {tstp}");
            assert!(into.mat.equal(&g1.mat));
            // the ret/less triangle up to tstp is copied along
            for t in 0..tstp {
                for j in 0..=t {
                    assert_eq!(into.ret_raw_block(t, j), g1.ret_raw_block(t, j));
                    assert_eq!(into.less_raw_block(j, t), g1.less_raw_block(j, t));
                }
            }
            // the later rows stay zero
            let zero = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
            for t in (tstp + 1)..=nt {
                assert_eq!(zero.distance_at(&into, t), 0.0, "tstp {tstp} row {t}");
            }
        }
    }

    /// `timestep_at` rejects a negative time step.
    #[test]
    #[should_panic(expected = "timestep_at: tstp")]
    fn timestep_get_bounds_low() {
        let (_, g) = free_green(3, 4, 0.1, 2.0);
        let _ = timestep_at(&g, -1);
    }

    /// `timestep_at` rejects a time step above `nt`.
    #[test]
    #[should_panic(expected = "timestep_at: tstp")]
    fn timestep_get_bounds_high() {
        let (_, g) = free_green(3, 4, 0.1, 2.0);
        let _ = timestep_at(&g, 4);
    }
}
