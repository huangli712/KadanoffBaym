//
// Project : SuDi (苏堤)
// File    : src/types/timestep.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : single-timestep Green's function
//

//!
//! *Remarks* : *Contour-Ordered Green's Function at a Given Time Step*
//!
//! In general, it can be viewed as a slice of the contour-ordered Green's
//! function at time axis. It includes four independent components.
//!
//! * ``G^{M}(\tau)``
//! * ``G^{R}(t_i \equiv tstp, t_j)``, where ``t_j \le tstp``
//! * ``G^{⌉}(t_i \equiv tstp, \tau_j)``
//! * ``G^{<}(t_i, t_j \equiv tstp)``, where ``t_i \le tstp``
//!
//! We also name them as `mat`, `ret`, `lmix`, and `less`, respectively.
//!

use crate::complex::Complex;
use crate::types::{Contour, LessComp, LmixComp, MatComp, RetComp, Sign};

/// Single-timestep Green's function : mat (`ntau + 1`),
/// ret and less triangles up to `tstp`, and the lmix row of `tstp`.
#[derive(Clone, Debug, PartialEq)]
pub struct GreenTimeStep {
    /// Particle statistics.
    pub sign: Sign,

    /// The time step of the object, `0..=nt`.
    pub tstp: usize,

    /// Number of imaginary time intervals `ntau`.
    pub ntau: usize,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Matsubara component, `ntau + 1` blocks.
    pub mat: MatComp,

    /// Retarded triangle of the rows `0..=tstp`.
    pub ret: RetComp,

    /// Left-mixing row `tstp`.
    pub lmix: LmixComp,

    /// Lesser triangle of the columns `0..=tstp`.
    pub less: LessComp,
}

impl GreenTimeStep {
    /// Constructor at the time step `tstp` (`0..=c.nt`), every element set to
    /// `v`.
    ///
    /// `sign` is the statistics (`Sign::Fermi` or `Sign::Bose`).
    pub fn new(c: &Contour, tstp: i64, sign: Sign, v: Complex) -> GreenTimeStep {
        assert!(
            (0..=c.nt).contains(&tstp),
            "GreenTimeStep: tstp {tstp} out of range 0..={}",
            c.nt
        );
        let (tstp, ntau) = (tstp as usize, c.ntau as usize);
        let (s1, s2) = (c.size1 as usize, c.size2 as usize);
        GreenTimeStep {
            sign,
            tstp,
            ntau,
            size1: s1,
            size2: s2,
            mat: MatComp::new(ntau, s1, s2, v),
            ret: RetComp::new(tstp, s1, s2, v),
            lmix: LmixComp::new(0, ntau, s1, s2, v), // single row
            less: LessComp::new(tstp, s1, s2, v),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block counts of the four components.
    #[test]
    fn timestep_object_sizes() {
        let c = Contour::new(3, 4, 2, 2, 1.0, 2.0);
        let f = GreenTimeStep::new(&c, 2, Sign::Bose, Complex::ZERO);
        assert_eq!(f.tstp, 2);
        assert_eq!(f.mat.nblocks(), 5);
        assert_eq!(f.ret.nblocks(), 6); // 1+2+3
        assert_eq!(f.less.nblocks(), 6);
        assert_eq!(f.lmix.nblocks(), 5); // single row
    }

    /// Objects at the same time step are equal; objects at different time steps
    /// are not.
    #[test]
    fn timestep_constructors() {
        // v1..v3 equal at tstp = 200, e5/e6 equal at 0, and the two
        // groups differ
        let c = Contour::new(200, 1000, 2, 2, 5.0, 4.0);
        let v1 = GreenTimeStep::new(&c, 200, Sign::Fermi, Complex::ZERO);
        let v2 = GreenTimeStep::new(&c, 200, Sign::Fermi, Complex::ZERO);
        let c_direct = Contour::new(200, 1000, 2, 2, 5.0, 4.0);
        let v3 = GreenTimeStep::new(&c_direct, 200, Sign::Fermi, Complex::ZERO);
        assert!(v1.equal(&v2));
        assert!(v1.equal(&v3));
        let e5 = GreenTimeStep::new(&c, 0, Sign::Fermi, Complex::ZERO);
        let e6 = GreenTimeStep::new(&c, 0, Sign::Fermi, Complex::ZERO);
        assert!(e5.equal(&e6));
        assert!(!v1.equal(&e5));
    }

    /// Statistics, time step and block shape are stored, and two such objects
    /// are compatible.
    #[test]
    fn timestep_fields() {
        // a rectangular 2 x 3 object at the time step 100
        let c = Contour::new(100, 50, 2, 3, 5.0, 4.0);
        let f1 = GreenTimeStep::new(&c, 100, Sign::Fermi, Complex::ZERO);
        let f2 = GreenTimeStep::new(&c, 100, Sign::Fermi, Complex::ZERO);
        assert_eq!(f1.sign, Sign::Fermi);
        assert_eq!(f1.tstp, 100);
        assert_eq!(f1.ntau + 1, 51);
        assert_eq!((f1.size1, f1.size2), (2, 3));
        assert!(f1.is_compatible(&f2));
    }
}
