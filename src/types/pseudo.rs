//
// Project : SuDi (苏堤)
// File    : src/types/pseudo.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : pseudo-particle Green's functions
//

//!
//! *Remarks* : *Pseudo-Particle Green's Functions*
//!
//! The pseudo-particle Green's function has the same storage layout as the
//! standard one, i.e., `mat`, `ret`, `lmix`, and `less`. However, the real
//! time triangle `ret` stores the greater component ``G^{>}(t,t')`` (with
//! ``t \ge t'``), instead of ``G^{R} = G^{>} - G^{<}``, and the Matsubara
//! and left-mixing algorithms differ.
//!
//! `PseudoGreen` is therefore separated from `ContourGreen`, so that
//! a pseudo-particle object can not be passed to the standard Matsubara
//! or left-mixing algorithms by mistake. The single-timestep views
//! reuse the standard `GreenTimeStep` (the storage is identical).
//!

use crate::complex::Complex;
use crate::types::{Contour, ContourGreen};
use crate::types::{LessComp, LmixComp, MatComp, RetComp, Sign};

/// Pseudo-particle contour-ordered Green's function `F^{ps}`. The `ret`
/// component stores the **greater** Green's function.
#[derive(Clone)]
pub struct PseudoGreen {
    /// Particle statistics.
    pub sign: Sign,

    /// Last real time step `nt`.
    pub nt: usize,

    /// Number of imaginary time intervals `ntau`.
    pub ntau: usize,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Matsubara component.
    pub mat: MatComp,

    /// The greater component `G^>`, stored in the retarded triangle.
    pub ret: RetComp,

    /// Left-mixing component.
    pub lmix: LmixComp,

    /// Lesser component `G^<`.
    pub less: LessComp,
}

impl PseudoGreen {
    /// Constructor: every element set to `v`; the contour must have square
    /// blocks.
    ///
    /// `c` is the contour and `sign` the statistics (`Sign::Fermi` or
    /// `Sign::Bose`).
    pub fn new(c: &Contour, sign: Sign, v: Complex) -> PseudoGreen {
        assert!(c.size1 == c.size2, "the Green's function must be square");
        let (nt, ntau) = (c.nt as usize, c.ntau as usize);
        let (s1, s2) = (c.size1 as usize, c.size2 as usize);
        PseudoGreen {
            sign,
            nt,
            ntau,
            size1: s1,
            size2: s2,
            mat: MatComp::new(ntau, s1, s2, v),
            ret: RetComp::new(nt, s1, s2, v),
            lmix: LmixComp::new(nt, ntau, s1, s2, v),
            less: LessComp::new(nt, s1, s2, v),
        }
    }

    /// A `ContourGreen` with copies of the four components; the pseudo-particle
    /// semantics are not carried over.
    pub fn to_contour(&self) -> ContourGreen {
        ContourGreen {
            sign: self.sign,
            nt: self.nt,
            ntau: self.ntau,
            size1: self.size1,
            size2: self.size2,
            mat: self.mat.clone(),
            ret: self.ret.clone(),
            lmix: self.lmix.clone(),
            less: self.less.clone(),
        }
    }

    /// Copy the components back from a scratch `ContourGreen`.
    pub(crate) fn copy_from_contour(&mut self, g: &ContourGreen) {
        self.mat = g.mat.clone();
        self.ret = g.ret.clone();
        self.lmix = g.lmix.clone();
        self.less = g.less.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construction, fill value, statistics, and the storage sizes of the
    /// standard object.
    #[test]
    fn pseudo_green_constructors() {
        // 6 real-time points and 7 tau points -> nt = 5, ntau = 6, 2x2
        let cc = Contour::new(5, 6, 2, 2, 0.5, 2.0);
        let g = PseudoGreen::new(&cc, Sign::Fermi, Complex::ZERO);
        assert_eq!((g.size1, g.size2), (2, 2));
        assert_eq!(g.nt, 5); // 6 points
        assert_eq!(g.ntau, 6); // 7 points
        assert!(g.sign == Sign::Fermi);
        assert!(PseudoGreen::new(&cc, Sign::Bose, Complex::ZERO).sign == Sign::Bose);
        let gv = PseudoGreen::new(&cc, Sign::Fermi, Complex::new(0.0, 0.5));
        // every element of every component carries the fill value
        for raw in [gv.mat.raw(), gv.ret.raw(), gv.lmix.raw(), gv.less.raw()] {
            assert!(raw.iter().all(|z| *z == Complex::new(0.0, 0.5)));
        }
        // the storage is the same as that of the standard Green
        let f = ContourGreen::new(&cc, Sign::Fermi, Complex::ZERO);
        assert_eq!(g.ret.raw().len(), f.ret.raw().len());
        assert_eq!(g.less.raw().len(), f.less.raw().len());
        assert_eq!(g.lmix.raw().len(), f.lmix.raw().len());
        assert_eq!(g.mat.raw().len(), f.mat.raw().len());
    }

    /// Non-square blocks are rejected.
    #[test]
    #[should_panic(expected = "the Green's function must be square")]
    fn rejects_non_square_blocks() {
        let _ = PseudoGreen::new(
            &Contour::new(5, 6, 2, 3, 0.5, 2.0),
            Sign::Fermi,
            Complex::ZERO,
        );
    }
}
