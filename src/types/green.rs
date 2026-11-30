//
// Project : SuDi (苏堤)
// File    : src/types/green.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the full contour-ordered Green's function container
//

//!
//! The components store their own arrays. The indices are 0-based:
//! `tstp = 0..nt`, `tau = 0..ntau`, and the Matsubara component through
//! `tstp = MATSUBARA` (`-1`).
//!
//! *Remarks* : *Type Layout*
//!
//! The containers are concrete structs without a type hierarchy:
//!
//! * the component containers `MatComp`, `RetComp`, `LmixComp`, and `LessComp`,
//!   each storing its own flat blocks;
//! * the whole objects `ContourGreen` (four owned components), `GreenTimeStep`
//!   (one row at `tstp`), `TimeFunction` (a single-time function), and
//!   `PseudoGreen` (the pseudo-particle function, with the same storage as
//!   `ContourGreen`);
//! * the steady-state containers `SteadyGreen`, `SteadyFunction`, and the grid
//!   `SteadyGrid`;
//! * the moving containers `MovingGreen`, `MovingGreenTimeStep`, and
//!   `MovingTimeFunction`, which store only the real-time components in a
//!   window of `tc + 1` time steps.
//!
//! The auxiliary components (the Matsubara-lesser hybrid, the advanced, the
//! right-mixing, and the greater component) are not types: they are derived
//! block views provided by accessor methods of the full and the
//! single-time-step objects.
//!
//! *Remarks* : *Contour-Ordered Green's Functions*
//!
//! In the many-body theories, single-particle Green's functions are the
//! fundamental objects. They describe single-particle excitations as well
//! as statistical distributions of particles, and play a central role in
//! the formulation of nonequilibrium dynamical mean-field theory. We define
//! the nonequilibrium Green's function as the contour-ordered expectation
//! value,
//!
//! ```math
//! \begin{equation}
//! G(t,t') \equiv
//!     -i \langle \mathcal{T}_{\mathcal{C}} c(t) c^{\dagger}(t') \rangle,
//! \end{equation}
//! ```
//!
//! where ``c^{\dagger}(c)`` is a creation (annihilation) operators of
//! particles, and ``t,\ t' \in \mathcal{C}``. For simplicity, spin and
//! orbital indices associated with the operators are not shown. Because
//! of the three branches, on which the time arguments ``t`` and ``t'``
//! can lie, the Green's function has ``3 \times 3 = 9`` components:
//!
//! ```math
//! \begin{equation}
//! G(t,t') \equiv G_{ij}(t,t'),
//! \end{equation}
//! ```
//!
//! where ``t \in \mathcal{C}_i``, ``t' \in \mathcal{C}_j``, and
//! ``i,\ j = 1,\ 2,\ 3``. Conventionally, we can express them in a
//! ``3 \times 3`` matrix form
//!
//! ```math
//! \begin{equation}
//! \hat{G} =
//! \begin{pmatrix}
//! G_{11} & G_{12} & G_{13} \\
//! G_{21} & G_{22} & G_{23} \\
//! G_{31} & G_{32} & G_{33} \\
//! \end{pmatrix}.
//! \end{equation}
//! ```
//!
//! In general, one can shift the operator with the largest real-time
//! argument from ``\mathcal{C}_1`` to ``\mathcal{C}_2`` (and vice versa),
//! because the time evolution along ``\mathcal{C}_1`` and ``\mathcal{C}_2``
//! to the right of that operator cancels. This kind of redundancy implies
//! the following relations among the components of the above matrix:
//!
//! ```math
//! \begin{equation}
//! G_{11}(t,t') = G_{12}(t,t'),\ \text{for}\ t \le t',
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! G_{11}(t,t') = G_{21}(t,t'),\ \text{for}\ t > t',
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! G_{22}(t,t') = G_{21}(t,t'),\ \text{for}\ t < t',
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! G_{22}(t,t') = G_{12}(t,t'),\ \text{for}\ t \ge t',
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! G_{13}(t,\tau') = G_{23}(t,\tau'),
//! \end{equation}
//! ```
//!
//! ```math
//! \begin{equation}
//! G_{31}(\tau,t') = G_{32}(\tau,t').
//! \end{equation}
//! ```
//!
//! The above equations can be summarized as
//!
//! ```math
//! \begin{equation}
//! G_{11} + G_{22} = G_{12} + G_{21}.
//! \end{equation}
//! ```
//!
//! These equations thus allow one to eliminate three components out of
//! nine in the nonequilibrium Green's function. To this end, we introduce
//! six linearly independent physical Green's functions, namely the retarded
//! (``G^{R}``), advanced (``G^{A}``), Keldysh (``G^{K}``), left-mixing
//! (``G^{\rceil}``), right-mixing (``G^{\lceil}``), and Matsubara Green's
//! functions (``G^{M}``). Their definitions and relevant properties will
//! be given in the following remarks if needed.
//!
//! *Remarks* : *Implemented Components*
//!
//! In the KadanoffBaym library, the four independent components of a
//! contour Green's function are stored in the owned containers
//!
//! * `MatComp` (Gᵐᵃᵗ)
//! * `RetComp` (Gʳᵉᵗ)
//! * `LmixComp` (Gˡᵐⁱˣ)
//! * `LessComp` (Gˡᵉˢˢ)
//!
//! of a `ContourGreen`. The auxiliary components
//!
//! * Gᵐᵃᵗᵐ (Matsubara-lesser hybrid)
//! * Gᵃᵈᵛ (advanced)
//! * Gʳᵐⁱˣ (right-mixing)
//! * Gᵍᵗʳ (greater)
//!
//! are derived on demand as block views and own no storage. These components
//! are related with each other.
//!

use crate::complex::Complex;
use crate::types::{Contour, LessComp, LmixComp, MatComp, RetComp, Sign};

/// Full contour-ordered Green's function : four owned components on an
/// L-shaped contour.
#[derive(Clone, Debug, PartialEq)]
pub struct ContourGreen {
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

    /// Matsubara component `G^M`.
    pub mat: MatComp,

    /// Retarded component `G^R`.
    pub ret: RetComp,

    /// Left-mixing component.
    pub lmix: LmixComp,

    /// Lesser component `G^<`.
    pub less: LessComp,
}

impl ContourGreen {
    /// Standard constructor : every element initialized to `v`.
    ///
    /// `c` is the contour and `sign` the statistics (`Sign::Fermi` or
    /// `Sign::Bose`).
    pub fn new(c: &Contour, sign: Sign, v: Complex) -> ContourGreen {
        let (nt, ntau) = (c.nt as usize, c.ntau as usize);
        let (s1, s2) = (c.size1 as usize, c.size2 as usize);
        ContourGreen {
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

    /// Zero-initialized constructor with default sign (FERMI).
    ///
    /// `c` is the contour.
    pub fn zeros(c: &Contour) -> ContourGreen {
        ContourGreen::new(c, Sign::Fermi, Complex::ZERO)
    }

    /// Number of stored machine words, two per complex number.
    pub fn nwords(&self) -> usize {
        (self.mat.raw().len()
            + self.ret.raw().len()
            + self.lmix.raw().len()
            + self.less.raw().len())
            * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A contour with `nt = 3`, `ntau = 4`, and 2 x 2 blocks.
    fn small_contour() -> Contour {
        Contour::new(3, 4, 2, 2, 1.0, 2.0)
    }

    /// The block counts of the four components and the stored word count.
    #[test]
    fn component_sizes() {
        let c = small_contour();
        let g = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        assert_eq!(g.mat.nblocks(), 5);
        assert_eq!(g.ret.nblocks(), 10); // 1+2+3+4
        assert_eq!(g.less.nblocks(), 10);
        assert_eq!(g.lmix.nblocks(), 4 * 5);
        // Each block is 2x2 = 4 elements.
        assert_eq!(g.ret.raw().len(), 40);
        // mat 20 + ret 40 + lmix 80 + less 40 = 180 elements = 360 words
        assert_eq!(g.nwords(), 360);
    }

    /// Objects on the same contour are equal; objects on different contours are
    /// not.
    #[test]
    fn contour_green_constructors() {
        // three objects on the same contour are equal
        let c = Contour::new(200, 1000, 2, 2, 5.0, 4.0);
        let f1 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let f2 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        let f3 = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        assert!(f1.equal(&f2));
        assert!(f1.equal(&f3));
        // different contour -> unequal
        let c_default = Contour::new(10, 10, 2, 2, 1.0, 1.0);
        let f4 = ContourGreen::new(&c_default, Sign::Fermi, Complex::ZERO);
        assert!(!f1.equal(&f4));
    }

    /// Total word count of the payload arithmetic.
    #[test]
    fn green_payload_bytes() {
        // nt = 1000, ntau = 400, 2 x 2 blocks
        let c = Contour::new(1000, 400, 2, 2, 10.0, 4.0);
        let f = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
        // payload = 16 * 4 * (2*ntri + 1001*401 + 401) bytes
        assert_eq!(f.nwords() * 8, 89_907_456);
    }

    /// `adv_block(i, j)` reads `ret_block(j, i)`: a negative `i` is a
    /// negative column of the retarded component.
    #[test]
    #[should_panic(expected = "ret: column")]
    fn gadv_bounds_low() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.adv_block(-1, 0);
    }

    /// `adv_block(i, j)` with `i` above `nt`.
    #[test]
    #[should_panic(expected = "ret: tstp 4 out of range")]
    fn gadv_bounds_high() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.adv_block(0, 4);
    }

    /// `get_mat` rejects a negative Matsubara index.
    #[test]
    #[should_panic(expected = "mat: tau index")]
    fn get_bounds_mat() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.get_mat(-1, 0, 0);
    }

    /// `ret_block` rejects a negative row.
    #[test]
    #[should_panic(expected = "ret: column")]
    fn get_bounds_ret() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.ret_block(-1, 0);
    }

    /// `lmix_block` rejects a Matsubara index above `ntau`.
    #[test]
    #[should_panic(expected = "lmix: tau index")]
    fn get_bounds_lmix() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.lmix_block(0, 5);
    }

    /// `less_block` rejects a time step above `nt`.
    #[test]
    #[should_panic(expected = "less: tstp")]
    fn get_bounds_less() {
        let g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        let _ = g.less_block(4, 0);
    }

    /// `set_ret` cannot write into the upper triangle.
    #[test]
    #[should_panic(expected = "ret: column")]
    fn set_nonstored_ret() {
        let mut g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        g.set_ret(0, 2, 0, 0, Complex::ONE);
    }

    /// `set_less` cannot write into the lower triangle.
    #[test]
    #[should_panic(expected = "less: column")]
    fn set_nonstored_less() {
        let mut g = ContourGreen::new(&small_contour(), Sign::Fermi, Complex::ZERO);
        g.set_less(2, 0, 0, 0, Complex::ONE);
    }
}
