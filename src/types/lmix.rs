//
// Project : SuDi (苏堤)
// File    : src/types/lmix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : mixed component container
//

//!
//! *Remarks* : *Left-Mixing Green's Function*
//!
//! The left-mixing component of contour-ordered Green's function reads
//!
//! ```math
//! \begin{equation}
//! G^{\rceil}(t,\tau') = \mp i \langle c^{\dagger}(\tau') c(t) \rangle,
//! \end{equation}
//! ```
//!
//! where ``t \in \mathcal{C}_1 \cup \mathcal{C}_2`` and
//! ``\tau' \in \mathcal{C}_3``. We choose the upper
//! (lower) sign if the operators ``c`` and ``c^{\dagger}`` are bosonic
//! (fermionic). Its hermitian conjugate yields
//!
//! ```math
//! \begin{equation}
//! G^{\rceil}(t,\tau)^{*} = \mp G^{\lceil}(\beta - \tau,t),
//! \end{equation}
//! ```
//!
//! or equivalently
//!
//! ```math
//! \begin{equation}
//! G^{\rceil}(t,\tau) = \mp G^{\lceil}(\beta - \tau,t)^{*},
//! \end{equation}
//! ```
//!
//! and
//!
//! ```math
//! \begin{equation}
//! G^{\lceil}(\tau,t) = \mp G^{\rceil}(t,\beta - \tau)^{*},
//! \end{equation}
//! ```
//!
//! where ``G^{\lceil}(\tau,t')`` is the right-mixing Green's function.
//!
//! *Remarks* : *Right-Mixing Green's Function*
//!
//! The right-mixing component of contour-ordered Green's function reads
//!
//! ```math
//! \begin{equation}
//! G^{\lceil}(\tau,t') =  -i \langle c(\tau) c^{\dagger}(t')  \rangle,
//! \end{equation}
//! ```
//!
//! where ``t' \in \mathcal{C}_1 \cup \mathcal{C}_2`` and
//! ``\tau \in \mathcal{C}_3``.
//!

use crate::complex::Complex;

/// Mixed component: flat `(nt + 1) x (ntau + 1)` blocks,
/// `G^mix(tstp, tau_n)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LmixComp {
    /// Last real time step `nt`.
    pub nt: usize,

    /// Number of imaginary time intervals `ntau`.
    pub ntau: usize,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Number of elements of one block, `size1 * size2`.
    block: usize,

    /// The stored blocks, contiguous.
    data: Vec<Complex>,
}

impl LmixComp {
    /// Constructor: `(nt + 1) * (ntau + 1)` blocks, every element set to `v`.
    ///
    /// `size1` is the row size of the orbital blocks and `size2` the column
    /// size of the orbital blocks.
    pub fn new(nt: usize, ntau: usize, size1: usize, size2: usize, v: Complex) -> LmixComp {
        let block = size1 * size2;
        LmixComp {
            nt,
            ntau,
            size1,
            size2,
            block,
            data: vec![v; (nt + 1) * (ntau + 1) * block],
        }
    }

    /// Number of stored blocks.
    #[inline]
    pub fn nblocks(&self) -> usize {
        self.data.len() / self.block
    }

    /// Borrow the whole raw storage (blocks in row-major order).
    #[inline]
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// Mutably borrow the whole raw storage.
    #[inline]
    pub fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// Borrow block `k` as a row-major `(size1 x size2)` slice.
    #[inline]
    pub fn block(&self, k: usize) -> &[Complex] {
        let b = self.block;
        &self.data[k * b..(k + 1) * b]
    }

    /// Mutably borrow block `k`.
    #[inline]
    pub fn block_mut(&mut self, k: usize) -> &mut [Complex] {
        let b = self.block;
        &mut self.data[k * b..(k + 1) * b]
    }

    /// Element access of block `k` at `(a, b_orb)` (0-based).
    #[inline]
    pub fn get(&self, k: usize, a: usize, b_orb: usize) -> Complex {
        assert!(
            a < self.size1 && b_orb < self.size2,
            "lmix: element ({a}, {b_orb}) is out of bounds for the {} x {} block",
            self.size1,
            self.size2
        );
        self.data[k * self.block + a * self.size2 + b_orb]
    }

    /// Element write of block `k` at `(a, b_orb)`.
    ///
    /// `v` is the new element value.
    #[inline]
    pub fn set(&mut self, k: usize, a: usize, b_orb: usize, v: Complex) {
        assert!(
            a < self.size1 && b_orb < self.size2,
            "lmix: element ({a}, {b_orb}) is out of bounds for the {} x {} block",
            self.size1,
            self.size2
        );
        let i = k * self.block + a * self.size2 + b_orb;
        self.data[i] = v;
    }

    /// Validate `(tstp, n)` and return the block index.
    #[inline]
    pub fn idx(&self, tstp: i64, n: i64) -> usize {
        assert!(
            (0..=self.nt as i64).contains(&tstp),
            "lmix: tstp {tstp} out of range 0..={}",
            self.nt
        );
        assert!(
            (0..=self.ntau as i64).contains(&n),
            "lmix: tau index {n} out of range 0..={}",
            self.ntau
        );
        tstp as usize * (self.ntau + 1) + n as usize
    }

    /// Borrow the whole row `tstp` (blocks `n = 0..=ntau`).
    #[inline]
    pub fn row(&self, tstp: i64) -> &[Complex] {
        let k = self.idx(tstp, 0);
        let n = (self.ntau + 1) * self.block;
        &self.data[k * self.block..k * self.block + n]
    }

    /// Mutably borrow the whole row `tstp`.
    #[inline]
    pub(crate) fn row_mut(&mut self, tstp: i64) -> &mut [Complex] {
        let k = self.idx(tstp, 0);
        let n = (self.ntau + 1) * self.block;
        &mut self.data[k * self.block..k * self.block + n]
    }

    /// Borrow the stored block `lmix(i, j)`.
    #[inline]
    pub fn raw_block_at(&self, i: i64, j: i64) -> &[Complex] {
        self.block(self.idx(i, j))
    }

    /// Mutably borrow the stored block `lmix(i, j)`.
    #[inline]
    pub fn raw_block_at_mut(&mut self, i: i64, j: i64) -> &mut [Complex] {
        let k = self.idx(i, j);
        self.block_mut(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construction, block count and equality.
    #[test]
    fn lmix_comp_constructors() {
        // 201 real-time rows x 1001 tau points
        let v = Complex::new(0.25, -0.5);
        let l1 = LmixComp::new(200, 1000, 2, 2, v);
        assert_eq!(l1.nblocks(), 201 * 1001);
        assert_eq!((l1.size1, l1.size2), (2, 2));
        assert!(l1.raw().iter().all(|z| *z == v));
        assert!(!l1.equal(&LmixComp::new(200, 1000, 2, 2, Complex::ZERO)));
    }

    /// A row slice spans all imaginary time points of the time step.
    #[test]
    fn lmix_row_slices_span_the_row() {
        let mut l = LmixComp::new(3, 4, 1, 2, Complex::ZERO);
        assert_eq!(l.row(0).len(), 10);
        assert_eq!(l.row(3).len(), 10);
        assert_eq!(l.row_mut(2).len(), 10);
        l.row_mut(2)[0] = Complex::ONE;
        assert_eq!(l.get(l.idx(2, 0), 0, 0), Complex::ONE);
    }

    /// An imaginary time index out of range is rejected.
    #[test]
    #[should_panic(expected = "out of range")]
    fn lmix_rejects_bad_tau() {
        let l = LmixComp::new(2, 3, 1, 1, Complex::ZERO);
        let _ = l.idx(0, 4);
    }
}
