//
// Project : SuDi (苏堤)
// File    : src/types/ret.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : retarded component container
//

//!
//! *Remarks* : *Retarded Green's Function*
//!
//! The retarded component of contour-ordered Green's function reads
//!
//! ```math
//! \begin{equation}
//! G^{R}(t,t') =
//!     -i \theta(t-t') \langle [c(t), c^{\dagger}(t')]_{\mp} \rangle,
//! \end{equation}
//! ```
//!
//! Here, ``t``, ``t'`` belong to ``\mathcal{C}_1 ∪ \mathcal{C}_2``,
//! ``\theta(t)`` is a step function, ``[,]_{-(+)}`` denotes an
//! (anti-)commutator. We choose the -(+) sign if the operators ``c``
//! and ``c^{\dagger}`` are bosonic (fermionic).
//!
//! The retarded component is related to the advanced component by
//! hermitian conjugate:
//!
//! ```math
//! \begin{equation}
//! G^{R}(t,t') = G^{A}(t',t)^{*},
//! \end{equation}
//! ```
//!
//! and
//!
//! ```math
//! \begin{equation}
//! G^{R}(t,t')^{*} = G^{A}(t',t).
//! \end{equation}
//! ```
//!
//! The retarded component can be calculated with the lesser and greater
//! components:
//!
//! ```math
//! \begin{equation}
//! G^{R}(t,t') = \theta(t-t')[G^{>}(t,t') - G^{<}(t,t')].
//! \end{equation}
//! ```
//!
//! Note that ``G^{R}(t,t') = 0`` if ``t' > t``, which expresses the causality
//! of the retarded component. However, for the implementation of numerical
//! algorithms, it can be more convenient to drop the Heaviside function in
//! the above equation. Therefore, we define a modified retarded component by
//!
//! ```math
//! \begin{equation}
//! \tilde{G}^{R}(t,t') = G^{>}(t,t') - G^{<}(t,t').
//! \end{equation}
//! ```
//!
//! Its hermitian conjugate is as follows:
//!
//! ```math
//! \begin{equation}
//! \tilde{G}^{R}(t,t') = -\tilde{G}^{R}(t',t)^{*}.
//! \end{equation}
//! ```
//!
//! *Remarks* : *Advanced Green's Function*
//!
//! The advanced component of contour-ordered Green's function reads
//!
//! ```math
//! \begin{equation}
//! G^{A}(t,t') =
//!     i \theta(t'-t) \langle [c(t), c^{\dagger}(t')]_{\mp} \rangle,
//! \end{equation}
//! ```
//!
//! Here, ``t``, ``t'`` belong to ``\mathcal{C}_1 ∪ \mathcal{C}_2``,
//! ``\theta(t)`` is a step function, ``[,]_{-(+)}`` denotes an
//! (anti-)commutator. We choose the -(+) sign if the operators ``c``
//! and ``c^{\dagger}`` are bosonic (fermionic).
//!

use crate::complex::Complex;

use crate::types::triangular_row_offset;

/// Retarded component: lower triangle, row `tstp` holds columns
/// `j = 0..=tstp`, block index `triangular_row_offset(tstp) + j`.
#[derive(Clone, Debug, PartialEq)]
pub struct RetComp {
    /// Last real time step `nt`.
    pub nt: usize,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Number of elements of one block, `size1 * size2`.
    block: usize,

    /// The stored blocks, contiguous.
    data: Vec<Complex>,
}

impl RetComp {
    /// Full triangle for `nt` (rows 0..=nt).
    ///
    /// `size1` is the row size of the orbital blocks, `size2` the column size
    /// of the orbital blocks and `v` the initial value of every element.
    pub fn new(nt: usize, size1: usize, size2: usize, v: Complex) -> RetComp {
        let block = size1 * size2;
        RetComp {
            nt,
            size1,
            size2,
            block,
            data: vec![v; triangular_row_offset(nt + 1) * block],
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
            "ret: element ({a}, {b_orb}) is out of bounds for the {} x {} block",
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
            "ret: element ({a}, {b_orb}) is out of bounds for the {} x {} block",
            self.size1,
            self.size2
        );
        let i = k * self.block + a * self.size2 + b_orb;
        self.data[i] = v;
    }

    /// Validate `(tstp, j)` with `0 <= j <= tstp <= nt` and return the
    /// block index.
    #[inline]
    pub fn idx(&self, tstp: i64, j: i64) -> usize {
        assert!(
            (0..=self.nt as i64).contains(&tstp),
            "ret: tstp {tstp} out of range 0..={}",
            self.nt
        );
        assert!(
            (0..=tstp).contains(&j),
            "ret: column {j} out of range 0..={tstp}"
        );
        triangular_row_offset(tstp as usize) + j as usize
    }

    /// Borrow the whole row `tstp` (blocks `j = 0..=tstp`).
    #[inline]
    pub fn row(&self, tstp: i64) -> &[Complex] {
        let k = triangular_row_offset(tstp as usize);
        let n = (tstp as usize + 1) * self.block;
        &self.data[k * self.block..k * self.block + n]
    }

    /// Mutably borrow the whole row `tstp`.
    #[inline]
    pub(crate) fn row_mut(&mut self, tstp: i64) -> &mut [Complex] {
        let k = triangular_row_offset(tstp as usize);
        let n = (tstp as usize + 1) * self.block;
        &mut self.data[k * self.block..k * self.block + n]
    }

    /// Borrow the stored block `ret(i, j)` (`j <= i`).
    #[inline]
    pub fn raw_block_at(&self, i: i64, j: i64) -> &[Complex] {
        self.block(self.idx(i, j))
    }

    /// Mutably borrow the stored block `ret(i, j)` (`j <= i`).
    #[inline]
    pub fn raw_block_at_mut(&mut self, i: i64, j: i64) -> &mut [Complex] {
        let k = self.idx(i, j);
        self.block_mut(k)
    }

    /// Unchecked read of the block `ret(i, j)` for the hot kernel loops: the
    /// arguments are validated by `debug_assert` only.
    #[inline]
    pub(crate) fn raw_block_unchecked(&self, i: i64, j: i64) -> &[Complex] {
        debug_assert!((0..=self.nt as i64).contains(&i) && (0..=i).contains(&j));
        let k = (triangular_row_offset(i as usize) + j as usize) * self.block;
        &self.data[k..k + self.block]
    }

    /// Unchecked write of the block `ret(i, j)`; the arguments are validated by
    /// `debug_assert` only.
    #[inline]
    pub(crate) fn raw_block_unchecked_mut(&mut self, i: i64, j: i64) -> &mut [Complex] {
        debug_assert!((0..=self.nt as i64).contains(&i) && (0..=i).contains(&j));
        let k = (triangular_row_offset(i as usize) + j as usize) * self.block;
        &mut self.data[k..k + self.block]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construction, block count and equality.
    #[test]
    fn ret_comp_constructors() {
        // nt = 200: 201 rows, 201 * 202 / 2 blocks
        let v = Complex::new(0.25, -0.5);
        let r1 = RetComp::new(200, 2, 2, v);
        assert_eq!(r1.nblocks(), 201 * 202 / 2);
        assert_eq!((r1.size1, r1.size2), (2, 2));
        assert!(r1.raw().iter().all(|z| *z == v));
        assert!(!r1.equal(&RetComp::new(200, 2, 2, Complex::ZERO)));
    }

    /// The block index follows the triangular row offsets.
    #[test]
    fn triangle_index_matches_offsets() {
        let r = RetComp::new(4, 1, 1, Complex::ZERO);
        assert_eq!(r.idx(0, 0), 0);
        assert_eq!(r.idx(1, 0), 1);
        assert_eq!(r.idx(1, 1), 2);
        assert_eq!(r.idx(4, 4), 14);
    }

    /// A row slice spans all blocks of the time step.
    #[test]
    fn row_slices_span_the_row() {
        let mut r = RetComp::new(3, 1, 2, Complex::ZERO);
        assert_eq!(r.row(0).len(), 2);
        assert_eq!(r.row(3).len(), 8);
        assert_eq!(r.row_mut(2).len(), 6);
        r.row_mut(2)[0] = Complex::ONE;
        assert_eq!(r.get(r.idx(2, 0), 0, 0), Complex::ONE);
    }

    /// A block of the non-stored triangle is rejected.
    #[test]
    #[should_panic(expected = "out of range")]
    fn ret_rejects_upper_triangle() {
        let r = RetComp::new(2, 1, 1, Complex::ZERO);
        let _ = r.idx(0, 1);
    }
}
