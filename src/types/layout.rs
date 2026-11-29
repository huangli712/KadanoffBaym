//
// Project : SuDi (苏堤)
// File    : src/types/layout.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : contiguous triangular storage offsets
//

//!
//! STORAGE LAYOUT: every component is one contiguous `Vec<Complex>`, the
//! blocks in row-major `(size1 x size2)` order:
//!
//! * `mat`  : `ntau + 1` blocks, block index `n = 0..ntau`;
//! * `ret`  : triangle, the row `tstp = n` holds the columns `j = 0..n`,
//!   block index `triangular_row_offset(n) + j`;
//! * `less` : triangle, the column `tstp = j` holds the rows `i = 0..j`,
//!   block index `triangular_row_offset(j) + i`;
//! * `lmix` : flat, block index `tstp * (ntau + 1) + n`.
//!
//! `triangular_row_offset(n) = n * (n + 1) / 2` is the prefix sum of
//! `1, 2, ..., n`.
//!

//!
//! *Remarks* : *Contiguous Component Storage*
//!
//! The four independent components of the full contour-ordered Green's
//! function are stored in contiguous arrays, with the orbital dimensions in
//! front, so that each block is a contiguous `ndim1 × ndim2` matrix.
//!
//! * `Gᵐᵃᵗ`  : `data[:,:,m]`,   0 ≤ m ≤ ntau.
//! * `Gʳᵉᵗ`  : `data[:,:,k]`,   k = (i+1)i/2 + j for i ≥ j (lower triangle).
//! * `Gˡᵐⁱˣ` : `data[:,:,i,m]`, 0 ≤ i ≤ nt, 0 ≤ m ≤ ntau.
//! * `Gˡᵉˢˢ` : `data[:,:,k]`,   k = (j+1)j/2 + i for i ≤ j (upper triangle).
//!
//! The other triangles of `Gʳᵉᵗ` and `Gˡᵉˢˢ` are reconstructed from the
//! stored partner by the hermitian conjugate relations.
//!

use crate::complex::Complex;

/// Matsubara branch marker: `tstp == MATSUBARA` addresses the
/// Matsubara component (`-1`).
pub const MATSUBARA: i64 = -1;

/// Offset (in blocks) of triangular row `n`: the prefix sum
/// `1 + 2 + ... + n`, i.e. `n * (n + 1) / 2`.
#[inline]
pub(crate) fn triangular_row_offset(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Adjoint (conjugate transpose) of a row-major block `src` with `s2`
/// rows and `s1` columns into `out` with `s1` rows and `s2` columns:
/// `out[a][b] = src[b][a]^*`. The first dimension is the column count
/// of the source: a block of an object `x` is passed as `(x.size2, x.size1)`.
#[inline]
pub(crate) fn adjoint_block_into(src: &[Complex], out: &mut [Complex], s1: usize, s2: usize) {
    for a in 0..s1 {
        for b in 0..s2 {
            out[a * s2 + b] = src[b * s1 + a].conj();
        }
    }
}

/// Negative adjoint of a square block `src` (`d x d`) into `out`:
/// `out[a][b] = -src[b][a]^*`. This is the hermitian reconstruction of
/// the non-stored triangle, `G(t_n, t_m) = -G(t_m, t_n)^dagger`.
#[inline]
pub(crate) fn neg_adjoint_block_into(src: &[Complex], out: &mut [Complex], d: usize) {
    for a in 0..d {
        for b in 0..d {
            out[a * d + b] = -src[b * d + a].conj();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row offsets are the prefix sums of the row lengths.
    #[test]
    fn offsets_are_prefix_sums() {
        let mut acc = 0;
        for n in 0..100usize {
            assert_eq!(triangular_row_offset(n), acc);
            acc += n + 1;
        }
    }
}
