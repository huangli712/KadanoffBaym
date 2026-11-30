//
// Project : SuDi (苏堤)
// File    : src/linalg/mul.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : matrix multiply-accumulate kernels on flat slices
//

//!
//! *Remarks* : *Matrix Multiply-Accumulate Kernels*
//!
//! The kernels accumulate `acc += w * (a * b)` for row-major blocks in the
//! order `(i, l, j)`. The kernels of fixed block size and the const-generic
//! entry are bit-identical to the generic kernel; the unweighted variants
//! accumulate `acc += a * b`.
//!

use crate::complex::Complex;
use crate::linalg::DenseMat;

use crate::linalg::axpy_c;

/// Accumulate `acc += w * (a * b)` for row-major blocks `a` (m x k) and
/// `b` (k x n); `acc` is m x n. This is the workhorse of all kernels.
#[inline]
pub(crate) fn mul_acc(
    acc: &mut [Complex],
    w: f64,
    a: &[Complex],
    b: &[Complex],
    m: usize,
    k: usize,
    n: usize,
) {
    // row-axpy form: identical to the k-sum form for k = 1 and free of
    // bounds-checked index arithmetic otherwise; the real weight is
    // applied to the product's re/im parts separately (saves half of
    // the flops of a full complex multiply)
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut acc[i * n..(i + 1) * n];
        for (l, &al) in arow.iter().enumerate() {
            let brow = &b[l * n..(l + 1) * n];
            for (o, &bv) in orow.iter_mut().zip(brow) {
                let p = al * bv;
                o.re += w * p.re;
                o.im += w * p.im;
            }
        }
    }
}

/// Accumulate `acc += w * (a * b)` with a complex weight.
#[inline]
pub(crate) fn mul_acc_c(
    acc: &mut [Complex],
    w: Complex,
    a: &[Complex],
    b: &[Complex],
    m: usize,
    k: usize,
    n: usize,
) {
    // the generic row loop; the fixed block sizes have their own kernels
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut acc[i * n..(i + 1) * n];
        for (l, &al) in arow.iter().enumerate() {
            let brow = &b[l * n..(l + 1) * n];
            for (o, &bv) in orow.iter_mut().zip(brow) {
                *o += w * (al * bv);
            }
        }
    }
}

/// Accumulate `acc += w * (a * b)` for fixed `D x D` blocks, `N = D * D`.
/// Array references carry their length in the type, so the block body
/// has no length checks, and each `D` is monomorphized into straight-line
/// code. The accumulation order `(i, l, j)` is that of the generic kernel,
/// so the results are bit-identical.
#[inline(always)]
fn mul_acc_d<const D: usize, const N: usize>(
    acc: &mut [Complex; N],
    w: Complex,
    a: &[Complex; N],
    b: &[Complex; N],
) {
    debug_assert_eq!(N, D * D);
    for i in 0..D {
        let mut o = [Complex::ZERO; D];
        for j in 0..D {
            o[j] = acc[i * D + j];
        }
        for l in 0..D {
            let al = a[i * D + l];
            for j in 0..D {
                o[j] += w * (al * b[l * D + j]);
            }
        }
        for j in 0..D {
            acc[i * D + j] = o[j];
        }
    }
}

/// Accumulate `acc += w * (a * b)` for fixed 2x2 blocks taken from the
/// first four elements of each slice.
#[inline(always)]
pub(crate) fn mul_acc_c2(acc: &mut [Complex], w: Complex, a: &[Complex], b: &[Complex]) {
    mul_acc_d::<2, 4>(
        (&mut acc[..4]).try_into().unwrap(),
        w,
        (&a[..4]).try_into().unwrap(),
        (&b[..4]).try_into().unwrap(),
    );
}

/// Accumulate `acc += w * (a * b)` for fixed 4x4 blocks taken from the
/// first 16 elements of each slice.
#[inline(always)]
pub(crate) fn mul_acc_c4(acc: &mut [Complex], w: Complex, a: &[Complex], b: &[Complex]) {
    mul_acc_d::<4, 16>(
        (&mut acc[..16]).try_into().unwrap(),
        w,
        (&a[..16]).try_into().unwrap(),
        (&b[..16]).try_into().unwrap(),
    );
}

/// Accumulate `acc += w * (a * b)` for fixed `D x D` blocks with the
/// dimension fixed at compile time; `N` is the block length `D * D` and
/// is passed explicitly because a const argument cannot be computed from
/// `D`. The first `N` elements of each slice are used.
#[inline(always)]
pub(crate) fn mul_acc_cd<const D: usize, const N: usize>(
    acc: &mut [Complex],
    w: Complex,
    a: &[Complex],
    b: &[Complex],
) {
    mul_acc_d::<D, N>(
        (&mut acc[..N]).try_into().unwrap(),
        w,
        (&a[..N]).try_into().unwrap(),
        (&b[..N]).try_into().unwrap(),
    );
}

/// Accumulate `acc += a * b` for fixed 2x2 blocks: the unweighted
/// variant used when the caller has pre-scaled the source row.
///
/// The caller's arithmetic becomes `acc += (alpha * a) * b` where the
/// weighted form is `acc += alpha * (a * b)`; the association differs,
/// so results can move in the last bits.
#[inline(always)]
pub(crate) fn mul_acc_c2_u(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
    unit2(
        (&mut acc[..4]).try_into().unwrap(),
        (&a[..4]).try_into().unwrap(),
        (&b[..4]).try_into().unwrap(),
    );
}

/// Accumulate `acc += a * b` for fixed 4x4 blocks: the unweighted variant.
#[inline(always)]
pub(crate) fn mul_acc_c4_u(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
    unit4(
        (&mut acc[..16]).try_into().unwrap(),
        (&a[..16]).try_into().unwrap(),
        (&b[..16]).try_into().unwrap(),
    );
}

/// Accumulate `acc += a * b` for fixed 8x8 blocks: the unweighted variant.
#[inline(always)]
pub(crate) fn mul_acc_c8_u(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
    unit8(
        (&mut acc[..64]).try_into().unwrap(),
        (&a[..64]).try_into().unwrap(),
        (&b[..64]).try_into().unwrap(),
    );
}

/// `acc += w * (a * b)` for square `d x d` flat blocks with the weight
/// applied after the product, `w * sum_l a_l b_l`; mathematically equal to
/// folding `w` into every term, but not bit-identical. `tmp` is scratch of
/// the same shape, so nothing is allocated. The product is formed by the
/// flat kernel for `d <= 3` and by the matrix product for `d >= 4`; both
/// accumulate in the order `(i, l, j)` and are bit-identical.
pub(crate) fn mul_acc_scaled(
    acc: &mut DenseMat,
    w: Complex,
    a: &[Complex],
    b: &[Complex],
    d: usize,
    tmp: &mut DenseMat,
) {
    if d <= 3 {
        mul_sq_into(tmp, a, b, d);
    } else {
        let p = DenseMat::from_slice(d, d, a).mat_mul(&DenseMat::from_slice(d, d, b));
        tmp.set_from(&p);
    }
    for z in tmp.raw_mut() {
        *z *= w;
    }
    axpy_c(acc, Complex::ONE, tmp);
}

/// `out = a * b` for square `d x d` flat blocks; nothing is allocated.
pub(crate) fn mul_sq_into(out: &mut DenseMat, a: &[Complex], b: &[Complex], d: usize) {
    let dst = out.raw_mut();
    dst.fill(Complex::ZERO);
    mul_acc(dst, 1.0, a, b, d, d, d);
}

/// Unweighted product for 2x2 blocks in the accumulation order `(i, l, j)`.
#[inline(always)]
fn unit2(dst: &mut [Complex; 4], a: &[Complex; 4], b: &[Complex; 4]) {
    for i in 0..2 {
        let mut o = [Complex::ZERO; 2];
        for j in 0..2 {
            o[j] = dst[i * 2 + j];
        }
        for l in 0..2 {
            let al = a[i * 2 + l];
            for j in 0..2 {
                o[j] += al * b[l * 2 + j];
            }
        }
        for j in 0..2 {
            dst[i * 2 + j] = o[j];
        }
    }
}

/// Unweighted product for 4x4 blocks in the accumulation order `(i, l, j)`.
#[inline(always)]
fn unit4(dst: &mut [Complex; 16], a: &[Complex; 16], b: &[Complex; 16]) {
    for i in 0..4 {
        let mut o = [Complex::ZERO; 4];
        for j in 0..4 {
            o[j] = dst[i * 4 + j];
        }
        for l in 0..4 {
            let al = a[i * 4 + l];
            for j in 0..4 {
                o[j] += al * b[l * 4 + j];
            }
        }
        for j in 0..4 {
            dst[i * 4 + j] = o[j];
        }
    }
}

/// Unweighted product for 8x8 blocks in the accumulation order `(i, l, j)`.
#[inline(always)]
fn unit8(dst: &mut [Complex; 64], a: &[Complex; 64], b: &[Complex; 64]) {
    for i in 0..8 {
        let mut o = [Complex::ZERO; 8];
        for j in 0..8 {
            o[j] = dst[i * 8 + j];
        }
        for l in 0..8 {
            let al = a[i * 8 + l];
            for j in 0..8 {
                o[j] += al * b[l * 8 + j];
            }
        }
        for j in 0..8 {
            dst[i * 8 + j] = o[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::math::rand_c64_scaled;

    /// Deterministic splitmix64 stream of complex values in `[-1, 1)^2`.
    fn complex_stream() -> impl FnMut() -> Complex {
        let mut s = 0x243F6A8885A308D3u64;
        move || rand_c64_scaled(&mut s, 2.0)
    }

    /// The real-weighted kernel equals the dense matrix product.
    #[test]
    fn mul_acc_matches_dense_product() {
        let a = [
            Complex::new(1.0, 1.0),
            Complex::new(2.0, 0.0),
            Complex::new(0.0, -1.0),
            Complex::new(1.0, 2.0),
        ];
        let b = [
            Complex::new(0.5, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(-1.0, 0.0),
            Complex::new(0.0, 2.0),
        ];
        let mut acc = vec![Complex::ZERO; 4];
        mul_acc(&mut acc, 2.0, &a, &b, 2, 2, 2);
        let am = DenseMat::from_slice(2, 2, &a);
        let bm = DenseMat::from_slice(2, 2, &b);
        let want = am.mat_mul(&bm);
        for (q, a) in acc.iter().enumerate() {
            assert_eq!(*a, want.get(q / 2, q % 2).scale(2.0));
        }
    }

    /// The 2x2 kernel is bit-identical to the generic one.
    #[test]
    fn mul_acc_c2_matches_generic_bitwise() {
        let mut rc = complex_stream();
        for _ in 0..64 {
            let a: Vec<Complex> = (0..4).map(|_| rc()).collect();
            let b: Vec<Complex> = (0..4).map(|_| rc()).collect();
            let w = rc();
            let mut x = vec![Complex::ZERO; 4];
            let mut y = vec![Complex::ZERO; 4];
            mul_acc_c2(&mut x, w, &a, &b);
            mul_acc_c(&mut y, w, &a, &b, 2, 2, 2);
            assert_eq!(x, y);
        }
    }

    /// The 4x4 kernel is bit-identical to the generic one.
    #[test]
    fn mul_acc_c4_matches_generic_bitwise() {
        let mut rc = complex_stream();
        for _ in 0..64 {
            let a: Vec<Complex> = (0..16).map(|_| rc()).collect();
            let b: Vec<Complex> = (0..16).map(|_| rc()).collect();
            let w = rc();
            let mut x = vec![Complex::ZERO; 16];
            let mut y = vec![Complex::ZERO; 16];
            mul_acc_c4(&mut x, w, &a, &b);
            mul_acc_c(&mut y, w, &a, &b, 4, 4, 4);
            assert_eq!(x, y);
        }
    }
}
