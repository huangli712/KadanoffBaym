//
// Project : SuDi (苏堤)
// File    : src/convolution/workspace.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shared convolution workspace and block helpers
//

//!
//! *Remarks* : *Block-Target Kernels*
//!
//! The following private kernels implement the integration loops of the
//! retarded, left-mixing, and lesser convolutions. They accumulate the
//! results directly into the target blocks, i.e., `tgt[m] += s * (...)`,
//! where `tgt` is any object whose block accessor returns a mutable
//! matrix block, such as a time slice of a contour-ordered Green's
//! function, a `GreenTimeStep`, or a scratch vector of matrices. All
//! matrix products are evaluated by the `linalg` multiply-accumulate
//! kernels, and all intermediate results are kept in a preallocated
//! workspace `ws`. Thus, the kernels do not allocate memory which grows
//! with the number of time steps.
//!
//! The target blocks must not be aliased with the input blocks.
//!
//! The formulas, weights, and summation domains are the same as those in
//! the public `conv_*` functions.
//!

use crate::complex::Complex;
use crate::linalg::DenseMat;
use crate::types::TimeFunction;

use crate::linalg::mul_acc;

/// The optional middle function `f` of the convolution kernels.
#[derive(Clone, Copy)]
pub enum FOp<'a> {
    /// No middle function.
    None,

    /// One block per time step.
    T(&'a [Vec<Complex>]),

    /// A contour function.
    Cf(&'a TimeFunction),
}

/// Workspace for the private convolution kernels: `a_times_f` stores
/// `A f_j`, `f_times_b` stores `f_j B`, and `fbm` stores `f_0 B^M(tau_m)`
/// for all imaginary time points. The two scratch matrices are reallocated on
/// the first use with larger blocks, so the sizes passed to the constructor are
/// initial sizes only.
pub struct ConvWorkspace {
    /// The scratch matrix of the product `A f_j`.
    a_times_f: DenseMat,

    /// The scratch matrix of the product `f_j B`.
    f_times_b: DenseMat,

    /// Cached `f_0 * B^M(tau_m)` blocks, flat and contiguous, used by the
    /// full-contour driver when `f` is present. The cache is rebuilt
    /// whenever `f_0` or the Matsubara blocks of `B` differ from the ones
    /// recorded in `fbm_key`.
    pub(crate) fbm: Vec<Complex>,

    /// Bit-exact copy of the inputs `fbm` was built from: the Matsubara
    /// block of `f`, followed by the Matsubara blocks of `B`.
    pub(crate) fbm_key: Vec<Complex>,
}

impl ConvWorkspace {
    /// Constructor with the initial block sizes `(s1a, s2a, s1b, s2b)` of the
    /// scratch matrices.
    pub fn new(s1a: usize, s2a: usize, s1b: usize, s2b: usize) -> Self {
        Self {
            a_times_f: DenseMat::zeros_shape(s1a, s1b),
            f_times_b: DenseMat::zeros_shape(s2a, s2b),
            fbm: Vec::new(),
            fbm_key: Vec::new(),
        }
    }

    /// Drop the cached `f_0 * B^M(tau_m)` blocks and their key, freeing
    /// the memory. This is optional: the cache compares its inputs on
    /// every use and rebuilds itself when `f_0` or the Matsubara blocks
    /// of `B` changed.
    pub fn reset(&mut self) {
        self.fbm.clear();
        self.fbm_key.clear();
    }

    /// Whether the cached `f_0 * B^M` blocks were built from exactly these
    /// inputs, bit for bit, for this imaginary time grid and block shape.
    pub(crate) fn fbm_is_current(
        &self,
        ntau: usize,
        s2a: usize,
        s2b: usize,
        f0: &[Complex],
        bm: &[Complex],
    ) -> bool {
        self.fbm.len() == (ntau + 1) * s2a * s2b
            && self.fbm_key.len() == f0.len() + bm.len()
            && same_bits(&self.fbm_key[..f0.len()], f0)
            && same_bits(&self.fbm_key[f0.len()..], bm)
    }
}

/// Bitwise equality of two complex slices.
fn same_bits(x: &[Complex], y: &[Complex]) -> bool {
    x.len() == y.len()
        && x.iter()
            .zip(y)
            .all(|(p, q)| p.re.to_bits() == q.re.to_bits() && p.im.to_bits() == q.im.to_bits())
}

/// Reallocate the scratch matrix when it is smaller than `rows x cols`.
fn grow(m: &mut DenseMat, rows: usize, cols: usize) {
    if m.raw().len() < rows * cols {
        *m = DenseMat::zeros_shape(rows, cols);
    }
}

/// `a * f[j]`: for the identity `f` the input block is borrowed
/// directly (zero copy), otherwise the product goes into the
/// workspace slice `ws.a_times_f` (dims `s1 x s2b`). The result lifetime is
/// tied to both `ws` and `a`.
pub(crate) fn a_times_f<'a>(
    ws: &'a mut ConvWorkspace,
    a: &'a [Complex],
    f: &FOp,
    j: i64,
    s1: usize,
    s2a: usize,
) -> &'a [Complex] {
    match f {
        FOp::None => a,
        FOp::T(v) => {
            let f_j = &v[j as usize];
            let s2b = f_j.len() / s2a;
            grow(&mut ws.a_times_f, s1, s2b);
            let dst = ws.a_times_f.raw_mut();
            dst[..s1 * s2b].fill(Complex::ZERO);
            mul_acc(&mut dst[..s1 * s2b], 1.0, a, f_j, s1, s2a, s2b);
            &ws.a_times_f.raw()[..s1 * s2b]
        }
        FOp::Cf(cf) => {
            let f_j = cf.block(j);
            let s2b = f_j.len() / s2a;
            grow(&mut ws.a_times_f, s1, s2b);
            let dst = ws.a_times_f.raw_mut();
            dst[..s1 * s2b].fill(Complex::ZERO);
            mul_acc(&mut dst[..s1 * s2b], 1.0, a, f_j, s1, s2a, s2b);
            &ws.a_times_f.raw()[..s1 * s2b]
        }
    }
}

/// `f[j] * b`: for the identity `f` the input block is borrowed
/// directly (zero copy), otherwise the product goes into the workspace
/// slice `ws.f_times_b` (dims `s2a x s2b`). The result lifetime is tied to both
/// `ws` and `b`.
pub(crate) fn f_times_b<'a>(
    ws: &'a mut ConvWorkspace,
    f: &FOp,
    j: i64,
    b: &'a [Complex],
    s1b: usize,
    s2b: usize,
) -> &'a [Complex] {
    match f {
        FOp::None => b,
        FOp::T(v) => {
            let f_j = &v[j as usize];
            let s2a = f_j.len() / s1b;
            grow(&mut ws.f_times_b, s2a, s2b);
            let dst = ws.f_times_b.raw_mut();
            dst[..s2a * s2b].fill(Complex::ZERO);
            mul_acc(&mut dst[..s2a * s2b], 1.0, f_j, b, s2a, s1b, s2b);
            &ws.f_times_b.raw()[..s2a * s2b]
        }
        FOp::Cf(cf) => {
            let f_j = cf.block(j);
            let s2a = f_j.len() / s1b;
            grow(&mut ws.f_times_b, s2a, s2b);
            let dst = ws.f_times_b.raw_mut();
            dst[..s2a * s2b].fill(Complex::ZERO);
            mul_acc(&mut dst[..s2a * s2b], 1.0, f_j, b, s2a, s1b, s2b);
            &ws.f_times_b.raw()[..s2a * s2b]
        }
    }
}
