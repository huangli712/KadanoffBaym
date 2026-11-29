//
// Project : SuDi (苏堤)
// File    : src/types/moving.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the moving (truncated) window types
//

//!
//! *Remarks* : *Moving (Truncated) Window*
//!
//! A moving function stores the retarded and lesser components on a window
//! of `tc + 1` time steps. The leading time step is `t₀`. The block
//! `(delti, deltj)`, `0 ≤ delti, deltj ≤ tc`, contains
//!
//! ```math
//! G^{R}(t_0 - \delta_i, t_0 - \delta_i - \delta_j),\quad
//! G^{<}(t_0 - \delta_i, t_0 - \delta_i - \delta_j).
//! ```
//!
//! Every component owns one contiguous array of `(tc + 1) * (tc + 1)` blocks of
//! `ndim1 x ndim2`.
//!
//! The logical row `delti` is stored in the physical row
//! `(head + delti) mod (tc + 1)`, so that moving the window forward only
//! rotates `head`. The Matsubara and mixing components are not stored.
//!

use crate::complex::Complex;
use crate::types::Sign;

use crate::types::neg_adjoint_block_into;

/// Ring-buffer component (retarded or lesser) of a moving Green's function.
///
/// The payload is `(tc + 1)` physical rows of `(tc + 1)` blocks each,
/// row-major: the block `(delti, deltj)` lives at
/// `(physical_row(delti) * (tc + 1) + deltj) * block`.
#[derive(Clone, Debug, PartialEq)]
pub struct RingComp {
    /// Window width `tc`: the window holds `tc + 1` time steps.
    pub tc: i64,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// Ring-buffer slot of the newest row (rotated by `rotate_forward`).
    head: i64,

    /// The payload: `tc + 1` physical rows of `tc + 1` blocks.
    pub(crate) data: Vec<Complex>,
}

impl RingComp {
    /// Constructor: every element set to `v`; panics on a negative `tc` or a
    /// payload that overflows.
    ///
    /// `size1` is the row size of the orbital blocks and `size2` the column
    /// size of the orbital blocks.
    pub fn new(tc: i64, size1: usize, size2: usize, v: Complex) -> Self {
        let n =
            check_payload(tc, size1, size2, (tc + 1) as usize).expect("moving payload overflow");
        RingComp {
            tc,
            size1,
            size2,
            head: 0,
            data: vec![v; n],
        }
    }

    /// Number of elements of one block.
    pub fn block(&self) -> usize {
        self.size1 * self.size2
    }

    /// The whole payload.
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// The whole payload, mutable.
    pub fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// Physical row of the logical row `delti`.
    #[inline]
    fn mrow_index(&self, delti: i64) -> usize {
        debug_assert!(0 <= delti && delti <= self.tc);
        ((self.head + delti).rem_euclid(self.tc + 1)) as usize
    }

    /// The `(tc + 1)` blocks of the logical row `delti`, contiguous.
    pub fn mrow(&self, delti: i64) -> &[Complex] {
        let p = self.mrow_index(delti);
        let b = self.block();
        &self.data[p * (self.tc + 1) as usize * b..(p + 1) * (self.tc + 1) as usize * b]
    }

    /// The logical row `delti`, mutable.
    pub fn mrow_mut(&mut self, delti: i64) -> &mut [Complex] {
        let p = self.mrow_index(delti);
        let b = self.block();
        let tcl = (self.tc + 1) as usize;
        &mut self.data[p * tcl * b..(p + 1) * tcl * b]
    }

    /// The block `(delti, deltj)`.
    pub fn mblock(&self, delti: i64, deltj: i64) -> &[Complex] {
        assert!(
            0 <= delti && delti <= self.tc && 0 <= deltj && deltj <= self.tc,
            "mblock: ({delti}, {deltj}) outside 0..={}",
            self.tc
        );
        let b = self.block();
        let tcl = (self.tc + 1) as usize;
        let off = (self.mrow_index(delti) * tcl + deltj as usize) * b;
        &self.data[off..off + b]
    }

    /// The block `(delti, deltj)`, mutable.
    pub fn mblock_mut(&mut self, delti: i64, deltj: i64) -> &mut [Complex] {
        assert!(
            0 <= delti && delti <= self.tc && 0 <= deltj && deltj <= self.tc,
            "mblock: ({delti}, {deltj}) outside 0..={}",
            self.tc
        );
        let b = self.block();
        let tcl = (self.tc + 1) as usize;
        let off = (self.mrow_index(delti) * tcl + deltj as usize) * b;
        &mut self.data[off..off + b]
    }

    /// Ring-buffer slot of the newest row.
    pub fn head(&self) -> i64 {
        self.head
    }

    /// Reset the ring-buffer slot of the newest row.
    pub(crate) fn set_head(&mut self, head: i64) {
        self.head = head;
    }

    /// Rotate the ring forward by one physical row (the leading row
    /// moves onto the slot of the oldest row) and zero the new leading row.
    pub(crate) fn rotate_forward(&mut self) {
        self.head = (self.head + self.tc).rem_euclid(self.tc + 1);
        let b = self.block();
        let tcl = (self.tc + 1) as usize;
        let p = self.mrow_index(0);
        for z in &mut self.data[p * tcl * b..(p + 1) * tcl * b] {
            *z = Complex::ZERO;
        }
    }
}

/// Row component of a moving time step: the `tc + 1` blocks `G(t, t - deltj)`.
#[derive(Clone, Debug, PartialEq)]
pub struct RowComp {
    /// Window width `tc`.
    pub tc: i64,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// The payload: `tc + 1` blocks.
    pub(crate) data: Vec<Complex>,
}

impl RowComp {
    /// Constructor: every element set to `v`; panics on a negative `tc` or a
    /// payload that overflows.
    ///
    /// `size1` is the row size of the orbital blocks and `size2` the column
    /// size of the orbital blocks.
    pub fn new(tc: i64, size1: usize, size2: usize, v: Complex) -> Self {
        let n = check_payload(tc, size1, size2, 1).expect("moving row payload overflow");
        RowComp {
            tc,
            size1,
            size2,
            data: vec![v; n],
        }
    }

    /// The whole payload.
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// The whole payload, mutable.
    pub fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// The block `deltj`.
    pub fn mblock(&self, deltj: i64) -> &[Complex] {
        assert!(
            0 <= deltj && deltj <= self.tc,
            "mblock: deltj {deltj} outside 0..={}",
            self.tc
        );
        let b = self.size1 * self.size2;
        let off = deltj as usize * b;
        &self.data[off..off + b]
    }

    /// The block `deltj`, mutable.
    pub fn mblock_mut(&mut self, deltj: i64) -> &mut [Complex] {
        assert!(
            0 <= deltj && deltj <= self.tc,
            "mblock: deltj {deltj} outside 0..={}",
            self.tc
        );
        let b = self.size1 * self.size2;
        let off = deltj as usize * b;
        &mut self.data[off..off + b]
    }
}

/// Moving (truncated) contour-ordered Green's function. `tstp` is the
/// 0-based real time step of the leading row
/// (`delti = 0`); it is meaningful only if `initialized` is true.
/// `generation` is incremented by every operation that changes the
/// mapping between the logical time and the storage, so that stale
/// views can be detected.
#[derive(Clone, Debug, PartialEq)]
pub struct MovingGreen {
    /// Window width `tc`.
    pub tc: i64,

    /// The 0-based real time step of the leading row.
    pub tstp: i64,

    /// Whether the object carries data (`init_from_*` / `forward`).
    initialized: bool,

    /// Statistical sign of the Green's function.
    pub sign: Sign,

    /// Incremented on every window move; lets stale views be detected.
    generation: u64,

    /// Retarded component.
    pub ret: RingComp,

    /// Lesser component.
    pub less: RingComp,
}

impl MovingGreen {
    /// Constructor: an uninitialized moving Green's function.
    ///
    /// `tc` is the window width (the window spans `tc + 1` time steps), `ndim`
    /// the block size (`ndim x ndim`) and `sign` the statistics (`Sign::Fermi`
    /// or `Sign::Bose`).
    pub fn new(tc: i64, ndim: usize, sign: Sign) -> Self {
        assert!(tc >= 0, "tc must be >= 0, got {tc}");
        assert!(ndim >= 1, "ndim must be >= 1, got {ndim}");
        MovingGreen {
            tc,
            tstp: 0,
            initialized: false,
            sign,
            generation: 0,
            ret: RingComp::new(tc, ndim, ndim, Complex::ZERO),
            less: RingComp::new(tc, ndim, ndim, Complex::ZERO),
        }
    }

    /// Whether the object carries data.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Mark the object as carrying data.
    pub(crate) fn set_initialized(&mut self, initialized: bool) {
        self.initialized = initialized;
    }

    /// Window-move counter; lets stale views be detected.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Count one window move.
    pub(crate) fn bump_generation(&mut self) {
        self.generation += 1;
    }

    /// Hermitian-reconstructed retarded block `G^{R}(t_n, t_m)` inside
    /// the window; `n >= m` reads the stored block, `n < m` returns
    /// `-G^{R}(t_m, t_n)^dagger`.
    pub fn ret_block(&self, n: i64, m: i64) -> Vec<Complex> {
        assert!(self.initialized, "the moving object is not initialized");
        assert!(m >= 0, "({n}, {m}) outside the moving window");
        if n >= m {
            self.ret.mblock(self.tstp - n, n - m).to_vec()
        } else {
            let d = self.ret.size1;
            let mut out = vec![Complex::ZERO; d * d];
            neg_adjoint_block_into(self.ret.mblock(self.tstp - m, m - n), &mut out, d);
            out
        }
    }

    /// The Hermitian-reconstructed lesser block `G^{<}(t_n, t_m)`: `n >= m`
    /// reads the stored block, `n < m` returns `-G^{<}(t_m, t_n)^dagger`.
    pub fn less_block(&self, n: i64, m: i64) -> Vec<Complex> {
        assert!(self.initialized, "the moving object is not initialized");
        assert!(m >= 0, "({n}, {m}) outside the moving window");
        if n >= m {
            self.less.mblock(self.tstp - n, n - m).to_vec()
        } else {
            let d = self.less.size1;
            let mut out = vec![Complex::ZERO; d * d];
            neg_adjoint_block_into(self.less.mblock(self.tstp - m, m - n), &mut out, d);
            out
        }
    }
}

/// Owning time step of a moving Green's function:
/// `G^{R/<}(t, t - deltj)` for `deltj = 0, .., tc`.
#[derive(Clone, Debug, PartialEq)]
pub struct MovingGreenTimeStep {
    /// Window width `tc`.
    pub tc: i64,

    /// The real time step `t`.
    pub tstp: i64,

    /// Particle statistics.
    pub sign: Sign,

    /// Retarded row.
    pub ret: RowComp,

    /// Lesser row.
    pub less: RowComp,
}

impl MovingGreenTimeStep {
    /// Constructor at the time step `tstp`, every element zero.
    ///
    /// `tc` is the window width (the window spans `tc + 1` time steps), `ndim`
    /// the block size (`ndim x ndim`) and `sign` the statistics (`Sign::Fermi`
    /// or `Sign::Bose`).
    pub fn new(tc: i64, ndim: usize, tstp: i64, sign: Sign) -> Self {
        assert!(tc >= 0, "tc must be >= 0, got {tc}");
        assert!(ndim >= 1, "ndim must be >= 1, got {ndim}");
        MovingGreenTimeStep {
            tc,
            tstp,
            sign,
            ret: RowComp::new(tc, ndim, ndim, Complex::ZERO),
            less: RowComp::new(tc, ndim, ndim, Complex::ZERO),
        }
    }
}

/// Moving single-time function: the slot `delti`
/// contains `f(t0 - delt_i)` and is stored in the physical slot
/// `(head + delti) % (tc + 1)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MovingTimeFunction {
    /// Window width `tc`.
    pub tc: i64,

    /// The 0-based real time step of the leading slot.
    pub tstp: i64,

    /// Whether the object carries data (`init_from_*` / `forward`).
    initialized: bool,

    /// Ring-buffer slot of the newest time step (rotated by `forward`).
    head: i64,

    /// Number of rows of one block.
    pub size1: usize,

    /// Number of columns of one block.
    pub size2: usize,

    /// The payload: `tc + 1` slots.
    pub(crate) data: Vec<Complex>,
}

impl MovingTimeFunction {
    /// Constructor: an uninitialized function of `ndim x ndim` blocks.
    ///
    /// `tc` is the largest window index (the window spans `tc + 1` time steps).
    pub fn new(tc: i64, ndim: usize) -> Self {
        assert!(tc >= 0, "tc must be >= 0, got {tc}");
        assert!(ndim >= 1, "ndim must be >= 1, got {ndim}");
        let n = check_payload(tc, ndim, ndim, 1).expect("moving payload overflow");
        MovingTimeFunction {
            tc,
            tstp: 0,
            initialized: false,
            head: 0,
            size1: ndim,
            size2: ndim,
            data: vec![Complex::ZERO; n],
        }
    }

    /// Whether the object carries data.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Mark the object as carrying data.
    pub(crate) fn set_initialized(&mut self, initialized: bool) {
        self.initialized = initialized;
    }

    /// Ring-buffer slot of the newest time step.
    pub fn head(&self) -> i64 {
        self.head
    }

    /// Reset the ring-buffer slot of the newest time step.
    pub(crate) fn set_head(&mut self, head: i64) {
        self.head = head;
    }

    /// The whole payload.
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// The whole payload, mutable.
    pub fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// Physical slot of the logical slot `delti`.
    fn slot_index(&self, delti: i64) -> usize {
        debug_assert!(0 <= delti && delti <= self.tc);
        ((self.head + delti).rem_euclid(self.tc + 1)) as usize
    }

    /// The slot `delti`.
    pub fn fslot(&self, delti: i64) -> &[Complex] {
        assert!(
            0 <= delti && delti <= self.tc,
            "fslot: {delti} out of range"
        );
        let b = self.size1 * self.size2;
        let off = self.slot_index(delti) * b;
        &self.data[off..off + b]
    }

    /// The slot `delti`, mutable.
    pub fn fslot_mut(&mut self, delti: i64) -> &mut [Complex] {
        assert!(
            0 <= delti && delti <= self.tc,
            "fslot: {delti} out of range"
        );
        let b = self.size1 * self.size2;
        let off = self.slot_index(delti) * b;
        &mut self.data[off..off + b]
    }

    /// Rotate the ring forward and zero the new leading slot.
    pub fn forward(&mut self) {
        assert!(self.initialized, "the moving object is not initialized");
        self.head = (self.head + self.tc).rem_euclid(self.tc + 1);
        let b = self.size1 * self.size2;
        let off = self.slot_index(0) * b;
        for z in &mut self.data[off..off + b] {
            *z = Complex::ZERO;
        }
        self.tstp += 1;
    }
}

/// Checked number of elements of a moving payload: returns None on overflow.
fn check_payload(tc: i64, ndim1: usize, ndim2: usize, nrow: usize) -> Option<usize> {
    let n = ndim1.checked_mul(ndim2)?;
    let n = n.checked_mul((tc + 1) as usize)?;
    n.checked_mul(nrow)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Payload sizes, statistics, and the uninitialized state.
    #[test]
    fn moving_sizes_and_flags() {
        let g = MovingGreen::new(4, 2, Sign::Fermi);
        let f = MovingTimeFunction::new(4, 2);
        assert_eq!(g.ret.raw().len(), 2 * 2 * 5 * 5);
        assert_eq!(g.less.raw().len(), 2 * 2 * 5 * 5);
        assert_eq!(f.raw().len(), 2 * 2 * 5);
        assert!(!g.initialized && g.tstp == 0 && !f.initialized);
        assert_eq!(g.tc, 4);
        assert_eq!(g.ret.size1, 2);
        assert_eq!(g.sign.as_i64(), Sign::Fermi.as_i64());
        assert_eq!(
            MovingGreen::new(4, 1, Sign::Bose).sign.as_i64(),
            Sign::Bose.as_i64()
        );
    }

    /// A negative window width is rejected.
    #[test]
    #[should_panic(expected = "tc must be >= 0, got -1")]
    fn rejects_negative_tc() {
        let _ = MovingGreen::new(-1, 2, Sign::Fermi);
    }

    /// A zero block size is rejected.
    #[test]
    #[should_panic(expected = "ndim must be >= 1, got 0")]
    fn rejects_zero_size() {
        let _ = MovingGreen::new(3, 0, Sign::Fermi);
    }

    /// A payload that overflows is rejected.
    #[test]
    #[should_panic(expected = "moving payload overflow")]
    fn rejects_payload_overflow() {
        let _ = MovingGreen::new((1i64 << (usize::BITS / 2)) - 1, 1, Sign::Fermi);
    }

    /// The retarded block of an uninitialized window is rejected.
    #[test]
    #[should_panic(expected = "not initialized")]
    fn rejects_ret_block_uninitialized() {
        let g = MovingGreen::new(3, 2, Sign::Fermi);
        let _ = g.ret_block(1, 1);
    }

    /// The lesser block of an uninitialized window is rejected.
    #[test]
    #[should_panic(expected = "not initialized")]
    fn rejects_less_block_uninitialized() {
        let g = MovingGreen::new(3, 2, Sign::Fermi);
        let _ = g.less_block(1, 1);
    }

    /// The forward move of an uninitialized moving function is rejected.
    #[test]
    #[should_panic(expected = "not initialized")]
    fn rejects_time_function_forward_uninitialized() {
        let mut f = MovingTimeFunction::new(3, 2);
        f.forward();
    }
}
