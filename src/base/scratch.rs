//
// Project : SuDi (苏堤)
// File    : src/base/scratch.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shared real-time time-step scratch of the Dyson and
//           VIE2 solver workspaces
//

use crate::complex::Complex;
use crate::convolution::ConvWorkspace;
use crate::linalg::{BlockSolver, DenseMat};
use crate::types::LmixComp;

/// The shared scratch anatomy of a contour time-step block solver:
/// the `k x k` start-up block system (`wsk`/`mblocks`/`xblocks`), the
/// single-block marching solve (`ws1`/`mm`/`qqj`/`gnj`), the identity,
/// the left-mixing rectangular system (`lrow`/`lsolver`/`lmblocks`/
/// `lqblocks`/`lxblocks`), the lesser source buffer `gles`, and the
/// convolution scratch `cws`.
///
/// Pure data: the workspace carries no invariants. Re-zeroing and
/// cache discipline stay with the equation code that borrows it.
pub(crate) struct TimestepScratch {
    /// Block solver of the `k x k` start-up system.
    pub(crate) wsk: BlockSolver,

    /// Block solver of the single-block system of one time step.
    pub(crate) ws1: BlockSolver,

    /// The `k x k` blocks of the start-up system matrix.
    pub(crate) mblocks: Vec<Vec<DenseMat>>,

    /// Solution blocks of the start-up system.
    pub(crate) xblocks: Vec<DenseMat>,

    /// System block of one time step.
    pub(crate) mm: DenseMat,

    /// Right-hand-side block of one time step.
    pub(crate) qqj: DenseMat,

    /// Solution block `G(n, j)` of one time step.
    pub(crate) gnj: DenseMat,

    /// The identity matrix.
    pub(crate) id: DenseMat,

    /// One left-mixing row, the target of the left-mixing convolution.
    pub(crate) lrow: LmixComp,

    /// Block solver of the rectangular left-mixing system.
    pub(crate) lsolver: BlockSolver,

    /// Matrix block of the left-mixing system.
    pub(crate) lmblocks: Vec<Vec<DenseMat>>,

    /// Right-hand-side block of the left-mixing system.
    pub(crate) lqblocks: Vec<DenseMat>,

    /// Solution block of the left-mixing system.
    pub(crate) lxblocks: Vec<DenseMat>,

    /// Lesser source term, one block per time step `j = 0..=n`.
    pub(crate) gles: Vec<Vec<Complex>>,

    /// Convolution scratch.
    pub(crate) cws: ConvWorkspace,
}

impl TimestepScratch {
    /// Build the scratch for the integration order `k`, the block size `d`
    /// and `ntau` imaginary time intervals; every block starts at zero.
    pub(crate) fn new(k: i64, d: usize, ntau: usize) -> TimestepScratch {
        let ku = k as usize;
        let mcols = d * (ntau + 1);
        TimestepScratch {
            wsk: BlockSolver::new(ku, d),
            ws1: BlockSolver::new(1, d),
            mblocks: vec![vec![DenseMat::zeros(d); ku]; ku],
            xblocks: vec![DenseMat::zeros(d); ku],
            mm: DenseMat::zeros(d),
            qqj: DenseMat::zeros(d),
            gnj: DenseMat::zeros(d),
            id: DenseMat::identity(d),
            lrow: LmixComp::new(0, ntau, d, d, Complex::ZERO),
            lsolver: BlockSolver::new_rect(1, d, mcols),
            lmblocks: vec![vec![DenseMat::zeros(d)]],
            lqblocks: vec![DenseMat::zeros_shape(d, mcols)],
            lxblocks: vec![DenseMat::zeros_shape(d, mcols)],
            gles: Vec::new(),
            cws: ConvWorkspace::new(d, d, d, d),
        }
    }
}

/// The start-up block system of a moving-window solver: the `n x n`
/// matrix blocks, the right-hand-side `n`-vector, the solution
/// `n`-vector, and the block solver. `n` is `k` for the retarded
/// (Dyson / VIE2 ret) system and `k + 1` for the VIE2 lesser system.
pub(crate) struct MovingBlockScratch {
    /// The `n x n` blocks of the system matrix.
    pub(crate) mblocks: Vec<Vec<DenseMat>>,

    /// Right-hand-side blocks.
    pub(crate) rhsblocks: Vec<DenseMat>,

    /// Solution blocks.
    pub(crate) xblocks: Vec<DenseMat>,

    /// Block solver of the system.
    pub(crate) ws: BlockSolver,
}

impl MovingBlockScratch {
    /// Build the scratch for an `n x n` block system of `d x d` blocks.
    pub(crate) fn new(n: usize, d: usize) -> MovingBlockScratch {
        MovingBlockScratch {
            mblocks: vec![vec![DenseMat::zeros(d); n]; n],
            rhsblocks: vec![DenseMat::zeros(d); n],
            xblocks: vec![DenseMat::zeros(d); n],
            ws: BlockSolver::new(n, d),
        }
    }
}
