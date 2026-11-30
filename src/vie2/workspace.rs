//
// Project : SuDi (苏堤)
// File    : src/vie2/workspace.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : reusable scratch of the VIE2 time stepping
//

use crate::base::{MovingBlockScratch, TimestepScratch};
use crate::complex::Complex;
use crate::convolution::ConvWorkspace;
use crate::linalg::{BlockSolver, DenseMat};

/// Reusable scratch of the VIE2 time stepping: one instance per
/// time-step loop, all inner loops are allocation-free.
pub struct Vie2Workspace {
    /// The shared time-step scratch of the solvers, the convolution workspace
    /// included.
    pub(super) ts: TimestepScratch,

    /// The `k` blocks of the retarded path, specific to the VIE2 right action.
    pub(super) rblocks: Vec<DenseMat>,

    /// A temporary flat block for the adjoint of a block.
    pub(super) adjbuf: Vec<Complex>,

    /// The accumulated right-hand-side rows of the time step, `n + 1` flat
    /// blocks.
    pub(super) qqbuf: Vec<Complex>,
}

impl Vie2Workspace {
    /// Constructor for the solver order `k`, the block size `d`, and `ntau`
    /// imaginary time intervals.
    pub fn new(k: i64, d: usize, ntau: usize) -> Vie2Workspace {
        let ku = k as usize;
        Vie2Workspace {
            ts: TimestepScratch::new(k, d, ntau),
            rblocks: vec![DenseMat::zeros(d); ku],
            adjbuf: vec![Complex::ZERO; d * d],
            qqbuf: Vec::new(),
        }
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.ts.wsk.n as i64
    }

    /// Release the memory held by the embedded convolution workspace. The VIE2
    /// time stepping caches no input blocks, so a reused workspace needs no
    /// reset when the inputs change.
    pub fn reset(&mut self) {
        self.ts.cws.reset();
    }
}

/// Reusable scratch of the pseudo-particle VIE2 time stepping: one
/// instance per time-step loop. All blocks are re-zeroed on every
/// call; the convolution scratch carries no cross-step cache (the
/// incremental kernels use only its buffers).
///
/// Unlike the pseudo-particle Dyson workspace, this workspace does not embed
/// the standard one: the pseudo VIE2 path uses the incremental convolution
/// kernels and never builds the standard VIE2 start-up block systems, so only
/// the convolution scratch, one block solver, and one block temporary are
/// needed.
pub struct PseudoVie2Workspace {
    /// The solver order `k`.
    pub(super) k: i64,

    /// The identity block.
    pub(super) id: DenseMat,

    /// The single-block solver.
    pub(super) ws1: BlockSolver,

    /// A temporary block.
    pub(super) mm: DenseMat,

    /// The convolution scratch of the incremental kernels.
    pub(super) cws: ConvWorkspace,
}

impl PseudoVie2Workspace {
    /// Constructor for the solver order `k` and the block size `d`.
    pub fn new(k: i64, d: usize) -> PseudoVie2Workspace {
        PseudoVie2Workspace {
            k,
            id: DenseMat::identity(d),
            ws1: BlockSolver::new(1, d),
            mm: DenseMat::zeros(d),
            cws: ConvWorkspace::new(d, d, d, d),
        }
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.k
    }

    /// Release the memory held by the convolution scratch. The incremental
    /// kernels cache no input blocks, so a reused workspace needs no reset; the
    /// call keeps the workspace contract uniform.
    pub fn reset(&mut self) {
        self.cws.reset();
    }
}

/// Reusable scratch of the truncated (moving) VIE2 time stepping: one
/// instance per time-step loop. The start-up block systems, the
/// per-column accumulation vectors, and the single-block solves are
/// owned here; only the small per-expression temporaries (borrowing
/// slices) remain on the call path.
pub struct MovingVie2Workspace {
    /// The identity block.
    pub(super) id: DenseMat,

    /// A temporary block.
    pub(super) mm: DenseMat,

    /// The equal-time retarded block of the current time step.
    pub(super) g00: Vec<Complex>,

    /// The shared scratch of the retarded moving time step.
    pub(super) ret: MovingBlockScratch,

    /// The accumulated `Q` blocks of the time step, `n + 1` blocks.
    pub(super) qqv: Vec<DenseMat>,

    /// The solution block `G(n, j)` of one time step.
    pub(super) gnj: DenseMat,

    /// The single-block solver.
    pub(super) ws1: BlockSolver,

    /// The shared scratch of the lesser moving time step.
    pub(super) less: MovingBlockScratch,

    /// The lesser source blocks of the time step, `n + 1` blocks.
    pub(super) gles: Vec<DenseMat>,

    /// A temporary block of the kernel.
    pub(super) ftmp: DenseMat,

    /// The right-hand-side block of one time step.
    pub(super) qq: DenseMat,
}

impl MovingVie2Workspace {
    /// Constructor for the solver order `k` and the block size `d`.
    pub fn new(k: i64, d: usize) -> MovingVie2Workspace {
        let ku = k as usize;
        MovingVie2Workspace {
            id: DenseMat::identity(d),
            mm: DenseMat::zeros(d),
            g00: Vec::new(),
            ret: MovingBlockScratch::new(ku, d),
            qqv: Vec::new(),
            gnj: DenseMat::zeros(d),
            ws1: BlockSolver::new(1, d),
            less: MovingBlockScratch::new(ku + 1, d),
            gles: Vec::new(),
            ftmp: DenseMat::zeros(d),
            qq: DenseMat::zeros(d),
        }
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.ret.ws.n as i64
    }
}
