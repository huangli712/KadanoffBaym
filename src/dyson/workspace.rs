//
// Project : SuDi (苏堤)
// File    : src/dyson/workspace.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : reusable scratch of the Dyson family time stepping
//

use crate::base::{MovingBlockScratch, TimestepScratch};
use crate::complex::Complex;
use crate::linalg::{BlockSolver, DenseMat};

/// Reusable scratch of the Dyson time stepping: one instance per
/// driver call, all inner loops are allocation-free.
pub struct DysonWorkspace {
    /// The shared time-step scratch of the solvers, the convolution workspace
    /// included.
    pub(super) ts: TimestepScratch,

    /// The `k` integrated `Q` blocks of the previous time steps.
    pub(super) qblocks: Vec<DenseMat>,

    /// A temporary block product.
    pub(super) prod: DenseMat,

    /// A temporary block of the lesser solve.
    pub(super) xj: DenseMat,

    /// The equal-time greater component `-i I`, as a flat block.
    pub(super) gnn: Vec<Complex>,

    /// The equal-time greater component, as a dense matrix.
    pub(super) gnn_dm: DenseMat,

    /// A temporary flat block for the adjoint of a block.
    pub(super) adj: Vec<Complex>,

    /// The difference weights of the time step, `n + 1` flat blocks.
    pub(super) diffw: Vec<Complex>,

    /// The accumulated `Q` rows of the start-up and the time step.
    pub(super) qq: Vec<Complex>,
}

impl DysonWorkspace {
    /// Constructor for the solver order `k`, the block size `d`, and `ntau`
    /// imaginary time intervals.
    pub fn new(k: i64, d: usize, ntau: usize) -> DysonWorkspace {
        let ku = k as usize;
        let mut gnn = vec![Complex::ZERO; d * d];
        for i in 0..d {
            gnn[i * (d + 1)] = Complex::new(0.0, -1.0);
        }
        let mut ws = DysonWorkspace {
            ts: TimestepScratch::new(k, d, ntau),
            qblocks: vec![DenseMat::zeros(d); ku],
            prod: DenseMat::zeros(d),
            xj: DenseMat::zeros(d),
            gnn,
            gnn_dm: DenseMat::zeros_shape(1, 1),
            adj: vec![Complex::ZERO; d * d],
            diffw: Vec::new(),
            qq: Vec::new(),
        };
        ws.gnn_dm = DenseMat::from_vec(d, d, ws.gnn.clone());
        ws
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.ts.wsk.n as i64
    }

    /// Release the memory held by the embedded convolution workspace. The Dyson
    /// time stepping caches no input blocks, so a reused workspace needs no
    /// reset when the inputs change.
    pub fn reset(&mut self) {
        self.ts.cws.reset();
    }
}

/// Reusable scratch of the pseudo-particle Dyson time stepping: one
/// instance per time-step loop. It owns the standard-family scratch
/// (retarded and lesser solves) and the left-mixing scratch; all
/// blocks are re-zeroed on every call, so reuse needs no reset.
///
/// The embedded standard workspace is deliberate: the pseudo retarded and
/// lesser paths delegate to the standard time-step kernels, so they need the
/// full standard start-up and marching scratch.
pub struct PseudoDysonWorkspace {
    /// The scratch of the standard retarded and lesser paths.
    pub(super) dw: DysonWorkspace,

    /// The identity block.
    pub(super) id: DenseMat,

    /// The `ntau + 1` left-mixing blocks of the Matsubara axis.
    pub(super) xx: Vec<DenseMat>,

    /// The `k x k` blocks of the left-mixing start-up system.
    pub(super) lm_mblocks: Vec<Vec<DenseMat>>,

    /// The block solver of the left-mixing start-up system.
    pub(super) lm_ws: BlockSolver,

    /// The single-block solver.
    pub(super) ws1: BlockSolver,

    /// A temporary block.
    pub(super) qq: DenseMat,

    /// A temporary block.
    pub(super) mm: DenseMat,
}

impl PseudoDysonWorkspace {
    /// Constructor for the solver order `k`, the block size `d`, and `ntau`
    /// imaginary time intervals.
    pub fn new(k: i64, d: usize, ntau: usize) -> PseudoDysonWorkspace {
        let ku = k as usize;
        PseudoDysonWorkspace {
            dw: DysonWorkspace::new(k, d, ntau),
            id: DenseMat::identity(d),
            xx: vec![DenseMat::zeros(d); ntau + 1],
            lm_mblocks: vec![vec![DenseMat::zeros(d); ku]; ku],
            lm_ws: BlockSolver::new(ku, d),
            ws1: BlockSolver::new(1, d),
            qq: DenseMat::zeros(d),
            mm: DenseMat::zeros(d),
        }
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.dw.order()
    }

    /// Release the memory held by the embedded workspaces. The pseudo-particle
    /// time stepping caches no input blocks, so a reused workspace needs no
    /// reset when the inputs change.
    pub fn reset(&mut self) {
        self.dw.reset();
    }
}

/// Reusable scratch of the truncated (moving) Dyson time stepping: one
/// instance per time-step loop. The start-up block system, the
/// single-block solves, and the accumulation temporaries are owned
/// here; only the small per-expression temporaries (borrowing slices)
/// remain on the call path.
pub struct MovingDysonWorkspace {
    /// The identity block.
    pub(super) id: DenseMat,

    /// The shared scratch of the moving time step.
    pub(super) blocks: MovingBlockScratch,

    /// The single-block solver.
    pub(super) ws1: BlockSolver,

    /// A temporary block.
    pub(super) mm: DenseMat,

    /// A temporary block.
    pub(super) mm2: DenseMat,

    /// A temporary block product.
    pub(super) prod: DenseMat,

    /// The equal-time greater block of the current time step.
    pub(super) g00: Vec<Complex>,

    /// The difference weights of the current time step.
    pub(super) diffw: Vec<Complex>,
}

impl MovingDysonWorkspace {
    /// Constructor for the solver order `k` and the block size `d`.
    pub fn new(k: i64, d: usize) -> MovingDysonWorkspace {
        let ku = k as usize;
        MovingDysonWorkspace {
            id: DenseMat::identity(d),
            blocks: MovingBlockScratch::new(ku, d),
            ws1: BlockSolver::new(1, d),
            mm: DenseMat::zeros(d),
            mm2: DenseMat::zeros(d),
            prod: DenseMat::zeros(d),
            g00: Vec::new(),
            diffw: Vec::new(),
        }
    }

    /// Solver order `k` the workspace was built for.
    pub fn order(&self) -> i64 {
        self.blocks.ws.n as i64
    }
}
