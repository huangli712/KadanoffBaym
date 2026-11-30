//
// Project : SuDi (苏堤)
// File    : src/base/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : base components shared by the Dyson and VIE2 solver
//           families
//

mod check;
mod kernel;
mod mat;
mod scratch;
mod seed;

pub use mat::MatsubaraMethod;

pub use seed::matsubara_seed;

pub(crate) use scratch::{MovingBlockScratch, TimestepScratch};
pub(crate) use seed::MatsubaraSeed;

pub(crate) use check::check_moving_solver;
pub(crate) use kernel::kernel_ret;
pub(crate) use mat::{matsubara_cg, matsubara_fixpoint};
