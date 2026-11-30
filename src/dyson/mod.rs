//
// Project : SuDi (苏堤)
// File    : src/dyson/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Dyson equation family (mat / start / timestep stages,
//           moving-window, steady-state, pseudo-particle); the
//           iteration helpers (MatsubaraMethod, the fixpoint and CG
//           drivers) are shared with the VIE2 family.
//

mod check;
mod full;
mod mat;
mod moving;
mod pseudo;
mod start;
mod steady;
mod timestep;
mod workspace;

pub use steady::DysonBathType;
pub use workspace::{DysonWorkspace, MovingDysonWorkspace, PseudoDysonWorkspace};

pub use full::{dyson, dyson_timestep, dyson_timestep_ws};
pub use mat::{dyson_mat, dyson_mat_cg, dyson_mat_fixpoint, dyson_mat_kernel};
pub use moving::dyson_moving_timestep;
pub use pseudo::{pseudo_dyson, pseudo_dyson_mat, pseudo_dyson_start, pseudo_dyson_timestep};
pub use start::{dyson_start, dyson_start_lmix, dyson_start_ret};
pub use steady::{dyson_steady, sigma_bath};
pub use timestep::dyson_less_core;

pub(crate) use start::dyson_start_less;
